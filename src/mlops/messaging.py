import asyncio
import logging

from aio_pika.exceptions import AMQPException, DeliveryError
from faststream.rabbit import Channel, RabbitBroker, RabbitQueue
from faststream.rabbit.schemas.queue import ClassicQueueArgs
from faststream.security import SASLPlaintext
from opentelemetry import trace

from mlops.config import Config
from mlops.telemetry import instruments, message_headers, operation

logger = logging.getLogger(__name__)
PUBLISH_ERRORS = (AMQPException, OSError, TimeoutError)


def create_broker(config: Config, *, prefetch_count: int | None = None) -> RabbitBroker:
    return RabbitBroker(
        host=config.rabbitmq_host,
        port=config.rabbitmq_port,
        security=SASLPlaintext(
            username=config.rabbitmq_user,
            password=config.rabbitmq_password.get_secret_value(),
        ),
        default_channel=Channel(
            prefetch_count=prefetch_count,
            publisher_confirms=True,
            on_return_raises=True,
        ),
        graceful_timeout=60.0,
    )


def get_task_queue(config: Config) -> RabbitQueue:
    arguments: ClassicQueueArgs = {
        "x-dead-letter-exchange": "",
        "x-dead-letter-routing-key": f"{config.rabbitmq_queue}.dlq",
    }
    if config.backpressure_enabled:
        arguments.update(
            {"x-max-length": config.rabbitmq_queue_max_length, "x-overflow": "reject-publish"}
        )
    return RabbitQueue(config.rabbitmq_queue, durable=True, arguments=arguments)


async def declare_queues(broker: RabbitBroker, config: Config) -> None:
    await broker.declare_queue(RabbitQueue(f"{config.rabbitmq_queue}.dlq", durable=True))
    await broker.declare_queue(get_task_queue(config))


async def publish_with_retry(
    broker: RabbitBroker,
    config: Config,
    body: dict | bytes,
    *,
    queue: str,
    message_id: str,
    headers: dict | None = None,
) -> None:
    delay = config.retry_delay
    while True:
        try:
            await publish(broker, config, body, queue=queue, message_id=message_id, headers=headers)
            return
        except PUBLISH_ERRORS as error:
            if queue == config.rabbitmq_queue and isinstance(error, DeliveryError):
                instruments.rejected.add(1)
            logger.warning("publish deferred; waiting", extra={"fields": {"queue": queue}})
            with operation("source.wait" if queue == config.rabbitmq_queue else "dlq.wait") as span:
                span.add_event("publish.retry", {"error.type": type(error).__name__})
                started = asyncio.get_running_loop().time()
                await asyncio.sleep(delay)
                if queue == config.rabbitmq_queue:
                    instruments.wait.add(asyncio.get_running_loop().time() - started)
            delay = min(delay * 2, 0.5)


async def publish(
    broker: RabbitBroker,
    config: Config,
    body: dict | bytes,
    *,
    queue: str,
    message_id: str,
    headers: dict | None = None,
) -> None:
    with operation("publish", kind=trace.SpanKind.PRODUCER):
        await broker.publish(
            body,
            queue=queue,
            persist=True,
            mandatory=True,
            message_id=message_id,
            correlation_id=message_id,
            headers=message_headers(message_id, headers),
            timeout=config.publish_timeout,
        )
