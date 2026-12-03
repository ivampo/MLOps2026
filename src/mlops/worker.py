import asyncio
import logging
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from datetime import UTC, datetime
from typing import Annotated
from uuid import uuid4

from faststream import Context, ContextRepo
from faststream.asgi import AsgiFastStream, make_ping_asgi
from faststream.middlewares import AckPolicy
from faststream.rabbit import RabbitMessage
from opentelemetry import propagate, trace
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from mlops.config import Config, get_config
from mlops.db import get_engine
from mlops.logging import setup_logging
from mlops.messaging import create_broker, declare_queues, get_task_queue, publish_with_retry
from mlops.model import LoadedModel, load_model
from mlops.schemas import TaskMessage, TaskResult
from mlops.storage import get_result, init_storage, next_attempt, save_result
from mlops.telemetry import (
    attempt_context,
    attempt_number,
    instruments,
    operation,
    record_error,
    safe_exception,
    setup_telemetry,
    shutdown_telemetry,
    task_context,
)

logger = logging.getLogger(__name__)


def predict(task: TaskMessage, model: LoadedModel, delay: float) -> TaskResult:
    with operation(
        "inference",
        attributes={
            "model.alias": model.info.alias or "",
            "model.version": model.info.version,
            "delivery.attempt": attempt_number.get() or 1,
        },
    ):
        started = time.perf_counter()
        try:
            time.sleep(delay)
            predictions = model.predict(task.samples)
            return TaskResult(
                model=model.info,
                predictions=predictions,
                processing_ms=round((time.perf_counter() - started) * 1000, 2),
                total_ms=round((datetime.now(UTC) - task.submitted_at).total_seconds() * 1000, 2),
            )
        finally:
            instruments.inference.record(time.perf_counter() - started)


def create_worker(config: Config) -> AsgiFastStream:
    prefetch = config.worker_prefetch_count if config.backpressure_enabled else 0
    broker = create_broker(config, prefetch_count=prefetch)

    @asynccontextmanager
    async def lifespan(context: ContextRepo) -> AsyncIterator[None]:
        engine = get_engine(config)
        executor = ThreadPoolExecutor(max_workers=config.worker_concurrency)
        try:
            await init_storage(engine)
            model = await asyncio.to_thread(load_model, config)
            context.set_global("engine", engine)
            context.set_global("executor", executor)
            context.set_global("model", model)
            logger.info("worker model loaded", extra={"fields": model.info.model_dump()})
            yield
        finally:
            await asyncio.to_thread(executor.shutdown, wait=True)
            await engine.dispose()
            logger.info("graceful shutdown completed")

    app = AsgiFastStream(
        broker,
        lifespan=lifespan,
        asgi_routes=[("/healthz", make_ping_asgi(broker, timeout=2.0))],
    )

    @app.on_startup
    async def prepare_queues() -> None:
        await broker.connect()
        await declare_queues(broker, config)

    async def dead_letter(message: RabbitMessage, reason: str) -> None:
        await publish_with_retry(
            broker,
            config,
            message.body,
            queue=f"{config.rabbitmq_queue}.dlq",
            message_id=message.message_id,
            headers={**message.headers, "failure": reason[:1000]},
        )
        instruments.processed.add(1, {"result": "dlq"})
        trace.get_current_span().add_event("dlq", {"delivery.attempt": attempt_number.get() or 1})
        logger.error("task sent to DLQ")

    async def process_task(
        task: TaskMessage,
        message: RabbitMessage,
        engine: AsyncEngine,
        executor: ThreadPoolExecutor,
        model: LoadedModel,
    ) -> None:
        response = None
        attempt = 0
        while True:
            try:
                if await get_result(engine, task.task_id) is not None:
                    instruments.processed.add(1, {"result": "duplicate"})
                    logger.info("task already completed")
                    return
                if response is None:
                    attempt = await next_attempt(engine, task.task_id)
                    with (
                        attempt_context(attempt),
                        operation("attempt", attributes={"delivery.attempt": attempt}) as span,
                    ):
                        if attempt > config.max_attempts:
                            await dead_letter(
                                message, "attempt limit reached (including redeliveries)"
                            )
                            return
                        try:
                            context = copy_context()
                            response = await asyncio.get_running_loop().run_in_executor(
                                executor, context.run, predict, task, model, config.inference_delay
                            )
                        except Exception as error:
                            record_error(span, error)
                            instruments.processed.add(1, {"result": "error"})
                            logger.error("inference failed", exc_info=safe_exception(error))
                            if attempt >= config.max_attempts:
                                await dead_letter(message, str(error))
                                return
                            span.add_event("retry", {"delivery.attempt": attempt})
                            await asyncio.sleep(config.retry_delay)
                            continue
                inserted = await save_result(engine, task.task_id, response)
                instruments.processed.add(1, {"result": "ok" if inserted else "duplicate"})
                if inserted:
                    instruments.task_duration.record(
                        max(0, (datetime.now(UTC) - task.submitted_at).total_seconds())
                    )
                logger.info(
                    "task completed",
                    extra={
                        "fields": {
                            "task_id": str(task.task_id),
                            "attempt": attempt,
                            "processing_ms": response.processing_ms,
                            "total_ms": response.total_ms,
                        }
                    },
                )
                return
            except (SQLAlchemyError, OSError, TimeoutError) as error:
                current = trace.get_current_span()
                record_error(current, error)
                current.add_event("storage.retry", {"delivery.attempt": attempt})
                with attempt_context(attempt):
                    logger.error("storage unavailable; retrying", exc_info=safe_exception(error))
                await asyncio.sleep(config.retry_delay)

    @broker.subscriber(
        get_task_queue(config),
        ack_policy=AckPolicy.NACK_ON_ERROR,
        decoder=lambda message: message.body,
        no_reply=True,
    )
    async def handle_task(
        message: RabbitMessage,
        engine: Annotated[AsyncEngine, Context()],
        executor: Annotated[ThreadPoolExecutor, Context()],
        model: Annotated[LoadedModel, Context()],
    ) -> None:
        identifier = message.headers.get("task_id") or message.message_id or str(uuid4())
        with (
            task_context(identifier),
            operation(
                "process",
                context=propagate.extract(message.headers),
                kind=trace.SpanKind.CONSUMER,
            ) as span,
        ):
            instruments.inflight.add(1)
            try:
                try:
                    task = TaskMessage.model_validate_json(message.body)
                except ValidationError as error:
                    record_error(span, error)
                    instruments.processed.add(1, {"result": "error"})
                    with attempt_context(1):
                        logger.error("invalid task", exc_info=safe_exception(error))
                        await dead_letter(message, "ValidationError")
                    return
                with task_context(str(task.task_id)):
                    span.set_attribute("task.id", str(task.task_id))
                    if message.raw_message.redelivered:
                        instruments.redeliveries.add(1)
                    age = max(0, (datetime.now(UTC) - task.submitted_at).total_seconds())
                    span.set_attribute("messaging.message.age_seconds", age)
                    instruments.queue_wait.record(age)
                    logger.info("task started")
                    await process_task(task, message, engine, executor, model)
            finally:
                instruments.inflight.add(-1)

    @app.on_shutdown
    async def stopping() -> None:
        logger.info("graceful shutdown started")

    @app.after_shutdown
    async def stopped() -> None:
        await asyncio.to_thread(shutdown_telemetry)

    return app


def worker_factory() -> AsgiFastStream:
    config = get_config()
    setup_logging(config.log_level)
    setup_telemetry("worker", config.inference_delay, config.rabbitmq_queue_max_length)
    return create_worker(config)
