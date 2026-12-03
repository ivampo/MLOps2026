import json
import logging
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from faststream.rabbit import TestRabbitBroker
from opentelemetry import propagate, trace
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from mlops import telemetry
from mlops.config import get_config
from mlops.logging import Formatter
from mlops.schemas import IrisFeatures, TaskMessage
from mlops.worker import create_worker

SAMPLE = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


@pytest.fixture
def spans(monkeypatch):
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    monkeypatch.setattr(telemetry, "_providers", [Mock()])
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "tracer", provider.get_tracer("test"))
    yield exporter
    provider.shutdown()


@pytest.fixture
async def observed_worker(monkeypatch, loaded_model):
    config = get_config().model_copy(update={"inference_delay": 0, "retry_delay": 0.001})
    monkeypatch.setattr("mlops.worker.get_engine", lambda config: AsyncMock())
    monkeypatch.setattr("mlops.worker.load_model", lambda config: loaded_model)
    monkeypatch.setattr("mlops.worker.init_storage", AsyncMock())
    monkeypatch.setattr("mlops.worker.get_result", AsyncMock(return_value=None))
    monkeypatch.setattr("mlops.worker.next_attempt", AsyncMock(side_effect=range(1, 10)))
    monkeypatch.setattr("mlops.worker.save_result", AsyncMock(return_value=True))
    app = create_worker(config)
    broker = app.brokers[0]
    dead = []

    @broker.subscriber(f"{config.rabbitmq_queue}.dlq", decoder=lambda message: message.body)
    async def dlq(body: bytes):
        dead.append(body)

    async with TestRabbitBroker(broker, connect_only=False), app.lifespan_context():
        yield broker, config, dead


async def test_api_worker_executor_keep_trace(client, spans, observed_worker):
    from mlops.main import app

    identifier = str(uuid4())
    response = await client.post(
        "/api/v1/tasks", json={"samples": [SAMPLE]}, headers={"Idempotency-Key": identifier}
    )
    assert response.status_code == 202
    published = app.state.broker.publish.call_args
    assert published.kwargs["correlation_id"] == identifier
    assert "traceparent" in published.kwargs["headers"]
    broker, config, dead = observed_worker
    await broker.publish(
        published.args[0],
        queue=config.rabbitmq_queue,
        headers=published.kwargs["headers"],
        message_id=identifier,
    )
    operations = {span.name: span for span in spans.get_finished_spans()}
    assert "POST /api/v1/tasks" in operations, list(operations)
    assert len({span.context.trace_id for span in operations.values()}) == 1
    assert operations["publish"].parent.span_id == operations["POST /api/v1/tasks"].context.span_id
    assert operations["process"].parent.span_id == operations["publish"].context.span_id
    assert operations["inference"].parent.span_id == operations["attempt"].context.span_id
    assert operations["attempt"].parent.span_id == operations["process"].context.span_id
    assert operations["inference"].attributes["model.version"] == "1"
    assert not dead


async def test_poison_attempts_and_dlq_are_in_one_trace(
    spans, observed_worker, loaded_model, monkeypatch
):
    broker, config, dead = observed_worker
    private_record = "private input should never be logged"
    monkeypatch.setattr(loaded_model, "predict", Mock(side_effect=RuntimeError(private_record)))
    task = TaskMessage(
        task_id=uuid4(),
        submitted_at=datetime.now(UTC),
        samples=[IrisFeatures.model_validate(SAMPLE)],
    )
    headers = {}
    with telemetry.operation("source.task"):
        propagate.inject(headers)
        await broker.publish(
            task.model_dump(mode="json"), queue=config.rabbitmq_queue, headers=headers
        )
    attempts = [s for s in spans.get_finished_spans() if s.name == "attempt"]
    assert [s.attributes["delivery.attempt"] for s in attempts] == [1, 2, 3]
    assert all(s.status.status_code == trace.StatusCode.ERROR for s in attempts)
    assert len({s.context.trace_id for s in spans.get_finished_spans()}) == 1
    assert any(event.name == "dlq" for s in attempts for event in s.events)
    assert private_record not in " ".join(str(s.events) for s in spans.get_finished_spans())
    assert len(dead) == 1


async def test_503_server_trace_is_error(client, spans):
    from mlops.main import app

    app.state.broker.publish.side_effect = TimeoutError()
    response = await client.post("/api/v1/tasks", json={"samples": [SAMPLE]})
    assert response.status_code == 503
    operations = {span.name: span for span in spans.get_finished_spans()}
    assert "POST /api/v1/tasks" in operations, list(operations)
    server = operations["POST /api/v1/tasks"]
    assert server.status.status_code == trace.StatusCode.ERROR
    assert server.attributes["http.response.status_code"] == 503


def test_log_context_trace_and_secret_redaction(spans):
    record = logging.LogRecord(
        "test", logging.ERROR, __file__, 1, "failed amqp://user:password@broker/", (), None
    )
    with (
        telemetry.operation("test"),
        telemetry.task_context("task-id"),
        telemetry.attempt_context(2),
    ):
        line = Formatter().format(record)
    item = json.loads(line)
    assert "password" not in line
    assert item["task_id"] == "task-id"
    assert item["attempt"] == 2
    assert len(item["trace_id"]) == 32
    assert len(item["span_id"]) == 16
    assert telemetry.task_id.get() is None
    assert telemetry.attempt_number.get() is None


def test_sdk_disabled_does_not_create_exporters(monkeypatch):
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    monkeypatch.setattr(telemetry, "_providers", [])
    telemetry.setup_telemetry("test")
    assert telemetry._providers == []
    telemetry.shutdown_telemetry()


def test_sdk_configuration_buckets_and_shutdown(monkeypatch):
    from opentelemetry.exporter.otlp.proto.http import metric_exporter, trace_exporter

    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "worker")
    monkeypatch.setenv("OTEL_SERVICE_INSTANCE_ID", "worker-2")
    monkeypatch.setattr(telemetry, "_providers", [])
    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", Mock())
    monkeypatch.setattr(metric_exporter, "OTLPMetricExporter", Mock())
    monkeypatch.setattr(
        telemetry,
        "BatchSpanProcessor",
        lambda exporter: SimpleSpanProcessor(InMemorySpanExporter()),
    )
    monkeypatch.setattr(
        telemetry, "PeriodicExportingMetricReader", lambda exporter: InMemoryMetricReader()
    )
    monkeypatch.setattr(trace, "set_tracer_provider", Mock())
    monkeypatch.setattr(telemetry.metrics, "set_meter_provider", Mock())
    telemetry.setup_telemetry("worker", 1, 10)
    telemetry.setup_telemetry("worker", 1, 10)
    assert len(telemetry._providers) == 2
    assert telemetry._providers[0].resource.attributes["service.instance.id"] == "worker-2"
    assert 15 in telemetry.histogram_boundaries(1)
    assert 0.2 in telemetry.histogram_boundaries(0.1)
    assert max(telemetry.histogram_boundaries(30)) >= 30
    telemetry.shutdown_telemetry()
