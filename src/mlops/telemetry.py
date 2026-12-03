import os
import socket
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version

import psutil
from opentelemetry import metrics, propagate, trace
from opentelemetry.metrics import Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

task_id: ContextVar[str | None] = ContextVar("task_id", default=None)
attempt_number: ContextVar[int | None] = ContextVar("attempt", default=None)
tracer = trace.get_tracer("mlops")
_providers: list = []


def histogram_boundaries(delay: float) -> list[float]:
    delay = max(delay, 0.01)
    return sorted({0.01, 0.05, 0.1, 0.5, 1, 2, 5, 15, 30, *[delay * n for n in (0.5, 1, 2, 5)]})


def setup_telemetry(service: str, delay: float = 1.0, queue_limit: int = 10) -> None:
    if _providers or os.getenv("OTEL_SDK_DISABLED", "true").lower() == "true":
        return
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    resource = Resource.create(
        {
            "service.name": os.getenv("OTEL_SERVICE_NAME", service),
            "service.version": os.getenv("OTEL_SERVICE_VERSION", version("mlops")),
            "deployment.environment.name": os.getenv("OTEL_DEPLOYMENT_ENVIRONMENT", "dev"),
            "service.instance.id": os.getenv("OTEL_SERVICE_INSTANCE_ID") or socket.gethostname(),
        }
    )
    spans = TracerProvider(resource=resource)
    spans.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    reader = PeriodicExportingMetricReader(OTLPMetricExporter())
    durations = ["pipeline_inference_duration", "pipeline_api_duration"]
    measurements = MeterProvider(
        resource=resource,
        metric_readers=[reader],
        views=[
            View(
                instrument_name=name,
                aggregation=ExplicitBucketHistogramAggregation(histogram_boundaries(delay)),
            )
            for name in durations
        ]
        + [
            View(
                instrument_name="pipeline_task_duration",
                aggregation=ExplicitBucketHistogramAggregation(
                    sorted({0.1, 0.5, 1, 5, 10, 15, 30, 60, max(delay, 0.01) * queue_limit})
                ),
            )
        ],
    )
    trace.set_tracer_provider(spans)
    metrics.set_meter_provider(measurements)
    _providers.extend([spans, measurements])
    process = psutil.Process()
    meter = metrics.get_meter("mlops")
    meter.create_observable_gauge(
        "pipeline_process_memory",
        unit="By",
        callbacks=[lambda options: [Observation(process.memory_info().rss)]],
    )
    meter.create_observable_gauge(
        "pipeline_queue_limit", callbacks=[lambda options: [Observation(queue_limit)]]
    )


def shutdown_telemetry() -> None:
    for provider in _providers:
        provider.force_flush(timeout_millis=2000)
        if isinstance(provider, MeterProvider):
            provider.shutdown(timeout_millis=2000)
        else:
            provider.shutdown()


class Instruments:
    def __init__(self) -> None:
        meter = metrics.get_meter("mlops")
        self.api_requests = meter.create_counter("pipeline_api_requests")
        self.api_duration = meter.create_histogram("pipeline_api_duration", unit="s")
        self.published = meter.create_counter("pipeline_source_published")
        self.rejected = meter.create_counter("pipeline_source_rejected")
        self.wait = meter.create_counter("pipeline_source_wait", unit="s")
        self.processed = meter.create_counter("pipeline_worker_processed")
        self.inflight = meter.create_up_down_counter("pipeline_worker_inflight")
        self.redeliveries = meter.create_counter("pipeline_worker_redeliveries")
        self.inference = meter.create_histogram("pipeline_inference_duration", unit="s")
        self.queue_wait = meter.create_histogram("pipeline_queue_wait", unit="s")
        self.task_duration = meter.create_histogram("pipeline_task_duration", unit="s")


instruments = Instruments()


@contextmanager
def task_context(identifier: str):
    token = task_id.set(identifier)
    try:
        yield
    finally:
        task_id.reset(token)


@contextmanager
def attempt_context(number: int):
    token = attempt_number.set(number)
    try:
        yield
    finally:
        attempt_number.reset(token)


def message_headers(identifier: str, headers: dict | None = None) -> dict:
    carrier = {**(headers or {}), "task_id": identifier}
    propagate.inject(carrier)
    return carrier


def record_error(span, error: Exception) -> None:
    safe = RuntimeError(type(error).__name__).with_traceback(error.__traceback__)
    span.record_exception(safe)
    span.set_attribute("error.type", type(error).__name__)
    span.set_status(trace.StatusCode.ERROR)


def safe_exception(error: Exception) -> tuple:
    return RuntimeError, RuntimeError(type(error).__name__), error.__traceback__


@contextmanager
def operation(name: str, **kwargs):
    with tracer.start_as_current_span(name, record_exception=False, **kwargs) as span:
        try:
            yield span
        except Exception as error:
            record_error(span, error)
            raise
