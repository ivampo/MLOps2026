import asyncio
import json
from datetime import UTC, datetime
from math import isfinite
from typing import Literal
from uuid import UUID

import httpx
from pydantic import BaseModel, Field

from mlops.config import Config
from mlops.schemas import TaskResult

WINDOW_MINUTES = 5
SERVICES = ("app", "worker", "source")

ReadingStatus = Literal["ok", "no_data", "unavailable"]


class Metric(BaseModel):
    status: ReadingStatus
    value: float | None = None


class LogCounts(BaseModel):
    lines: int = 0
    warnings: int = 0
    errors: int = 0


class LogSummary(BaseModel):
    status: ReadingStatus
    services: dict[str, LogCounts]


class Snapshot(BaseModel):
    evaluated_at: datetime
    window_minutes: int
    queue_limit: int | None
    prometheus: dict[str, Metric]
    loki: LogSummary


class ProbeReceipt(BaseModel):
    status: Literal["approval_required", "publish_unconfirmed", "queued", "completed"]
    task_id: UUID | None = None
    result: TaskResult | None = None


class Sample(BaseModel):
    metric: dict[str, str]
    value: tuple[float, float]


class Vector(BaseModel):
    result_type: Literal["vector"] = Field(alias="resultType")
    result: list[Sample]


async def query_vector(
    http: httpx.AsyncClient, url: str, query: str, evaluated_at: datetime
) -> list[Sample] | None:
    try:
        async with asyncio.timeout(4):
            response = await http.get(
                url, params={"query": query, "time": evaluated_at.isoformat()}
            )
            response.raise_for_status()
            payload = response.json()
            if payload["status"] == "success":
                return Vector.model_validate(payload["data"]).result
    except (httpx.HTTPError, TimeoutError, KeyError, TypeError, ValueError):
        pass
    return None


def scalar_reading(samples: list[Sample] | None) -> Metric:
    if samples is None:
        return Metric(status="unavailable")
    if len(samples) != 1 or not isfinite(samples[0].value[1]):
        return Metric(status="no_data")
    return Metric(status="ok", value=samples[0].value[1])


def log_summary(samples: list[Sample] | None) -> LogSummary:
    if samples is None:
        return LogSummary(status="unavailable", services={})
    services: dict[str, LogCounts] = {}
    for sample in samples:
        service = sample.metric.get("service", "")
        level = sample.metric.get("level")
        value = sample.value[1]
        if service not in SERVICES or not isfinite(value) or value <= 0 or value % 1:
            continue
        counts = services.setdefault(service, LogCounts())
        count = int(value)
        counts.lines += count
        if level == "WARNING":
            counts.warnings += count
        elif level in {"ERROR", "CRITICAL"}:
            counts.errors += count
    return LogSummary(status="ok" if services else "no_data", services=services)


async def inspect_pipeline(http: httpx.AsyncClient, config: Config) -> Snapshot:
    queue = json.dumps(config.rabbitmq_queue, ensure_ascii=False)
    dead = json.dumps(f"{config.rabbitmq_queue}.dlq", ensure_ascii=False)
    window = f"[{WINDOW_MINUTES}m]"
    prom_queries = {
        "queue_ready": f"sum(rabbitmq_detailed_queue_messages_ready{{queue={queue}}})",
        "queue_unacked": f"sum(rabbitmq_detailed_queue_messages_unacked{{queue={queue}}})",
        "dlq_ready": f"sum(rabbitmq_detailed_queue_messages_ready{{queue={dead}}})",
        "worker_success_per_second": (
            f'sum(rate(pipeline_worker_processed_total{{result="ok"}}{window}))'
        ),
        "inference_p95_seconds": (
            "histogram_quantile(0.95, "
            f"sum by (le)(rate(pipeline_inference_duration_seconds_bucket{window})))"
        ),
    }
    logs = (
        "sum by (service, level) (count_over_time("
        f'{{service=~"{"|".join(SERVICES)}",level=~".+"}}{window}))'
    )
    evaluated_at = datetime.now(UTC)
    prom_url = f"{config.agent_prometheus_url.rstrip('/')}/api/v1/query"
    loki_url = f"{config.agent_loki_url.rstrip('/')}/loki/api/v1/query"
    logs_vector, *metrics = await asyncio.gather(
        query_vector(http, loki_url, logs, evaluated_at),
        *(query_vector(http, prom_url, query, evaluated_at) for query in prom_queries.values()),
    )
    return Snapshot(
        evaluated_at=evaluated_at,
        window_minutes=WINDOW_MINUTES,
        queue_limit=config.rabbitmq_queue_max_length if config.backpressure_enabled else None,
        prometheus={
            name: scalar_reading(samples)
            for name, samples in zip(prom_queries, metrics, strict=True)
        },
        loki=log_summary(logs_vector),
    )
