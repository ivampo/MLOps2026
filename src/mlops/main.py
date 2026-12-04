import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.metadata import version as package_version

import httpx
from fastapi import FastAPI, Request, Response
from opentelemetry import propagate, trace

from mlops.agent import Agent
from mlops.api import healthz, process, v1
from mlops.config import get_config
from mlops.db import get_engine
from mlops.messaging import create_broker, declare_queues
from mlops.model import ModelCache, load_model
from mlops.storage import init_storage
from mlops.telemetry import instruments, operation, setup_telemetry

logger = logging.getLogger(__name__)


access_logger = logging.getLogger("mlops.access")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    config = get_config()
    setup_telemetry("api", config.inference_delay, config.rabbitmq_queue_max_length)
    app.state.engine = get_engine(config)
    app.state.broker = create_broker(config)
    app.state.publish_slots = asyncio.Queue(maxsize=config.api_max_inflight)
    try:
        await init_storage(app.state.engine)
        await app.state.broker.connect()
        await declare_queues(app.state.broker, config)
        app.state.model_cache = ModelCache(config, await asyncio.to_thread(load_model, config))
        logger.info(
            "app started",
            extra={
                "fields": {
                    "version": package_version("mlops"),
                    "log_level": config.log_level,
                    "postgres_host": config.postgres_host,
                    "postgres_db": config.postgres_db,
                    "model": app.state.model_cache.active.info.model_dump(),
                }
            },
        )
        async with httpx.AsyncClient(timeout=30, trust_env=False) as http:
            app.state.agent = Agent(config, http)
            yield
    finally:
        logger.info("graceful shutdown started")
        if hasattr(app.state, "model_cache"):
            del app.state.model_cache
        await app.state.broker.stop()
        await app.state.engine.dispose()
        logger.info("engine disposed")
        logger.info("graceful shutdown completed")


app = FastAPI(lifespan=lifespan)
app.include_router(v1.router)
app.include_router(healthz.router)
app.include_router(process.router)


@app.middleware("http")
async def log_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    started = time.perf_counter()
    request_path = request.url.path
    status = 500
    with operation(
        request.method,
        context=propagate.extract(request.headers),
        kind=trace.SpanKind.SERVER,
    ) as span:
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = route.path if route else "unmatched"
            if route:
                concrete = route.path_format.format(**request.path_params)
                if concrete and request_path.endswith(concrete):
                    path = request_path[: -len(concrete)] + route.path_format
            elapsed = time.perf_counter() - started
            span.update_name(f"{request.method} {path}")
            span.set_attribute("http.response.status_code", status)
            if status >= 500:
                span.set_status(trace.StatusCode.ERROR)
            instruments.api_requests.add(1, {"route": path, "status": status})
            instruments.api_duration.record(elapsed, {"route": path})
            level = logging.DEBUG if path in ("/healthz", "/api/v1/health") else logging.INFO
            if status >= 500:
                level = logging.WARNING
            access_logger.log(
                level,
                "request",
                extra={
                    "fields": {
                        "method": request.method,
                        "path": path,
                        "status": status,
                        "duration_ms": round(elapsed * 1000, 2),
                    }
                },
            )
