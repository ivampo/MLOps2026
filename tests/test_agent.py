import asyncio
import json
from unittest.mock import AsyncMock
from uuid import UUID

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy.exc import SQLAlchemyError

from mlops.agent import Agent
from mlops.api.v1.agent import PROBE_SAMPLE
from mlops.config import get_config
from mlops.main import app
from mlops.schemas import TaskMessage, TaskResult


def tool_call(name, identifier="call-1", arguments="{}"):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def completion(*, calls=None, answer=None):
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "tool_calls": calls,
                        "content": answer,
                    }
                }
            ]
        },
    )


def vector(*samples):
    rows = [{"metric": labels, "value": [100, str(value)]} for labels, value in samples]
    return httpx.Response(
        200, json={"status": "success", "data": {"resultType": "vector", "result": rows}}
    )


@pytest.fixture(autouse=True)
def _agent_config(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "test-only-key")
    monkeypatch.setenv("AGENT_BASE_URL", "https://model.invalid/v1")
    monkeypatch.setenv("AGENT_PROMETHEUS_URL", "http://prometheus")
    monkeypatch.setenv("AGENT_LOKI_URL", "http://loki")
    monkeypatch.setenv("RABBITMQ_QUEUE", "iris.custom")


async def ask(client, monkeypatch, dispatch, **request):
    transport = httpx.MockTransport(dispatch)
    async with httpx.AsyncClient(transport=transport) as upstream:
        monkeypatch.setattr(app.state, "agent", Agent(get_config(), upstream))
        return await client.post("/api/v1/agent", json={"message": "Проверь конвейер", **request})


async def test_question_uses_aggregates_and_distinguishes_missing_data(client, monkeypatch):
    monkeypatch.setenv("BACKPRESSURE_ENABLED", "false")
    tool_outputs = []

    def dispatch(request):
        if request.method == "POST":
            assert request.url.host == "model.invalid"
            assert request.headers["authorization"] == "Bearer test-only-key"
            messages = json.loads(request.content)["messages"]
            if messages[-1]["role"] == "user":
                return completion(calls=[tool_call("inspect_pipeline")])
            tool_outputs.append(json.loads(messages[-1]["content"]))
            return completion(answer="Очередь содержит 4 задачи. Логи воркера содержат 2 ошибки.")

        assert "authorization" not in request.headers
        query = request.url.params["query"]
        if request.url.host == "loki":
            assert "count_over_time" in query
            return vector(
                ({"service": "worker", "level": "INFO", "private": "ignored-secret"}, 10),
                ({"service": "worker", "level": "ERROR"}, 2),
            )
        if 'queue="iris.custom"' in query and "_ready" in query:
            return vector(({}, 4))
        if "_unacked" in query:
            return vector(({}, 0))
        if "histogram_quantile" in query:
            return vector(({}, "NaN"))
        if "rate(" in query:
            return httpx.Response(503)
        assert 'queue="iris.custom.dlq"' in query
        return vector()

    get_config.cache_clear()
    response = await ask(client, monkeypatch, dispatch)
    assert response.status_code == 200
    body = response.json()
    snapshot = body["snapshot"]
    assert body["status"] == "answered"
    assert body["probe"] is None
    assert snapshot["queue_limit"] is None
    assert snapshot["prometheus"] == {
        "queue_ready": {"status": "ok", "value": 4},
        "queue_unacked": {"status": "ok", "value": 0},
        "dlq_ready": {"status": "no_data", "value": None},
        "inference_p95_seconds": {"status": "no_data", "value": None},
        "worker_success_per_second": {"status": "unavailable", "value": None},
    }
    assert snapshot["loki"]["services"] == {"worker": {"lines": 12, "warnings": 0, "errors": 2}}
    assert tool_outputs == [snapshot]
    assert "ignored-secret" not in json.dumps(tool_outputs)


@pytest.mark.parametrize("allow", [False, True])
async def test_probe_permission_and_duplicate_calls(client, monkeypatch, loaded_model, allow):
    result = TaskResult(
        model=loaded_model.info,
        predictions=loaded_model.predict([PROBE_SAMPLE]),
        processing_ms=100,
        total_ms=110,
    )
    read = AsyncMock(side_effect=[None, result])
    monkeypatch.setattr("mlops.api.v1.agent.get_result", read)
    tool_outputs = []

    def dispatch(request):
        messages = json.loads(request.content)["messages"]
        if messages[-1]["role"] == "user":
            return completion(
                calls=[
                    tool_call("run_probe"),
                    tool_call("run_probe", "call-2"),
                    tool_call("run_probe", "call-3", arguments='{"unexpected":true}'),
                    tool_call("unknown", "call-4"),
                ]
            )
        tool_outputs.extend(json.loads(message["content"]) for message in messages[3:])
        return completion(answer="Получена квитанция проверки.")

    response = await ask(client, monkeypatch, dispatch, allow_probe=allow)
    assert response.status_code == 200
    receipt = response.json()["probe"]
    assert tool_outputs == [
        receipt,
        receipt,
        {"error": "invalid_tool_arguments"},
        {"error": "unknown_tool"},
    ]
    publish = app.state.broker.publish
    if allow:
        assert receipt["status"] == "completed"
        assert receipt["result"] == result.model_dump(mode="json")
        publish.assert_awaited_once()
        message = TaskMessage.model_validate(publish.await_args.args[0])
        assert message.task_id == UUID(receipt["task_id"])
        assert message.samples == [PROBE_SAMPLE]
        assert message.submitted_at.tzinfo is not None
        assert publish.await_args.kwargs["queue"] == "iris.custom"
        assert publish.await_args.kwargs["mandatory"] is True
        read.assert_awaited_with(app.state.engine, message.task_id)
    else:
        assert receipt["status"] == "approval_required"
        assert receipt["task_id"] is None
        publish.assert_not_awaited()
        read.assert_not_awaited()
    assert app.state.publish_slots.empty()


def probe_then_unavailable(request):
    if json.loads(request.content)["messages"][-1]["role"] == "user":
        return completion(calls=[tool_call("run_probe")])
    return httpx.Response(429)


async def test_gateway_error_keeps_confirmed_probe(client, monkeypatch):
    read = AsyncMock(side_effect=SQLAlchemyError("storage unavailable"))
    monkeypatch.setattr("mlops.api.v1.agent.get_result", read)
    response = await ask(client, monkeypatch, probe_then_unavailable, allow_probe=True)

    assert response.status_code == 200
    assert response.json()["status"] == "gateway_unavailable"
    receipt = response.json()["probe"]
    assert receipt["status"] == "queued"
    read.assert_awaited_once_with(app.state.engine, UUID(receipt["task_id"]))
    app.state.broker.publish.assert_awaited_once()


async def test_probe_respects_publisher_capacity(client, monkeypatch):
    slots = asyncio.Queue(maxsize=1)
    slots.put_nowait(None)
    monkeypatch.setattr(app.state, "publish_slots", slots)
    read = AsyncMock()
    monkeypatch.setattr("mlops.api.v1.agent.get_result", read)
    response = await ask(client, monkeypatch, probe_then_unavailable, allow_probe=True)

    assert response.status_code == 200
    receipt = response.json()["probe"]
    assert receipt["status"] == "publish_unconfirmed"
    assert receipt["task_id"]
    app.state.broker.publish.assert_not_awaited()
    read.assert_not_awaited()
    assert slots.full()


async def test_gateway_failure_without_tool_data_returns_502(client, monkeypatch):
    response = await ask(client, monkeypatch, lambda request: httpx.Response(429))
    assert response.status_code == 502
    assert response.json()["status"] == "gateway_unavailable"


async def test_missing_key_disables_only_agent(client, monkeypatch):
    config_without_key = get_config().model_copy(update={"agent_api_key": SecretStr("")})
    monkeypatch.setattr(app.state.agent, "config", config_without_key)
    assert (await client.post("/api/v1/agent", json={"message": "Привет"})).status_code == 503
    assert (await client.get("/healthz")).status_code == 200


async def test_tool_loop_is_bounded(client, monkeypatch):
    choices = []

    def dispatch(request):
        choices.append(json.loads(request.content)["tool_choice"])
        return completion(calls=[tool_call("arbitrary", arguments="invalid-json")])

    response = await ask(client, monkeypatch, dispatch)
    assert response.json()["status"] == "tool_limit"
    assert choices == ["auto", "auto", "none"]
