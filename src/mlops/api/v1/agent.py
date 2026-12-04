import asyncio
import logging
from datetime import UTC, datetime
from functools import partial
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Request, Response
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from mlops.agent import Agent, AgentRequest, AgentResponse
from mlops.agent_tools import ProbeReceipt
from mlops.api.v1.tasks import enqueue_task
from mlops.schemas import IrisFeatures, TaskMessage
from mlops.storage import get_result
from mlops.telemetry import task_context

router = APIRouter(tags=["agent"])
logger = logging.getLogger(__name__)
PROBE_SAMPLE = IrisFeatures(sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2)
EXAMPLES = {
    "question": {
        "summary": "Спросить о нагрузке и логах",
        "value": {"message": "Какая сейчас нагрузка на очередь и есть ли ошибки в логах?"},
    },
    "probe": {
        "summary": "Запустить контрольную классификацию",
        "value": {"message": "Запусти контрольную классификацию Iris.", "allow_probe": True},
    },
}


async def run_probe(request: Request) -> ProbeReceipt:
    task = TaskMessage(task_id=uuid4(), submitted_at=datetime.now(UTC), samples=[PROBE_SAMPLE])
    try:
        await enqueue_task(request, task)
    except HTTPException:
        return ProbeReceipt(status="publish_unconfirmed", task_id=task.task_id)

    with task_context(str(task.task_id)):
        try:
            async with asyncio.timeout(3):
                while True:
                    result = await get_result(request.app.state.engine, task.task_id)
                    if result is not None:
                        return ProbeReceipt(status="completed", task_id=task.task_id, result=result)
                    await asyncio.sleep(0.2)
        except TimeoutError:
            pass
        except (SQLAlchemyError, OSError, ValidationError):
            logger.warning("agent probe result unavailable")
    return ProbeReceipt(status="queued", task_id=task.task_id)


@router.post(
    "/agent",
    summary="Спросить агента наблюдаемости",
    responses={
        502: {"model": AgentResponse, "description": "LLM-шлюз недоступен"},
        503: {"description": "LLM-ключ не настроен"},
    },
)
async def ask_agent(
    payload: Annotated[AgentRequest, Body(openapi_examples=EXAMPLES)],
    request: Request,
    response: Response,
) -> AgentResponse:
    agent: Agent = request.app.state.agent
    if not agent.config.agent_api_key.get_secret_value():
        raise HTTPException(status_code=503, detail="Set AGENT_API_KEY to enable the agent")
    result = await agent.run(payload, partial(run_probe, request))
    if result.status == "gateway_unavailable" and result.snapshot is None and result.probe is None:
        response.status_code = 502
    return result
