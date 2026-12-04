import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from mlops.agent_tools import ProbeReceipt, Snapshot, inspect_pipeline
from mlops.config import Config

logger = logging.getLogger(__name__)
MAX_MODEL_CALLS = 3

SYSTEM_PROMPT = """
Ты дежурный ассистент учебного конвейера Iris. Отвечай кратко на языке пользователя.
Для вопросов о текущей нагрузке, очередях, задержках и логах вызови inspect_pipeline.
Назови источник, время измерения и окно для логов и скоростей. Для текущей очереди
сравни queue_ready с queue_limit, если лимит задан. Статусы no_data и unavailable
означают отсутствие измерения. Ноль используй только если инструмент вернул ноль.
Счётчики логов показывают число строк. Укажи, если причину подтвердить нельзя.
Вызывай run_probe только по прямой просьбе проверить конвейер действием. Это одна
контрольная классификация через RabbitMQ, воркер и PostgreSQL. При approval_required
объясни, как дать разрешение через allow_probe. Покажи полученный task_id и статус.
Считай пробу завершённой только при статусе completed. При queued доступна проверка
GET /api/v1/tasks/{task_id}. При publish_unconfirmed подтверждение публикации не получено.
Менять инфраструктуру, модели и данные пользователя ты не можешь.
""".strip()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    }
    for name, description in (
        (
            "inspect_pipeline",
            "Получить нагрузку RabbitMQ, скорость, p95 и сводку логов за 5 минут.",
        ),
        ("run_probe", "Поставить одну синтетическую задачу Iris и проверить результат в БД."),
    )
]


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    allow_probe: StrictBool = Field(
        default=False, description="Разрешить одну синтетическую задачу"
    )


class AgentResponse(BaseModel):
    status: Literal["answered", "gateway_unavailable", "tool_limit"]
    answer: str
    snapshot: Snapshot | None = None
    probe: ProbeReceipt | None = None


class ToolFunction(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str = Field(min_length=1)
    type: Literal["function"]
    function: ToolFunction


class AssistantMessage(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] | None = Field(default=None, max_length=4)


class Agent:
    def __init__(self, config: Config, http: httpx.AsyncClient) -> None:
        self.config = config
        self.http = http
        self.gateway_slots = asyncio.Semaphore(2)

    async def complete(self, messages: list[dict], *, use_tools: bool) -> AssistantMessage:
        async with asyncio.timeout(30), self.gateway_slots:
            response = await self.http.post(
                f"{self.config.agent_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.config.agent_api_key.get_secret_value()}"},
                json={
                    "model": self.config.agent_model,
                    "messages": messages,
                    "tools": TOOLS,
                    "tool_choice": "auto" if use_tools else "none",
                    "max_tokens": 650,
                    "temperature": 0,
                },
            )
            response.raise_for_status()
            return AssistantMessage.model_validate(response.json()["choices"][0]["message"])

    async def run(
        self, request: AgentRequest, execute_probe: Callable[[], Awaitable[ProbeReceipt]]
    ) -> AgentResponse:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": request.message},
        ]
        snapshot = None
        probe = None
        for turn in range(MAX_MODEL_CALLS):
            use_tools = turn < MAX_MODEL_CALLS - 1
            try:
                message = await self.complete(messages, use_tools=use_tools)
            except (httpx.HTTPError, TimeoutError, KeyError, IndexError, TypeError, ValueError):
                logger.warning("agent gateway request failed")
                return AgentResponse(
                    status="gateway_unavailable",
                    answer="LLM-шлюз недоступен. Полученные данные доступны в полях ответа.",
                    snapshot=snapshot,
                    probe=probe,
                )
            if not message.tool_calls and message.content and message.content.strip():
                return AgentResponse(
                    status="answered",
                    answer=message.content.strip(),
                    snapshot=snapshot,
                    probe=probe,
                )
            if not use_tools or not message.tool_calls:
                break

            messages.append({"role": "assistant", **message.model_dump(exclude_none=True)})
            for call in message.tool_calls:
                tool_result = await self.execute_tool(call, request, execute_probe, snapshot, probe)
                if isinstance(tool_result, Snapshot):
                    snapshot = tool_result
                elif isinstance(tool_result, ProbeReceipt):
                    probe = tool_result
                content = (
                    tool_result.model_dump_json()
                    if isinstance(tool_result, BaseModel)
                    else json.dumps(tool_result, ensure_ascii=False)
                )
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

        return AgentResponse(
            status="tool_limit",
            answer="Достигнут лимит обращений к модели. Проверьте поля snapshot и probe.",
            snapshot=snapshot,
            probe=probe,
        )

    async def execute_tool(
        self,
        call: ToolCall,
        request: AgentRequest,
        execute_probe: Callable[[], Awaitable[ProbeReceipt]],
        snapshot: Snapshot | None,
        probe: ProbeReceipt | None,
    ) -> Snapshot | ProbeReceipt | dict[str, str]:
        try:
            args = json.loads(call.function.arguments)
        except ValueError:
            args = None
        if args != {}:
            return {"error": "invalid_tool_arguments"}
        if call.function.name == "inspect_pipeline":
            return snapshot or await inspect_pipeline(self.http, self.config)
        if call.function.name == "run_probe":
            if not request.allow_probe:
                return ProbeReceipt(status="approval_required")
            return probe or await execute_probe()
        return {"error": "unknown_tool"}
