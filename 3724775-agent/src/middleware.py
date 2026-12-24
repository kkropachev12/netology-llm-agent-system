"""Динамические инструкции, выбор инструментов, аудит и согласование заявок."""

import logging
from collections.abc import Callable
from time import perf_counter
from typing import Any

from langchain.agents.middleware import (
    ModelRequest,
    ModelResponse,
    after_model,
    before_agent,
    before_model,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from .state import CustomState
from .tools import create_booking_request

logger = logging.getLogger(__name__)
BOOKING_TOOL = create_booking_request.name


@dynamic_prompt
def travel_dynamic_prompt(request: ModelRequest) -> str:
    state = request.state
    mode = state.get("response_mode", "brief")
    style = (
        "Режим detailed: дай структурированное объяснение с заголовками, разбивкой "
        "затрат при расчёте сметы и замечаниями о политике. В вопросах о правилах выдели разделы "
        "«Правила», «Применение к вашей поездке» и «Согласование»: объясни каждое "
        "правило, приведи пример расчёта на основании известного маршрута и бюджета "
        "и объясни условия согласования. При повторном вопросе переработай ответ "
        "согласно текущему режиму, добавив детали."
        if mode == "detailed"
        else "Режим brief: ответ максимум из трёх коротких пунктов, до 55 слов. "
        "Без вступления и отдельных заголовков. Объединяй связанные правила в одном "
        "пункте; без примеров и повторов."
    )
    permission = (
        "Создание заявки доступно при явной просьбе сотрудника. Для create_booking_request "
        "обязательны только имя сотрудника, город, число ночей, полная стоимость и описание. "
        "Если они известны из запроса или состояния, вызывай инструмент сразу, даже при "
        "превышении общего бюджета: решение принимает человек. Используй указанную стоимость; "
        "не требуй отдельную разбивку расходов или дополнительное подтверждение сотрудника."
        if state.get("booking_enabled", False)
        else "Создание заявки отключено; объясни это при просьбе оформить заявку."
    )
    return (
        f"Ты помощник по корпоративным командировкам. Отвечай на русском. {style} "
        "Каталог и реестр учебные. Для поиска, расчётов и правил пользуйся инструментами. "
        "Если пользователь не повторил имя, город или бюджет, бери их из состояния; "
        "для отсутствующих обязательных данных задай уточняющий вопрос. "
        "После отказа согласующего сообщи об отказе и не повторяй вызов заявки. "
        f"Сотрудник: {state.get('user_name', 'не указан')}. "
        f"Город по умолчанию: {state.get('preferred_city', 'не указан')}. "
        f"Общий бюджет (руб.): {state.get('budget_limit_rub', 'не указан')}. "
        f"Сообщений в истории: {len(state.get('messages', []))}. "
        f"{permission} {style}"
    )


@before_agent(state_schema=CustomState)
def count_turn(state: CustomState, runtime: Runtime) -> dict:
    return {"turn_count": state.get("turn_count", 0) + 1}


@before_model(state_schema=CustomState)
def log_state(state: CustomState, runtime: Runtime) -> None:
    logger.info(
        "Ход %s: город=%s, бюджет=%s, режим=%s, заявки=%s, сообщений=%s",
        state.get("turn_count"),
        state.get("preferred_city"),
        state.get("budget_limit_rub"),
        state.get("response_mode"),
        state.get("booking_enabled"),
        len(state["messages"]),
    )


@wrap_model_call(state_schema=CustomState)
def select_tools(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    active_tools = [
        tool for tool in request.tools
        if tool.name != BOOKING_TOOL or request.state.get("booking_enabled", False)
    ]
    names = [tool.name for tool in active_tools]
    started = perf_counter()
    response = handler(request.override(
        tools=active_tools,
        model_settings={**request.model_settings, "parallel_tool_calls": False},
    ))
    elapsed_ms = round((perf_counter() - started) * 1000, 1)
    for message in response.result:
        if isinstance(message, AIMessage):
            message.response_metadata["travel_audit"] = {
                "active_tools": names,
                "latency_ms": elapsed_ms,
            }
    logger.info("Ход %s: инструменты=%s, модель %.1f мс", request.state.get("turn_count"), names, elapsed_ms)
    return response


@after_model(state_schema=CustomState)
def record_audit(state: CustomState, runtime: Runtime) -> dict:
    message = state["messages"][-1]
    if not isinstance(message, AIMessage):
        return {}
    event = {
        "turn": state.get("turn_count"),
        "user_name": state.get("user_name"),
        "preferred_city": state.get("preferred_city"),
        "response_mode": state.get("response_mode", "brief"),
        "budget_limit_rub": state.get("budget_limit_rub"),
        "booking_enabled": state.get("booking_enabled", False),
        "message_count": len(state["messages"]),
        "tool_calls": message.tool_calls,
        **message.response_metadata.get("travel_audit", {}),
    }
    return {"audit_events": [*state.get("audit_events", []), event]}


@wrap_tool_call(state_schema=CustomState)
def booking_approval(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    call = request.tool_call
    if call["name"] != BOOKING_TOOL:
        return handler(request)

    def blocked(reason: str) -> ToolMessage:
        return ToolMessage(
            content=reason,
            tool_call_id=call["id"],
            name=BOOKING_TOOL,
            status="error",
        )

    state = request.state
    if not state.get("booking_enabled", False):
        return blocked("Создание заявки отключено настройками сотрудника.")

    try:
        args = create_booking_request.args_schema.model_validate(call["args"]).model_dump()
    except ValidationError:
        return blocked("Некорректные данные заявки. Уточните обязательные параметры.")

    limit = state.get("budget_limit_rub")
    decision: Any = interrupt({
        "action": BOOKING_TOOL,
        "booking": args,
        "employee_name_from_state": state.get("user_name"),
        "budget_limit_rub": limit,
        "budget_exceeded": limit is not None and args["total_cost_rub"] > limit,
        "turn": state.get("turn_count"),
        "instructions": "Ответьте словарём с approved (bool), reviewer и comment.",
    })
    if not isinstance(decision, dict) or decision.get("approved") is not True:
        comment = decision.get("comment", "") if isinstance(decision, dict) else ""
        reviewer = decision.get("reviewer", "не указан") if isinstance(decision, dict) else "не указан"
        logger.info("Заявка отклонена: %s (%s)", reviewer, comment)
        return blocked(f"Заявка отклонена согласующим ({reviewer}). Причина: {comment}")

    logger.info("Заявка согласована: %s", decision.get("reviewer"))
    return handler(request)
