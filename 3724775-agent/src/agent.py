"""Сборка агента и интерфейс одного хода диалога."""

from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from .config import build_chat_model
from .middleware import (
    booking_approval,
    count_turn,
    log_state,
    record_audit,
    select_tools,
    travel_dynamic_prompt,
)
from .state import CustomState, TravelProfile
from .tools import TRAVEL_TOOLS


def build_travel_agent(model: BaseChatModel | None = None) -> CompiledStateGraph:
    return create_agent(
        model=model if model is not None else build_chat_model(),
        tools=TRAVEL_TOOLS,
        state_schema=CustomState,
        checkpointer=InMemorySaver(),
        middleware=[
            count_turn,
            log_state,
            travel_dynamic_prompt,
            select_tools,
            record_audit,
            booking_approval,
        ],
        name="corporate_travel",
    )


def run_turn(
    agent: CompiledStateGraph,
    thread_id: str,
    message: str,
    *,
    state_updates: TravelProfile | None = None,
) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = agent.get_state(config)
    if getattr(snapshot, "interrupts", ()):
        raise RuntimeError(
            "Pending human-in-the-loop interrupt must be resolved via resume_interrupt() before starting a new turn."
        )
    return agent.invoke(
        {**(state_updates or {}), "messages": [HumanMessage(content=message)]},
        config=config,
    )


def resume_interrupt(
    agent: CompiledStateGraph,
    thread_id: str,
    *,
    approved: bool,
    reviewer: str,
    comment: str,
) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = agent.get_state(config)
    if not getattr(snapshot, "interrupts", ()):
        raise RuntimeError("No pending interrupt to resume for this thread.")
    return agent.invoke(
        Command(resume={"approved": approved, "reviewer": reviewer, "comment": comment}),
        config=config,
    )


def format_state_summary(state: CustomState) -> dict[str, Any]:
    """Короткое представление профиля, истории и последнего обращения к модели."""
    audit = state.get("audit_events", [])
    return {
        "turn_count": state.get("turn_count", 0),
        "user_name": state.get("user_name"),
        "preferred_city": state.get("preferred_city"),
        "response_mode": state.get("response_mode", "brief"),
        "budget_limit_rub": state.get("budget_limit_rub"),
        "booking_enabled": state.get("booking_enabled", False),
        "message_count": len(state.get("messages", [])),
        "model_calls": len(audit),
        "last_active_tools": audit[-1].get("active_tools", []) if audit else [],
        "interrupted": bool(state.get("__interrupt__")),
    }
