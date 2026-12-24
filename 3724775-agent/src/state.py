"""Состояние, сохраняемое между вызовами агента."""

from typing import NotRequired, TypedDict

from langchain.agents import AgentState


class TravelProfile(TypedDict, total=False):
    user_name: str
    preferred_city: str
    response_mode: str
    budget_limit_rub: float
    booking_enabled: bool


class CustomState(AgentState):
    user_name: NotRequired[str]
    preferred_city: NotRequired[str]
    response_mode: NotRequired[str]
    budget_limit_rub: NotRequired[float]
    booking_enabled: NotRequired[bool]
    turn_count: NotRequired[int]
    audit_events: NotRequired[list[dict]]
