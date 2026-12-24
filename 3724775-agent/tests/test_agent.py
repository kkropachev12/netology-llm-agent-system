"""Проверки инструментов, графа и диалога с реальной моделью."""

import json
import os
from dataclasses import replace
from typing import get_type_hints

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.agent import build_travel_agent, resume_interrupt, run_turn
from src.config import AgentSettings, build_chat_model
from src.middleware import BOOKING_TOOL
from src.state import CustomState
from src.tools import (
    TRAVEL_TOOLS,
    booking_ledger,
    calculate_trip_budget,
    create_booking_request,
    get_travel_policy,
    search_travel_options,
)


class ScriptedModel(FakeMessagesListChatModel):
    bound_tools: list[list[str]] = []
    prompts: list[str] = []

    def bind_tools(self, tools, **kwargs):
        self.bound_tools.append([tool.name for tool in tools])
        return self

    def _generate(self, messages, **kwargs):
        self.prompts.append(next(msg.content for msg in messages if isinstance(msg, SystemMessage)))
        return super()._generate(messages, **kwargs)


PROFILE = {
    "user_name": "Анна",
    "preferred_city": "Казань",
    "budget_limit_rub": 30000,
    "response_mode": "brief",
    "booking_enabled": False,
}
BOOKING_ARGS = {
    "employee_name": "Анна",
    "city": "Казань",
    "nights": 3,
    "total_cost_rub": 24000,
    "details": "Экономперелёт, гостиница Волга, стандартные суточные",
}


def test_search_options_and_budget():
    result = json.loads(search_travel_options.invoke({
        "city": "Казань", "nights": 3, "max_budget_rub": 30000,
    }))
    assert result["minimum_total_rub"] == 24000
    assert [item["total_rub"] for item in result["options"]] == [24000, 29100]
    too_expensive = json.loads(search_travel_options.invoke({
        "city": "Казань", "nights": 3, "max_budget_rub": 1000,
    }))
    assert too_expensive["options"] == []
    assert too_expensive["minimum_total_rub"] == 24000


@pytest.mark.parametrize("hotel_rate,meal_tier,expected,policy_ok", [
    (3400, "standard", 24000, True),
    (7500, "extended", 38700, False),
])
def test_calculation(hotel_rate, meal_tier, expected, policy_ok):
    result = json.loads(calculate_trip_budget.invoke({
        "city": "Казань", "nights": 3, "flight_cost_rub": 9000,
        "hotel_per_night_rub": hotel_rate, "meal_tier": meal_tier,
    }))
    assert result["total_rub"] == expected
    assert result["days"] == 4
    assert result["hotel_policy_ok"] is policy_ok
    assert result["meal_approval_required"] is (meal_tier == "extended")


def test_policy():
    assert "1200" in json.loads(get_travel_policy.invoke({"topic": "суточные"}))["суточные"]
    assert len(json.loads(get_travel_policy.invoke({"topic": "все"}))) == 4


def test_booking_tool():
    before = len(booking_ledger())
    result = json.loads(create_booking_request.invoke(BOOKING_ARGS))
    assert result["booking_id"].startswith("TRIP-")
    assert len(booking_ledger()) == before + 1
    assert booking_ledger()[-1] == result


def test_state_prompt_and_dynamic_tools():
    assert {"messages", *PROFILE, "turn_count", "audit_events"} <= get_type_hints(CustomState).keys()
    model = ScriptedModel(responses=[AIMessage(content="Ответ"), AIMessage(content="Подробно")])
    agent = build_travel_agent(model)
    initial = run_turn(agent, "profile", "Какие правила?", state_updates=PROFILE)
    detailed = run_turn(agent, "profile", "Какие правила?", state_updates={
        "response_mode": "detailed", "booking_enabled": True,
    })

    assert "максимум из трёх" in model.prompts[0]
    assert "структурированное объяснение" in model.prompts[1]
    assert all("Казань" in prompt and "30000" in prompt and "Анна" in prompt for prompt in model.prompts)
    assert BOOKING_TOOL not in model.bound_tools[0]
    assert set(model.bound_tools[1]) == {tool.name for tool in TRAVEL_TOOLS}
    assert initial["turn_count"] == 1 and detailed["turn_count"] == 2
    assert detailed["preferred_city"] == "Казань"
    assert len([msg for msg in detailed["messages"] if isinstance(msg, HumanMessage)]) == 2
    assert len(detailed["audit_events"]) == 2
    assert detailed["audit_events"][-1]["active_tools"] == model.bound_tools[1]
    assert detailed["audit_events"][-1]["latency_ms"] >= 0

    separate = run_turn(agent, "separate", "Привет")
    assert separate["turn_count"] == 1
    assert "preferred_city" not in separate


@pytest.mark.parametrize("approved,total_cost", [(True, 24000), (False, 34000)])
def test_interrupt_resume(approved, total_cost):
    args = {**BOOKING_ARGS, "total_cost_rub": total_cost}
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": BOOKING_TOOL, "args": args, "id": "booking-1",
        }]),
        AIMessage(content="Решение получено"),
    ])
    agent = build_travel_agent(model)
    before = len(booking_ledger())
    paused = run_turn(agent, "booking", "Создай заявку", state_updates={
        **PROFILE, "booking_enabled": True,
    })
    payload = paused["__interrupt__"][0].value
    assert payload["booking"] == args
    assert payload["employee_name_from_state"] == "Анна"
    assert payload["budget_limit_rub"] == 30000
    assert payload["budget_exceeded"] is (total_cost > 30000)
    assert len(booking_ledger()) == before
    assert not any(isinstance(msg, ToolMessage) for msg in paused["messages"])

    resumed = resume_interrupt(agent, "booking", approved=approved, reviewer="Руководитель", comment="Решение")
    assert not resumed.get("__interrupt__")
    assert resumed["turn_count"] == 1
    messages = [msg for msg in resumed["messages"] if isinstance(msg, ToolMessage)]
    assert len(messages) == 1
    if approved:
        assert json.loads(messages[0].content)["status"] == "created"
        assert len(booking_ledger()) == before + 1
    else:
        assert "отклонена" in messages[0].content
        assert len(booking_ledger()) == before


def test_run_turn_rejects_pending_interrupt():
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": BOOKING_TOOL, "args": BOOKING_ARGS, "id": "booking-1",
        }]),
        AIMessage(content="Заявка согласована"),
    ])
    agent = build_travel_agent(model)
    before = len(booking_ledger())
    paused = run_turn(agent, "booking", "Создай заявку", state_updates={
        **PROFILE, "booking_enabled": True,
    })
    config = {"configurable": {"thread_id": "booking"}}
    snapshot = agent.get_state(config)
    assert snapshot.interrupts == tuple(paused["__interrupt__"])

    with pytest.raises(RuntimeError, match="Pending human-in-the-loop interrupt must be resolved"):
        run_turn(agent, "booking", "Другой запрос")

    after = agent.get_state(config)
    assert after.interrupts == snapshot.interrupts
    assert after.values == snapshot.values
    assert len(booking_ledger()) == before

    resumed = resume_interrupt(agent, "booking", approved=True, reviewer="Руководитель", comment="Решение")
    assert not resumed.get("__interrupt__")
    assert not agent.get_state(config).interrupts
    assert resumed["turn_count"] == 1
    assert len(booking_ledger()) == before + 1
    assert resumed["messages"][-1].content == "Заявка согласована"


def test_resume_interrupt_rejects_thread_without_pending_interrupt():
    agent = build_travel_agent(ScriptedModel(responses=[AIMessage(content="Ответ")]))
    run_turn(agent, "completed", "Привет")
    for thread in ("new", "completed"):
        with pytest.raises(RuntimeError, match="No pending interrupt to resume for this thread"):
            resume_interrupt(agent, thread, approved=True, reviewer="Руководитель", comment="Решение")


@pytest.mark.parametrize("base_url", ["", " \t "])
def test_blank_openai_base_url(monkeypatch, base_url):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr("src.config.dotenv_values", lambda path: {"OPENAI_BASE_URL": base_url})

    settings = AgentSettings.from_env()
    assert settings.base_url is None
    model = build_chat_model(settings)
    assert model.openai_api_base == "https://api.openai.com/v1"
    assert str(model.root_client.base_url) == "https://api.openai.com/v1/"
    assert "OPENAI_BASE_URL" not in os.environ


def test_gpt6_uses_direct_openai_and_chat_completions(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    model = build_chat_model(AgentSettings(
        api_key="test-key", model="gpt-6-luna", base_url="https://openrouter.ai/api/v1",
    ))
    assert str(model.root_client.base_url) == "https://api.openai.com/v1/"
    assert model.reasoning_effort == "none"
    assert model.use_responses_api is False
    assert model.temperature == 0
    assert model.max_tokens == 650
    assert "max_tokens" not in model._default_params
    assert model._default_params["max_completion_tokens"] == 650


def _calls(state, start):
    return [
        call for msg in state["messages"][start:] if isinstance(msg, AIMessage)
        for call in msg.tool_calls
    ]


def test_live_dialogue():
    settings = replace(AgentSettings.from_env(), model="gpt-6-luna")
    agent = build_travel_agent(build_chat_model(settings))
    thread = "live"
    state = run_turn(agent, thread, "Найди варианты поездки на 2 ночи.", state_updates=PROFILE)
    assert any(call["name"] == "search_travel_options" for call in _calls(state, 0))
    question = "Какие правила командировок действуют?"
    start = len(state["messages"])
    state = run_turn(agent, thread, question)
    assert any(call["name"] == "get_travel_policy" for call in _calls(state, start))
    brief = state["messages"][-1].content
    state = run_turn(agent, thread, question, state_updates={"response_mode": "detailed"})
    detailed = state["messages"][-1].content
    assert isinstance(brief, str) and isinstance(detailed, str)
    assert len(detailed) > len(brief)

    start = len(state["messages"])
    state = run_turn(agent, thread, "Подбери вариант на 3 ночи и рассчитай полную стоимость самого дешёвого.")
    calls = _calls(state, start)
    search = next(call for call in calls if call["name"] == "search_travel_options")
    assert search["args"] == {"city": "Казань", "nights": 3, "max_budget_rub": 30000}
    assert any(call["name"] == "calculate_trip_budget" for call in calls)
    assert state["user_name"] == "Анна" and state["turn_count"] == 4

    before = len(booking_ledger())
    state = run_turn(agent, thread, "Можешь оформить заявку на выбранную поездку?")
    assert BOOKING_TOOL not in state["audit_events"][-1]["active_tools"]
    assert not state.get("__interrupt__")
    assert len(booking_ledger()) == before

    state = run_turn(
        agent, thread, "Оформи заявку на выбранную поездку на 3 ночи за 24000 руб.",
        state_updates={"booking_enabled": True},
    )
    assert state.get("__interrupt__"), state["messages"][-1].content
    assert state["__interrupt__"][0].value["booking"]["employee_name"] == "Анна"
    assert len(booking_ledger()) == before
    state = resume_interrupt(agent, thread, approved=True, reviewer="Руководитель", comment="Поездка согласована")
    assert not state.get("__interrupt__")
    assert len(booking_ledger()) == before + 1

    state = run_turn(
        agent, thread,
        "Создай отдельную заявку для Анны в Казань на 3 ночи за 34000 руб.: "
        "перелёт 9000, гостиница Кремль 15300, стандартные суточные 4800, трансфер 4900. "
        "Подтверждаю запрос на отправку руководителю на согласование несмотря на превышение лимита.",
    )
    assert state.get("__interrupt__"), state["messages"][-1].content
    assert state["__interrupt__"][0].value["budget_exceeded"]
    state = resume_interrupt(agent, thread, approved=False, reviewer="Руководитель", comment="Превышен лимит бюджета")
    assert not state.get("__interrupt__")
    assert len(booking_ledger()) == before + 1
    assert state["turn_count"] == 7
    input_tokens = sum((msg.usage_metadata or {}).get("input_tokens", 0) for msg in state["messages"] if isinstance(msg, AIMessage))
    output_tokens = sum((msg.usage_metadata or {}).get("output_tokens", 0) for msg in state["messages"] if isinstance(msg, AIMessage))
    print(f"Live usage: input={input_tokens}, output={output_tokens}")
