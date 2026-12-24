from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from langgraph.types import Command

from .tools import TOOLS


@dataclass
class ScenarioResult:
    config: dict[str, Any]
    state: dict[str, Any] = field(default_factory=dict)
    path: list[str] = field(default_factory=list)
    interrupts: list[dict[str, Any]] = field(default_factory=list)
    pending: bool = False


def _stream(graph, result: ScenarioResult, value: dict | Command) -> ScenarioResult:
    for event in graph.stream(value, result.config, stream_mode="updates"):
        for name, update in event.items():
            if name == "__interrupt__":
                result.interrupts.extend(item.value for item in update)
            else:
                result.path.append(name)
    snapshot = graph.get_state(result.config)
    result.state = snapshot.values
    result.pending = bool(snapshot.interrupts)
    return result


def resume_approval(graph, result: ScenarioResult, feedback: str) -> ScenarioResult:
    if not result.pending:
        raise ValueError("Граф не ожидает подтверждения")
    return _stream(graph, result, Command(resume=feedback))


def run_graph_scenario(graph, user_query: str, feedback: tuple[str, ...] = ("yes",)) -> ScenarioResult:
    result = ScenarioResult(config={"configurable": {"thread_id": uuid4().hex}})
    _stream(graph, result, {"user_query": user_query})
    for answer in feedback:
        if not result.pending:
            break
        resume_approval(graph, result, answer)
    return result


def run_tool_verification_suite() -> list[dict[str, Any]]:
    cases = [
        ("get_weather", "valid", {"city": " Екатеринбург "}, "-8 °C"),
        ("get_weather", "edge", {"city": "Атлантида"}, "Город не найден"),
        ("search_ai_news", "valid", {"topic": "ИИ", "limit": 2}, "LangGraph"),
        ("search_ai_news", "edge", {"topic": "ИИ", "limit": 0}, "Допустимый limit"),
        ("calculate_expression", "valid", {"expression": "(2 + 3) * 4 ** 2"}, "80"),
        ("calculate_expression", "edge", {"expression": "1/0"}, "Ошибка вычисления"),
        ("calculate_expression", "edge", {"expression": "__import__('os')"}, "Ошибка вычисления"),
        ("check_service_status", "valid", {"service_name": "Qdrant"}, "degraded"),
        ("check_service_status", "edge", {"service_name": "unknown"}, "Сервис не найден"),
    ]
    tools = {tool.name: tool for tool in TOOLS}
    rows = []
    for name, case, arguments, expected in cases:
        output = tools[name].invoke(arguments)
        rows.append({"tool": name, "case": case, "arguments": arguments, "output": output,
                     "expected": expected, "passed": expected in output})
    return rows
