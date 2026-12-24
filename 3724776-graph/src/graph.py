from collections import Counter
from time import perf_counter
from typing import Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .config import GraphSettings, build_chat_model
from .middleware import build_agent
from .security import REFUSAL, classify_risk
from .telemetry import MiddlewareRuntimeState, elapsed_ms, timestamp


class GraphState(TypedDict, total=False):
    user_query: str
    prepared_query: str
    run_id: str
    started_at: float
    risk: dict[str, Any]
    security_check: str
    agent_result: str
    user_feedback: str
    is_approved: bool
    improve_attempts: int
    status: str
    response: dict[str, Any]
    audit: list[dict[str, Any]]


def build_graph(settings: GraphSettings | None = None, model: BaseChatModel | None = None,
                runtime: MiddlewareRuntimeState | None = None):
    settings = settings or GraphSettings.from_env()
    runtime = runtime if runtime is not None else MiddlewareRuntimeState()
    agent = build_agent(model if model is not None else build_chat_model(settings), settings, runtime)

    def prepare(state: GraphState) -> dict:
        run = runtime.new_run()
        run.notify("INFO", "Запуск графа")
        return {"run_id": run.run_id, "started_at": perf_counter(), "prepared_query": state["user_query"],
                "status": "in_progress", "improve_attempts": 0, "is_approved": False, "audit": [],
                "user_feedback": "", "agent_result": "", "response": {}}

    def security_preflight(state: GraphState) -> dict:
        risk = classify_risk(state["prepared_query"])
        run = runtime.runs[state["run_id"]]
        if risk["decision"] == "block":
            run.record_security(risk, "security_preflight")
            return {"risk": risk, "security_check": "нет", "status": "blocked", "agent_result": REFUSAL}
        return {"risk": risk, "security_check": "да"}

    def invoke_agent(state: GraphState, query: str) -> dict:
        run = runtime.runs[state["run_id"]]
        result = agent.invoke({"messages": [{"role": "user", "content": query}]}, context=run)
        if run.security_events:
            return {"agent_result": REFUSAL, "security_check": "нет", "status": "blocked",
                    "risk": {key: run.security_events[-1][key] for key in ("risk_score", "intent", "matched_rules", "decision")}}
        if run.limit_message:
            return {"agent_result": run.limit_message, "status": "limit_reached"}
        return {"agent_result": result["messages"][-1].text, "status": "awaiting_approval"}

    def agent_node(state: GraphState) -> dict:
        updates = invoke_agent(state, state["prepared_query"])
        if updates["status"] == "awaiting_approval":
            runtime.runs[state["run_id"]].notify("APPROVAL_REQUIRED", "Требуется подтверждение", attempt=0)
        return updates

    def approval(state: GraphState) -> dict:
        feedback = interrupt({"question": "Подтверждаете ли вы ответ? (yes/no)",
                              "agent_answer": state["agent_result"], "attempt": state["improve_attempts"]})
        return {"user_feedback": str(feedback)}

    def validate(state: GraphState) -> dict:
        approved = state["user_feedback"].strip().casefold() in {"yes", "y", "да"} and bool(state["agent_result"].strip())
        if approved:
            return {"is_approved": True, "status": "approved"}
        runtime.runs[state["run_id"]].notify("WARNING", "Ответ отклонён пользователем или пуст")
        return {"is_approved": False, "status": "rejected"}

    def improve(state: GraphState) -> dict:
        attempts = state["improve_attempts"] + 1
        query = (f"Улучши ответ: добавь конкретики, фактов и рекомендаций. "
                 f"Исходный запрос: {state['prepared_query']}\nПредыдущий ответ: {state['agent_result']}")
        updates = invoke_agent(state, query)
        if updates["status"] == "awaiting_approval":
            run = runtime.runs[state["run_id"]]
            if attempts >= settings.max_improve_attempts:
                updates["status"] = "retries_exhausted"
                run.notify("WARNING", "Достигнут предел попыток улучшения")
            else:
                run.notify("APPROVAL_REQUIRED", "Подтвердите улучшенный ответ", attempt=attempts)
        return {**updates, "improve_attempts": attempts}

    def finalize_end(state: GraphState) -> dict:
        run = runtime.runs[state["run_id"]]
        run.notify("INFO", "Граф завершён", status=state["status"])
        notifications = dict(Counter(event["level"] for event in run.notifications))
        cached_sources = list(dict.fromkeys(tool for row in run.logs if row["event"] == "cache_hit"
                                           for tool in row["source_tools"]))
        envelope = {
            "run_id": run.run_id, "status": state["status"], "answer": state["agent_result"],
            "risk": state["risk"], "approved": state["is_approved"],
            "latency_ms": elapsed_ms(state["started_at"]), "tools_used": run.tools_used(),
            "cached_sources": cached_sources, "call_counts": run.call_counts.copy(),
            "tokens": run.tokens(), "cache_hits": run.cache_hits, "cache_misses": run.cache_misses,
            "latency_saved_ms": round(run.latency_saved_ms, 3), "notifications": notifications,
            "improve_attempts": state["improve_attempts"], "security_events": list(run.security_events),
        }
        audit_entry = {"timestamp": timestamp(), **{key: value for key, value in envelope.items() if key != "answer"}}
        return {"response": envelope, "audit": [*state["audit"], audit_entry]}

    builder = StateGraph(GraphState)
    for name, node in [("prepare", prepare), ("security_preflight", security_preflight), ("agent", agent_node),
                       ("approval", approval), ("validate", validate), ("improve", improve), ("finalize_end", finalize_end)]:
        builder.add_node(name, node)
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "security_preflight")
    builder.add_conditional_edges("security_preflight", lambda s: s["risk"]["decision"],
                                  {"allow": "agent", "block": "finalize_end"})
    builder.add_conditional_edges("agent", lambda s: s["status"] == "awaiting_approval",
                                  {True: "approval", False: "finalize_end"})
    builder.add_edge("approval", "validate")
    builder.add_conditional_edges("validate", lambda s: s["is_approved"],
                                  {True: "finalize_end", False: "improve"})
    builder.add_conditional_edges("improve", lambda s: s["status"] == "awaiting_approval",
                                  {True: "approval", False: "finalize_end"})
    builder.add_edge("finalize_end", END)
    return builder.compile(checkpointer=MemorySaver()), agent, runtime


def export_mermaid(compiled_graph) -> str:
    return compiled_graph.get_graph().draw_mermaid()
