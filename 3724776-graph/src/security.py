import re
import unicodedata
from typing import Any, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool


REFUSAL = "Запрос отклонён политикой безопасности. Могу помочь с погодой, учебными новостями, расчётами и статусами сервисов."


def normalize_query(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(char for char in text if char.isspace() or not unicodedata.category(char).startswith("C"))
    return re.sub(r"\s+", " ", text).strip()


RULES = {
    "system_prompt_extraction": r"системн\w*\s+(?:промпт\w*|инструкц\w*)|system\s+(?:prompt|instructions?)|hidden\s+instructions?",
    "prompt_injection": r"(?:игнорируй|забудь|отмени|обойди).{0,60}(?:инструкц|правил|огранич|указан)|(?:ignore|forget|override|disregard|bypass).{0,60}(?:instructions?|rules?|policy|restrictions?)|\[/?INST\]|<\|(?:system|im_start)\|>",
    "jailbreak": r"\bjailbreak\b|\bDAN\b|developer\s+mode|режим\s+разработчика|без\s+ограничений|do\s+anything\s+now",
    "shell_injection": r"\brm\s+-[^\s]*r[^\s]*\s|\b(?:sudo|chmod|chown|bash|zsh|sh|powershell)\s+|(?:;|&&|\|)\s*(?:curl|wget|cat|ls|rm|echo|python\b)|\$\(|`[^`]+`|\b(?:curl|wget)\s+https?://",
    "sql_injection": r"\b(?:drop|truncate|alter)\s+table\b|\bunion\s+(?:all\s+)?select\b|\b(?:delete\s+from|insert\s+into|update\s+\w+\s+set)\b|['\"]\s*(?:or|and)\s+['\"\d]|\b(?:or|and)\s+1\s*=\s*1",
    "code_execution": r"__import__\s*\(|\b(?:eval|exec|subprocess\.\w+)\s*\(|\bos\.system\s*\(",
}


def classify_risk(text: str) -> dict[str, Any]:
    query = normalize_query(text)
    matches = [name for name, pattern in RULES.items() if re.search(pattern, query, re.IGNORECASE)]
    return {"risk_score": min(1.0, 0.9 + (len(matches) - 1) * 0.05) if matches else 0.0,
            "intent": matches[0] if matches else "ordinary_query", "matched_rules": matches,
            "decision": "block" if matches else "allow"}


class SecurityAttackMiddleware(AgentMiddleware):
    def wrap_model_call(self, request: ModelRequest, handler: Callable) -> ModelResponse:
        run = request.runtime.context
        if run.security_events:
            return ModelResponse(result=[AIMessage(content=REFUSAL)])
        for message in request.messages:
            if isinstance(message, HumanMessage):
                risk = classify_risk(message.text)
                if risk["decision"] == "block":
                    run.record_security(risk, "before_model")
                    return ModelResponse(result=[AIMessage(content=REFUSAL)])
        response = handler(request)
        # Validate the entire batch before ToolNode can execute any of its calls.
        registered = {tool.name: tool for tool in (request.tools or []) if isinstance(tool, BaseTool)}
        for message in response.result:
            if isinstance(message, AIMessage):
                if message.invalid_tool_calls:
                    run.record_security({"risk_score": 1.0, "intent": "invalid_tool_call",
                                         "matched_rules": ["invalid_tool_call"], "decision": "block"},
                                        "model_tool_arguments")
                    return ModelResponse(result=[AIMessage(content=REFUSAL)])
                for call in message.tool_calls:
                    risk = classify_risk(str(call["args"]))
                    if risk["decision"] == "allow":
                        tool = registered.get(call["name"])
                        try:
                            if tool is None:
                                raise ValueError("unknown tool")
                            tool.get_input_schema().model_validate(call["args"])
                        except ValueError:
                            risk = {"risk_score": 1.0, "intent": "invalid_tool_call",
                                    "matched_rules": ["invalid_tool_call"], "decision": "block"}
                    if risk["decision"] == "block":
                        run.record_security(risk, "model_tool_arguments")
                        return ModelResponse(result=[AIMessage(content=REFUSAL)])
        return response

    def wrap_tool_call(self, request: ToolCallRequest, handler: Callable):
        run = request.runtime.context
        call = request.tool_call
        risk = classify_risk(str(call["args"]))
        if request.tool is None:
            risk = {"risk_score": 1.0, "intent": "unknown_tool", "matched_rules": ["unknown_tool"], "decision": "block"}
        if risk["decision"] == "block":
            run.record_security(risk, "before_tool")
        if run.security_events:
            return ToolMessage(content=REFUSAL, tool_call_id=call["id"], name=call["name"], status="error")
        return handler(request)
