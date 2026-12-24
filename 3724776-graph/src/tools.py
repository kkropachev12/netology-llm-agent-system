import ast
import math
import operator
from typing import Any

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolNode

# Учебные снимки данных, не текущие показания внешних сервисов.
WEATHER = {
    "екатеринбург": (-8, 13, "небольшой снег", "Тёплая одежда и нескользящая обувь"),
    "москва": (-3, 9, "облачно", "Подойдёт короткая прогулка в тёплой одежде"),
    "санкт-петербург": (1, 19, "мокрый снег", "Зонт и непромокаемая обувь"),
    "лондон": (8, 16, "дождь", "Возьмите зонт"),
    "токио": (12, 7, "без осадков", "Хорошие условия для прогулки"),
}
CITY_ALIASES = {
    "yekaterinburg": "екатеринбург", "екатеринбурге": "екатеринбург",
    "moscow": "москва", "москве": "москва", "london": "лондон", "tokyo": "токио",
}

NEWS = (
    ("LLM", "Структурированные ответы: JSON Schema упрощает валидацию результатов LLM."),
    ("agents", "Агенты: LangGraph позволяет сохранять состояние и возобновлять выполнение после подтверждения."),
    ("RAG", "RAG: гибридный поиск и reranking повышают релевантность найденного контекста."),
    ("security", "Безопасность: проверка входных данных и аргументов инструментов уменьшает риск prompt injection."),
)
SERVICES = {
    "openai": "operational — запросы обрабатываются штатно",
    "postgresql": "operational — соединения доступны",
    "qdrant": "degraded — увеличена задержка поиска",
    "redis": "maintenance — плановое обслуживание",
}


@tool
def get_weather(city: str) -> str:
    """Получает учебный прогноз погоды для города: температура, ветер, осадки и рекомендация для прогулки. city — название города на русском или английском."""
    key = city.strip().casefold()
    key = CITY_ALIASES.get(key, key)
    if key not in WEATHER:
        return "Город не найден в учебном наборе погоды."
    temp, wind, rain, advice = WEATHER[key]
    return f"Учебный прогноз ({key.title()}): {temp} °C, ветер {wind} км/ч, {rain}. {advice}."


@tool
def search_ai_news(topic: str, limit: int = 3) -> str:
    """Ищет материалы в учебном дайджесте по ИИ и LLM-инженерии. topic — тема (ИИ, LLM, agents, RAG, security), limit — число заметок от 1 до 4."""
    if not 1 <= limit <= len(NEWS):
        return "Допустимый limit: от 1 до 4."
    key = topic.strip().casefold()
    if key in {"ai", "ии", "искусственный интеллект", "artificial intelligence", "новости ии"}:
        matches = [item for _, item in NEWS]
    else:
        matches = [item for category, item in NEWS if key and (key in category.casefold() or key in item.casefold())]
    return "Учебный дайджест:\n" + "\n".join(matches[:limit]) if matches else "Материалы по теме не найдены."


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
          ast.Pow: operator.pow}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _arithmetic(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        result = node.value
    elif isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        result = UNARY[type(node.op)](_arithmetic(node.operand))
    elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = _arithmetic(node.left), _arithmetic(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 20:
            raise ValueError("слишком большая степень")
        result = BINARY[type(node.op)](left, right)
    else:
        raise ValueError("разрешены только числа и арифметические операции")
    if type(result) not in (int, float) or not math.isfinite(result) or abs(result) > 1e100:
        raise ValueError("результат вне допустимого диапазона")
    return result


@tool
def calculate_expression(expression: str) -> str:
    """Вычисляет арифметическое выражение с числами, скобками, +, -, *, /, //, %, **. Не выполняет произвольный Python-код."""
    try:
        if len(expression) > 200:
            raise ValueError("слишком длинное выражение")
        tree = ast.parse(expression.strip(), mode="eval")
        return f"Результат: {_arithmetic(tree.body)}"
    except (SyntaxError, ValueError, ArithmeticError, RecursionError) as exc:
        return f"Ошибка вычисления ({type(exc).__name__})."


@tool
def check_service_status(service_name: str) -> str:
    """Проверяет учебный снимок статусов инфраструктуры: OpenAI, PostgreSQL, Qdrant, Redis. service_name — название сервиса."""
    status = SERVICES.get(service_name.strip().casefold())
    return f"Учебный статус {service_name.strip()}: {status}." if status else "Сервис не найден в учебном реестре."


TOOLS = [get_weather, search_ai_news, calculate_expression, check_service_status]


def inspect_agent_tools(agent: Any, tools: list[BaseTool]) -> list[dict[str, Any]]:
    """Сопоставляет объекты инструментов с фактической регистрацией в ToolNode."""
    supplied = {item.name: item for item in tools}
    result = []
    for node_name, node in agent.nodes.items():
        if isinstance(node.bound, ToolNode):
            for name, bound in node.bound.tools_by_name.items():
                result.append({
                    "name": name, "description": bound.description,
                    "arguments": bound.get_input_schema().model_json_schema(),
                    "graph_node": node_name, "same_object": bound is supplied.get(name),
                    "object_arguments": supplied[name].get_input_schema().model_json_schema() if name in supplied else None,
                })
    return result
