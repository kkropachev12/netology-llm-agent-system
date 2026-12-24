from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import dotenv_values
from langchain_openai import ChatOpenAI


@dataclass(frozen=True)
class GraphSettings:
    model: str = "gpt-6-luna"
    max_model_calls: int = 4
    max_tool_calls: int = 5
    max_improve_attempts: int = 2

    def __post_init__(self):
        if min(self.max_model_calls, self.max_tool_calls, self.max_improve_attempts) < 1:
            raise ValueError("Лимиты должны быть положительными")

    @classmethod
    def from_env(cls) -> "GraphSettings":
        return cls(model=_environment().get("OPENAI_MODEL") or "gpt-6-luna")


def _environment() -> dict[str, str]:
    # src/config.py -> practice -> repository -> Magistratura
    root = Path(__file__).resolve().parents[3]
    values = dict(os.environ)
    for path in (root / ".env", root / ".env.local"):
        values.update({
            key: value for key, value in dotenv_values(path).items()
            if value and (key != "OPENAI_BASE_URL" or value.strip())
        })
    return values


def build_chat_model(settings: GraphSettings | None = None) -> ChatOpenAI:
    values = _environment()
    settings = settings or GraphSettings(model=values.get("OPENAI_MODEL") or "gpt-6-luna")
    key = values.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Укажите OPENAI_API_KEY в окружении или .env.local")
    if not os.environ.get("OPENAI_BASE_URL", "").strip():
        os.environ.pop("OPENAI_BASE_URL", None)
    is_gpt6 = settings.model.startswith("gpt-6")
    return ChatOpenAI(
        model=settings.model,
        api_key=key,
        base_url="https://api.openai.com/v1" if is_gpt6 else (values.get("OPENAI_BASE_URL") or "").strip() or None,
        temperature=0,
        max_completion_tokens=350,
        timeout=30,
        max_retries=0,
        **({"reasoning_effort": "none", "use_responses_api": False} if is_gpt6 else {}),
    )
