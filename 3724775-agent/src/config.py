"""Настройки OpenAI-совместимого API."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values
from langchain_openai import ChatOpenAI


@dataclass(frozen=True)
class AgentSettings:
    api_key: str = field(repr=False)
    model: str = "gpt-6-luna"
    base_url: str | None = None

    @classmethod
    def from_env(cls) -> "AgentSettings":
        practice_dir = Path(__file__).resolve().parents[1]
        magistratura_dir = practice_dir.parent.parent
        values = dict(os.environ)
        for path in (
            practice_dir / ".env",
            magistratura_dir / ".env",
            magistratura_dir / ".env.local",
        ):
            values.update({
                key: value for key, value in dotenv_values(path).items()
                if value and (key != "OPENAI_BASE_URL" or value.strip())
            })
        api_key = values.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Укажите OPENAI_API_KEY в окружении или .env.local.")
        return cls(
            api_key=api_key,
            model=values.get("OPENAI_MODEL") or "gpt-6-luna",
            base_url=(values.get("OPENAI_BASE_URL") or "").strip() or None,
        )


def build_chat_model(settings: AgentSettings | None = None) -> ChatOpenAI:
    settings = settings or AgentSettings.from_env()
    if not os.environ.get("OPENAI_BASE_URL", "").strip():
        os.environ.pop("OPENAI_BASE_URL", None)
    is_gpt6 = settings.model.startswith("gpt-6")
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.api_key,
        base_url="https://api.openai.com/v1" if is_gpt6 else settings.base_url,
        temperature=0,
        max_completion_tokens=650,
        timeout=45,
        max_retries=1,
        use_responses_api=False,
        **({"reasoning_effort": "none"} if is_gpt6 else {}),
    )
