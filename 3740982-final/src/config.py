"""Runtime configuration. All mutable database files live in ignored storage."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_MODEL = "gpt-6-luna"
SECONDARY_MODEL = "deepseek/deepseek-v4.1-flash-1214"
OPENAI_URL = "https://api.openai.com/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1"


def load_environment():
    for path in (ROOT.parents[1] / ".env.local", ROOT / ".env", ROOT.parent / ".env", ROOT.parents[1] / ".env"):
        for key, value in dotenv_values(path).items():
            if value is not None and value.strip():
                os.environ.setdefault(key, value)
    langfuse_env = dotenv_values(ROOT.parents[1] / ".env.langfuse")
    for key in ("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        if langfuse_env.get(key):
            os.environ.setdefault(key, langfuse_env[key])
    if not os.environ.get("OPENAI_BASE_URL", "").strip():
        os.environ.pop("OPENAI_BASE_URL", None)


@dataclass
class Settings:
    model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", PRIMARY_MODEL))
    base_url: str | None = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL"))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small"))
    qdrant_path: Path = field(default_factory=lambda: Path(os.getenv("QDRANT_PATH", ROOT / "qdrant_storage" / "vectors")))
    sqlite_db_path: Path = field(default_factory=lambda: Path(os.getenv("SQLITE_DB_PATH", ROOT / "qdrant_storage" / "threads.db")))
    incidents_path: Path = field(default_factory=lambda: Path(os.getenv("INCIDENTS_DB_PATH", ROOT / "qdrant_storage" / "incidents.db")))
    artifacts_dir: Path = field(default_factory=lambda: Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts")))
    checkpointer_backend: str = field(default_factory=lambda: os.getenv("CHECKPOINTER_BACKEND", "sqlite"))
    postgres_dsn: str | None = field(default_factory=lambda: os.getenv("POSTGRES_DSN"), repr=False)
    budget_usd: float = 0.25

    def __post_init__(self):
        self.base_url = (self.base_url or "").strip() or None
        if not os.environ.get("OPENAI_BASE_URL", "").strip():
            os.environ.pop("OPENAI_BASE_URL", None)


def model_provider(model):
    if model == PRIMARY_MODEL or model.startswith(PRIMARY_MODEL + "-"):
        return "openai"
    if model == SECONDARY_MODEL or model.startswith(SECONDARY_MODEL + "-"):
        return "openrouter"
    raise ValueError(f"Unsupported model: {model}")


def build_chat_model(model=PRIMARY_MODEL, *, base_url=None, max_completion_tokens=1000, **kwargs):
    provider = model_provider(model)
    if provider == "openai":
        if base_url and base_url.rstrip("/") != OPENAI_URL:
            raise ValueError("gpt-6-luna requires the direct OpenAI Platform endpoint")
        route = dict(api_key=os.environ["OPENAI_API_KEY"], base_url=OPENAI_URL,
                     reasoning_effort="none")
    else:
        if base_url and base_url.rstrip("/") != OPENROUTER_URL:
            raise ValueError("DeepSeek requires the OpenRouter endpoint")
        route = dict(api_key=os.environ["OPENROUTER_API_KEY"], base_url=OPENROUTER_URL,
                     extra_body={"reasoning": {"enabled": False}})
    return ChatOpenAI(model=model, temperature=0, use_responses_api=False,
                      max_completion_tokens=max_completion_tokens, timeout=60, max_retries=1,
                      **route, **kwargs)


load_environment()
