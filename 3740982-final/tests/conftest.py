import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.knowledge_base import chunk_documents, load_documents
from src.vector_store import HybridVectorStore


@pytest.fixture(scope="session")
def vector_store(tmp_path_factory):
    settings = Settings()
    with HybridVectorStore(tmp_path_factory.mktemp("qdrant"), settings.embedding_model,
                           chunk_documents(load_documents())) as store:
        yield store


@pytest.fixture
def settings(tmp_path):
    return Settings(qdrant_path=tmp_path / "qdrant", sqlite_db_path=tmp_path / "threads.db",
                    incidents_path=tmp_path / "incidents.db", artifacts_dir=tmp_path / "artifacts",
                    checkpointer_backend="sqlite")


@pytest.fixture(autouse=True)
def isolate_unit_credentials(request, monkeypatch):
    if request.node.path.name != "test_agent_live.py":
        for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "LANGFUSE_PUBLIC_KEY",
                    "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL", "LANGFUSE_HOST", "OPENAI_MODEL",
                    "OPENAI_BASE_URL"):
            monkeypatch.delenv(key, raising=False)
