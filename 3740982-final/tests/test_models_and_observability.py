import json
from unittest.mock import create_autospec, patch

import pytest
from langfuse import Langfuse

from src import config
from src.config import PRIMARY_MODEL, SECONDARY_MODEL, Settings, build_chat_model
from src.observability import TraceRecorder, model_cost


@pytest.mark.parametrize("model,url,key,reasoning", [
    (PRIMARY_MODEL, config.OPENAI_URL, "OPENAI_API_KEY", {"reasoning_effort": "none"}),
    (SECONDARY_MODEL, config.OPENROUTER_URL, "OPENROUTER_API_KEY", {"extra_body": {"reasoning": {"enabled": False}}}),
])
def test_provider_routing(monkeypatch, model, url, key, reasoning):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-openrouter")
    with patch("src.config.ChatOpenAI") as chat:
        build_chat_model(model)
    params = chat.call_args.kwargs
    assert params["model"] == model
    assert params["base_url"] == url and params["api_key"] == config.os.environ[key]
    assert params["use_responses_api"] is False and params["temperature"] == 0
    assert params["max_completion_tokens"] == 1000 and "max_tokens" not in params
    assert all(params[k] == v for k, v in reasoning.items())


def test_primary_route_guard(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-openai")
    with pytest.raises(ValueError, match="direct OpenAI"):
        build_chat_model(PRIMARY_MODEL, base_url=config.OPENROUTER_URL)


def test_model_prices_and_defaults():
    assert Settings().model == PRIMARY_MODEL
    assert Settings().budget_usd == 0.25
    assert model_cost(PRIMARY_MODEL, 1_000_000, 1_000_000) == pytest.approx(.60)
    assert model_cost(SECONDARY_MODEL + "-2026", 1_000_000, 1_000_000) == pytest.approx(.149)
    assert model_cost(PRIMARY_MODEL + "-2026", 1_000_000, 0) == pytest.approx(.10)
    assert model_cost("unknown", 1, 1) is None


def test_environment_precedence(tmp_path, monkeypatch):
    root = tmp_path / "repo" / "final"
    root.mkdir(parents=True)
    monkeypatch.setattr(config, "ROOT", root)
    (tmp_path / ".env.local").write_text("OPENAI_API_KEY=file-value\n")
    (tmp_path / ".env.langfuse").write_text("LANGFUSE_HOST=http://localhost:3005\nLANGFUSE_PUBLIC_KEY=file-value\nLANGFUSE_UI_PASSWORD=ignored\n")
    monkeypatch.setenv("OPENAI_API_KEY", "process-value")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "process-value")
    monkeypatch.delenv("LANGFUSE_UI_PASSWORD", raising=False)
    # Track the variable that load_environment sets so monkeypatch restores the process state.
    monkeypatch.setenv("LANGFUSE_HOST", "")
    monkeypatch.delenv("LANGFUSE_HOST")
    config.load_environment()
    assert config.os.environ["OPENAI_API_KEY"] == "process-value"
    assert config.os.environ["LANGFUSE_PUBLIC_KEY"] == "process-value"
    assert config.os.environ["LANGFUSE_HOST"] == "http://localhost:3005"
    assert "LANGFUSE_UI_PASSWORD" not in config.os.environ


@pytest.mark.parametrize("auth_ok", [True, False])
def test_langfuse_auth_and_failed_flush(monkeypatch, settings, auth_ok):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "synthetic-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "synthetic-secret")
    client = create_autospec(Langfuse, instance=True)
    client.auth_check.return_value = auth_ok
    client.flush.side_effect = RuntimeError("flush failed")
    with patch("src.observability.Langfuse", return_value=client):
        if not auth_ok:
            with pytest.raises(RuntimeError, match="authentication"):
                TraceRecorder(settings.artifacts_dir)
            return
        tracer = TraceRecorder(settings.artifacts_dir)
        trace = tracer.start("unit", "question")
        result = tracer.finish("answer")
    saved = json.loads((settings.artifacts_dir / "traces" / f"trace_{trace.trace_id}.json").read_text())
    assert result["live_export"] == saved["metadata"]["live_export"] == "export_error"
    assert saved["tags"] == ["final-3740982", "agent-system", "model:gpt-6-luna", "provider:openai"]
