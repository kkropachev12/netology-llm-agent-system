"""Structured execution evidence and Langfuse 5 SDK export."""
import json
import os
import re
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from time import perf_counter
from pathlib import Path

import httpx
from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler
from langfuse._client.attributes import LangfuseOtelSpanAttributes
from opentelemetry.trace import use_span

from .config import PRIMARY_MODEL, SECONDARY_MODEL, model_provider


def now():
    return datetime.now(timezone.utc).isoformat()


SECRET_ENV_NAME = re.compile(
    r"(?i)(?:^|[ _-])(?:key|apikey|key_id|token|pat|secret|password|passwd|credentials?|dsn|authorization)$"
    r"|^(?:database_url|secret_.+)$"
)


def redact(value):
    if isinstance(value, dict):
        return {redact(key): "[SECRET]" if isinstance(key, str) and SECRET_ENV_NAME.search(key)
                and isinstance(item, str) and item else redact(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if not isinstance(value, str):
        return value
    secrets = {secret for key, secret in os.environ.items() if secret.strip() and SECRET_ENV_NAME.search(key)}
    for secret in sorted(secrets, key=len, reverse=True):
        value = value.replace(secret, "[SECRET]")
    value = re.sub(r"(?i)(?<![\w-])(?:ghp_[\w]+|github_pat_[\w]+|(?:pk-lf-|sk-lf-|sk-)[\w-]+"
                   r"|Bearer[ \t]+[A-Za-z0-9._~+/=-]+)", "[SECRET]", value)
    value = re.sub(r"(?i)(\b(?:apikey|(?:mistral[ _-]+)?api[ _-]?key|mistral[ _-]+key)\b"
                   r"[\"']?\s*[:=]\s*[\"']?)[^\s&\"'<>;,}\[\]]+", r"\1[SECRET]", value)
    value = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", value)
    value = re.sub(r"(?<!\w)(?:\+?\d[ -]?){12,19}(?!\w)", "[REDACTED_NUMBER]", value)
    return value


PRICES = {PRIMARY_MODEL: (0.10, 0.50), SECONDARY_MODEL: (0.019, 0.130)}


def model_cost(model, input_tokens, output_tokens):
    for name, (input_price, output_price) in PRICES.items():
        if model == name or model.startswith(name + "-"):
            return (input_tokens * input_price + output_tokens * output_price) / 1_000_000
    return None


class LangfuseV3HttpClient(httpx.Client):
    """Adapt SDK 5 score batches to the v3.227 single-score endpoint."""

    def request(self, method, url, **kwargs):
        payload = kwargs.get("json")
        if method.upper() == "POST" and str(url).endswith("/api/public/scores") and isinstance(payload, list) and payload:
            for score in payload:
                response = super().request(method, url, **{**kwargs, "json": score})
                if not response.is_success:
                    return response
            return httpx.Response(202, json={"message": "Accepted"}, request=response.request)
        return super().request(method, url, **kwargs)


def live_client():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    client = Langfuse(public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
                      secret_key=os.environ["LANGFUSE_SECRET_KEY"],
                      base_url=os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL"), timeout=60,
                      httpx_client=LangfuseV3HttpClient(timeout=60))
    if client.auth_check() is not True:
        raise RuntimeError("Langfuse authentication failed")
    return client


def timestamp_ns(value):
    delta = datetime.fromisoformat(value) - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return ((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1000


def start_recorded_observation(client, *, name, kind, started_at, trace_id=None, parent=None, **fields):
    """SDK 5.3 does not expose start_time; create the OTel span with its recorded timestamp."""
    parent_span = parent._otel_span if parent is not None else client._create_remote_parent_span(
        trace_id=trace_id, parent_span_id=None)
    with use_span(parent_span):
        otel_span = client._otel_tracer.start_span(name=name, start_time=timestamp_ns(started_at))
        if parent is None:
            otel_span.set_attribute(LangfuseOtelSpanAttributes.AS_ROOT, True)
        return client._create_observation_from_otel_span(otel_span=otel_span, as_type=kind, **fields)


@dataclass
class ExecutionTrace:
    trace_id: str
    thread_id: str
    user_query: str
    model: str = PRIMARY_MODEL
    provider: str = "openai"
    session_id: str = ""
    live_export: str = "local"
    started_at: str = field(default_factory=now)
    ended_at: str = ""
    selected_tools: list = field(default_factory=list)
    retrieved_chunks: list = field(default_factory=list)
    spans: list = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.
    raw_answer: str = ""
    final_answer: str = ""
    latency_ms: float = 0.
    safety_blocked: bool = False
    error: str | None = None


class TraceRecorder:
    def __init__(self, artifacts_dir, budget_usd=0.25, *, model=PRIMARY_MODEL):
        self.path = Path(artifacts_dir)
        (self.path / "traces").mkdir(parents=True, exist_ok=True)
        self.budget_usd = budget_usd
        self.model = model
        self.active = None
        self.started = 0.
        self.client = None
        self.root = None
        self.live_status = "local"
        self.cost_total = 0.
        log = self.path / "execution_logs.jsonl"
        if log.exists():
            self.cost_total = sum(json.loads(line)["estimated_cost_usd"] for line in log.read_text().splitlines() if line)
        self.client = live_client()

    def attributes(self):
        trace = self.active
        return propagate_attributes(session_id=trace.session_id, trace_name="cloudops-turn",
                                    tags=self.tags(trace))

    @staticmethod
    def tags(trace):
        return ["final-3740982", "agent-system", f"model:{trace.model}", f"provider:{trace.provider}"]

    def log_score(self, trace_id, name, value, comment=None, *, flush=True):
        if self.client:
            self.client.create_score(trace_id=trace_id, name=name, value=float(value),
                                     comment=redact(comment), data_type="NUMERIC",
                                     score_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{trace_id}/{name}")))
            if flush:
                self.client.flush()

    def callback_handler(self):
        """Optional LangChain callback integration for external callers."""
        return CallbackHandler(public_key=os.getenv("LANGFUSE_PUBLIC_KEY")) if self.client else None

    def start(self, thread_id, query, *, model=None):
        if self.active is not None:
            raise RuntimeError("Finish current trace before starting a new turn")
        model = model or self.model
        thread_id = redact(thread_id)
        session_id = thread_id if thread_id.startswith("final-3740982-") else f"final-3740982-{thread_id}"
        self.active = ExecutionTrace(uuid.uuid4().hex, thread_id, redact(query), model=model,
                                     provider=model_provider(model), session_id=session_id)
        self.started = perf_counter()
        self.live_status = "local"
        if self.client:
            with self.attributes():
                self.root = self.client.start_observation(name="cloudops-turn", as_type="agent",
                    trace_context={"trace_id": self.active.trace_id}, input=redact(query),
                    metadata={"thread_id": thread_id})
        return self.active

    def check_budget(self, model, messages, max_output_tokens):
        # Byte count conservatively bounds ordinary BPE input tokens; allow tool schema overhead.
        estimated_input = len(str(messages).encode("utf-8")) + 3000
        cost = model_cost(model, estimated_input, max_output_tokens)
        if cost is not None and self.cost_total + cost > self.budget_usd:
            raise RuntimeError("Configured evaluation budget exhausted")

    def _save_span(self, row):
        saved = redact(row)
        saved["id"] = row["id"]
        if self.active:
            self.active.spans.append(saved)
        return saved

    @staticmethod
    def _observation_fields(row):
        fields = {"output": row["output"],
                  "metadata": {"latency_ms": row["latency_ms"], **row.get("metadata", {})}}
        if row["type"] == "generation":
            fields.update(model=row["model"], usage_details=row.get("usageDetails"),
                          cost_details=row.get("costDetails"))
        return fields

    @contextmanager
    def observe(self, name, kind, input_data, **extra):
        """Keep the live observation open for the actual operation, even on exceptions."""
        row = {"id": uuid.uuid4().hex[:16], "name": name, "type": kind,
               "startTime": now(), "input": input_data, "output": None, **extra}
        clock = perf_counter()
        obs = None
        if self.root:
            try:
                with self.attributes():
                    obs = self.root.start_observation(name=name, as_type=kind, input=redact(input_data),
                        **({"model": extra["model"]} if kind == "generation" else {}))
            except Exception:
                self.live_status = "export_error"
        try:
            yield row
        except BaseException as exc:
            row["metadata"] = {**row.get("metadata", {}), "error": type(exc).__name__}
            raise
        finally:
            row.update(endTime=now(), latency_ms=(perf_counter() - clock) * 1000)
            saved = self._save_span(row)
            if obs is not None:
                try:
                    try:
                        obs.update(**self._observation_fields(saved))
                    finally:
                        obs.end()
                except Exception:
                    self.live_status = "export_error"

    def span(self, name, kind, started_at, elapsed_ms, input_data, output, **extra):
        """Compatibility for callers supplying recorded operation timings."""
        if self.active is None:
            return
        row = self._save_span({"id": uuid.uuid4().hex[:16], "name": name, "type": kind,
                              "startTime": started_at, "endTime": now(), "latency_ms": elapsed_ms,
                              "input": input_data, "output": output, **extra})
        if self.root:
            try:
                with self.attributes():
                    obs = start_recorded_observation(self.client, parent=self.root,
                        name=name, kind=kind, started_at=started_at, input=row["input"],
                        **self._observation_fields(row))
                    obs.end(end_time=timestamp_ns(row["endTime"]))
            except Exception:
                self.live_status = "export_error"

    def record_generation(self, row, response):
        usage = response.usage_metadata or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        cost = model_cost(row["model"], input_tokens, output_tokens)
        self.cost_total += cost or 0.
        self.active.input_tokens += input_tokens
        self.active.output_tokens += output_tokens
        self.active.estimated_cost_usd += cost or 0.
        row.update(output={"content": response.content, "tool_calls": response.tool_calls},
                   usageDetails={"input": input_tokens, "output": output_tokens, "total": input_tokens + output_tokens},
                   costDetails={"total": cost} if cost is not None else {})

    def generation(self, name, model, messages, response, start, elapsed_ms):
        row = {"model": model}
        self.record_generation(row, response)
        self.span(name, "generation", start, elapsed_ms, messages, **row)

    def record_chunks(self, chunks):
        records = [{**asdict(chunk), "text_preview": chunk.text[:220]} for chunk in chunks]
        if self.active:
            self.active.retrieved_chunks.extend(records)
        return records

    def finish(self, answer, safety_blocked=False, error=None, *, raw_answer=None):
        trace = self.active
        trace.raw_answer = redact(answer if raw_answer is None else raw_answer)
        trace.final_answer = redact(answer)
        trace.safety_blocked = safety_blocked
        trace.error = error
        trace.ended_at = now()
        trace.latency_ms = (perf_counter() - self.started) * 1000
        if self.root:
            try:
                self.root.update(output=trace.final_answer, metadata={
                    "selected_tools": trace.selected_tools, "safety_blocked": safety_blocked,
                    "estimated_cost_usd": trace.estimated_cost_usd, "raw_answer": trace.raw_answer})
                self.root.end()
                self.client.flush()
                if self.live_status != "export_error":
                    self.live_status = "langfuse_live"
            except Exception:
                self.live_status = "export_error"
        trace.live_export = self.live_status
        row = redact(asdict(trace))
        row["trace_id"] = trace.trace_id
        with (self.path / "execution_logs.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        root_id = trace.trace_id[:16]
        observations = [{"id": root_id, "traceId": trace.trace_id, "name": "cloudops-turn",
                         "type": "SPAN", "startTime": trace.started_at, "endTime": trace.ended_at,
                         "projectId": "local-cloudops", "sessionId": trace.session_id,
                         "environment": "local", "isRootObservation": True,
                         "latency": trace.latency_ms / 1000,
                         "input": row["user_query"], "output": row["final_answer"]}]
        for span in row["spans"]:
            item = {key: value for key, value in span.items() if key != "latency_ms"}
            item.update(traceId=trace.trace_id, parentObservationId=root_id,
                        projectId="local-cloudops", sessionId=trace.session_id, environment="local",
                        isRootObservation=False, latency=span["latency_ms"] / 1000,
                        type="GENERATION" if span["type"] == "generation" else "SPAN")
            item["metadata"] = {**item.get("metadata", {}), "observation_type": span["type"],
                                "latency_ms": span["latency_ms"]}
            observations.append(item)
        export = {"id": trace.trace_id, "name": "cloudops-turn", "timestamp": trace.started_at,
                  "sessionId": trace.session_id, "tags": self.tags(trace), "input": row["user_query"], "output": row["final_answer"],
                  "metadata": {"selected_tools": trace.selected_tools, "safety_blocked": safety_blocked,
                               "estimated_cost_usd": trace.estimated_cost_usd, "live_export": self.live_status,
                               "raw_answer": row["raw_answer"]},
                  "observations": observations}
        (self.path / "traces" / f"trace_{trace.trace_id}.json").write_text(json.dumps(export, ensure_ascii=False, indent=2))
        all_traces = [json.loads(p.read_text()) for p in sorted((self.path / "traces").glob("trace_*.json"))]
        (self.path / "langfuse_traces_export.json").write_text(json.dumps({"data": all_traces}, ensure_ascii=False, indent=2))
        self.root = None
        self.active = None
        return row


# Compatibility for callers of the original collector.
TraceCollector = TraceRecorder
