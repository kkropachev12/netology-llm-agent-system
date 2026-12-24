from time import sleep
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langfuse import Langfuse
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.agent import CloudOpsAgent
from src.config import PRIMARY_MODEL
from src.observability import TraceRecorder, start_recorded_observation, timestamp_ns


class LifecycleAudit(SpanProcessor):
    def __init__(self):
        self.events = []

    def on_start(self, span, parent_context=None):
        self.events.append(("start", span.name))

    def on_end(self, span):
        self.events.append(("end", span.name))


def in_memory_client():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    lifecycle = LifecycleAudit()
    provider.add_span_processor(lifecycle)
    client = Langfuse(public_key=f"pk-lf-timing-{uuid4()}", secret_key="sk-lf-synthetic",
                      base_url="http://localhost:1", tracer_provider=provider, span_exporter=exporter)
    return client, exporter, lifecycle


def test_generation_observation_wraps_agent_invocation(settings):
    client, exporter, audit = in_memory_client()
    try:
        with patch("src.observability.live_client", return_value=client):
            tracer = TraceRecorder(settings.artifacts_dir)

        def invoke(messages):
            assert audit.events[-1] == ("start", "agent-reasoning")
            sleep(0.06)
            assert audit.events[-1] == ("start", "agent-reasoning")
            return AIMessage(content="answer", usage_metadata={
                "input_tokens": 10, "output_tokens": 5, "total_tokens": 15})

        agent = SimpleNamespace(settings=settings, tracer=tracer, bound=SimpleNamespace(invoke=invoke))
        tracer.start("timing-test", "question")
        result = CloudOpsAgent._reason(agent, {"messages": [HumanMessage(content="question")]})
        assert audit.events[-1] == ("end", "agent-reasoning")
        trace = tracer.finish(result["messages"][0].content)
        span = next(s for s in exporter.get_finished_spans() if s.name == "agent-reasoning")
        duration_ms = (span.end_time - span.start_time) / 1_000_000
        assert duration_ms >= 50
        assert abs(duration_ms - trace["spans"][0]["latency_ms"]) < 50
        assert trace["input_tokens"] == 10 and trace["output_tokens"] == 5
    finally:
        client.shutdown()


def test_replayed_observations_preserve_explicit_timestamps():
    client, exporter, _ = in_memory_client()
    try:
        root_start = "2026-01-01T00:00:00+00:00"
        start = "2026-01-01T00:00:01+00:00"
        end = "2026-01-01T00:00:03+00:00"
        root_end = "2026-01-01T00:00:04+00:00"
        trace_id = uuid4().hex
        root = start_recorded_observation(client, name="root", kind="agent",
                                           started_at=root_start, trace_id=trace_id)
        generation = start_recorded_observation(client, name="generation", kind="generation",
                                                 started_at=start, parent=root, model=PRIMARY_MODEL,
                                                 usage_details={"input": 10, "output": 5})
        generation.end(end_time=timestamp_ns(end))
        root.end(end_time=timestamp_ns(root_end))
        client.flush()
        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert spans["root"].start_time == timestamp_ns(root_start)
        assert spans["root"].end_time == timestamp_ns(root_end)
        assert spans["generation"].start_time == timestamp_ns(start)
        assert spans["generation"].end_time == timestamp_ns(end)
        assert spans["generation"].parent.span_id == spans["root"].context.span_id
        assert spans["generation"].context.trace_id == int(trace_id, 16)
    finally:
        client.shutdown()
