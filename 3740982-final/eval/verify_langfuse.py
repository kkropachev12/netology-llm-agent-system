"""Read back the dedicated Langfuse project traces and evaluation scores."""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from time import monotonic, sleep

import requests
from langfuse import propagate_attributes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.observability import TraceRecorder, live_client, now, start_recorded_observation, timestamp_ns
from eval.upload_dataset import DATASET_NAME

TAG = "final-3740982"
QUALITY_KEYS = ("faithfulness", "correctness", "citation_grounding", "citation_precision")


class PublicAPI:
    def __init__(self):
        self.url = (os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL")).rstrip("/") + "/api/public"
        self.session = requests.Session()
        self.session.auth = (os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"])

    def get(self, endpoint, **params):
        response = self.session.get(self.url + "/" + endpoint, params=params, timeout=60)
        response.raise_for_status()
        return response.json()

    def pages(self, endpoint, **params):
        page = 1
        while True:
            result = self.get(endpoint, page=page, limit=100, **params)
            yield from result["data"]
            if page >= result["meta"]["totalPages"]:
                break
            page += 1


def expected_scores(path):
    summary = json.loads((path / "eval_summary.json").read_text())
    result = {}
    for model in summary["models"].values():
        for row in model["rag_quality"]["queries"]:
            for name in QUALITY_KEYS:
                result[(row["trace_id"], name)] = (float(row["scores"][name]), row["scores"].get("rationale"))
        for row in model["routing"]["queries"]:
            result[(row["trace_id"], "tool_routing_accuracy")] = (row["metrics"]["exact_match"], None)
    return result


def retry_missing_traces(path):
    """Resend recorded execution data if a transport outage lost an entire trace."""
    api = PublicAPI()
    client = live_client()
    tagged_ids = {row["id"] for row in api.pages("traces", tags=TAG)}
    for line in (path / "execution_logs.jsonl").read_text().splitlines():
        row = json.loads(line)
        tid = row["trace_id"]
        if tid in tagged_ids:
            continue
        try:
            api.get("traces/" + tid)
        except requests.HTTPError as exc:
            if exc.response.status_code != 404:
                raise
        else:
            continue
        tags = [TAG, "agent-system", f"model:{row['model']}", f"provider:{row['provider']}"]
        with propagate_attributes(session_id=row["session_id"], trace_name="cloudops-turn", tags=tags):
            root = start_recorded_observation(client, name="cloudops-turn", kind="agent",
                trace_id=tid, started_at=row["started_at"], input=row["user_query"], output=row["final_answer"],
                metadata={"export_retried": True, "started_at": row["started_at"], "ended_at": row["ended_at"],
                          "selected_tools": row["selected_tools"], "estimated_cost_usd": row["estimated_cost_usd"]})
            for span in row["spans"]:
                params = {}
                if span["type"] == "generation":
                    params = {"model": span["model"], "usage_details": span["usageDetails"],
                              "cost_details": span["costDetails"]}
                start_recorded_observation(client, parent=root, name=span["name"], kind=span["type"],
                    started_at=span["startTime"], input=span["input"],
                    output=span["output"], metadata={**span.get("metadata", {}),
                    "startTime": span["startTime"], "endTime": span["endTime"],
                    "latency_ms": span["latency_ms"]}, **params).end(end_time=timestamp_ns(span["endTime"]))
            root.end(end_time=timestamp_ns(row["ended_at"]))
        client.flush()
        print(f"Retried transport for recorded trace {tid}", flush=True)



def sync_scores(path):
    """Retry missing scores from completed evaluations using deterministic IDs."""
    api = PublicAPI()
    expected = expected_scores(path)
    actual = {(score["traceId"], score["name"]): score["value"] for score in api.pages("scores") if score.get("traceId")}
    recorder = TraceRecorder(path)
    missing = {key: data for key, data in expected.items() if actual.get(key) != data[0]}
    for (trace_id, name), (value, comment) in missing.items():
        recorder.log_score(trace_id, name, value, comment, flush=False)
    recorder.client.flush()
    print(f"Submitted {len(missing)} missing scores", flush=True)


def summarize_trace(trace):
    observations = trace["observations"]
    return {
        "id": trace["id"], "session_id": trace["sessionId"], "tags": trace["tags"],
        "observation_count": len(observations),
        "observation_types": dict(Counter(obs["type"] for obs in observations)),
        "models": sorted({obs["model"] for obs in observations if obs.get("model")}),
        "observations": [{"id": obs["id"], "parent_id": obs.get("parentObservationId"),
                          "type": obs["type"], "name": obs["name"], "model": obs.get("model"),
                          "usage_details": obs.get("usageDetails"),
                          "start_time": obs.get("startTime"), "end_time": obs.get("endTime"),
                          "latency_ms": (obs["latency"] * 1000 if obs.get("latency") is not None else None),
                          "measured_latency_ms": (obs.get("metadata") or {}).get("latency_ms")} for obs in observations],
    }


def verify(path, timeout=180):
    api = PublicAPI()
    health = api.get("health")
    assert health["status"] == "OK"
    recorder = TraceRecorder(path)
    assert recorder.client is not None and recorder.client.auth_check() is True
    logs = [json.loads(line) for line in (path / "execution_logs.jsonl").read_text().splitlines()]
    local = {row["trace_id"]: row for row in logs}
    assert len(local) == len(logs) and all(row["live_export"] == "langfuse_live" and not row["error"] for row in logs)
    expected = expected_scores(path)
    deadline = monotonic() + timeout
    while True:
        tagged = list(api.pages("traces", tags=TAG))
        live = {row["id"]: row for row in tagged if row["id"] in local}
        scores = [{"id": score["id"], "trace_id": score["traceId"], "name": score["name"],
                   "value": score["value"], "data_type": score["dataType"]}
                  for score in api.pages("scores") if score.get("traceId") in local]
        read_scores = {(score["trace_id"], score["name"]): score["value"] for score in scores}
        missing = set(local) - set(live)
        mismatched = [tid for tid, row in live.items()
                      if len(row["observations"]) != 1 + len(local[tid]["spans"])
                      or row["sessionId"] != local[tid]["session_id"]
                      or not {TAG, "agent-system", f"model:{local[tid]['model']}",
                              f"provider:{local[tid]['provider']}"}.issubset(row["tags"])]
        missing_scores = [key for key, value in expected.items() if read_scores.get(key) != value[0]]
        if not missing and not mismatched and not missing_scores:
            break
        if monotonic() >= deadline:
            raise RuntimeError(f"Langfuse read-back incomplete: {len(missing)} missing traces, "
                               f"{len(mismatched)} mismatched traces, {len(missing_scores)} missing scores")
        sleep(5)
    sample_ids = {}
    for row in logs:
        if row["retrieved_chunks"]:
            group = "showcase" if "showcase-" in row["session_id"] else "eval"
            sample_ids.setdefault(f"{group}:{row['provider']}", row["trace_id"])
        elif any(span["name"] == "rag-judge" for span in row["spans"]):
            sample_ids.setdefault("eval:judge", row["trace_id"])
    samples = {name: summarize_trace(api.get("traces/" + tid)) for name, tid in sample_ids.items()}
    for name, sample in samples.items():
        expected_types = {"AGENT", "GENERATION"}
        if name != "eval:judge":
            expected_types.update({"RETRIEVER", "TOOL"})
        assert expected_types.issubset(sample["observation_types"])
        root = next(obs for obs in sample["observations"] if obs["type"] == "AGENT")
        assert all(obs["parent_id"] == root["id"] for obs in sample["observations"] if obs is not root)
        for obs in sample["observations"]:
            start = timestamp_ns(obs["start_time"])
            end = timestamp_ns(obs["end_time"])
            assert timestamp_ns(root["start_time"]) <= start <= end <= timestamp_ns(root["end_time"])
            if obs["measured_latency_ms"] is not None:
                measured = float(obs["measured_latency_ms"])
                assert abs(obs["latency_ms"] - measured) <= max(50, measured * 0.05), (
                    f"Observation latency mismatch: {obs['id']}")
            if obs["type"] == "GENERATION":
                assert obs["model"] and obs["usage_details"]["input"] > 0
                assert obs["latency_ms"] > 50 and end > start, f"Generation latency collapsed: {obs['id']}"
    dataset_items = list(api.pages("dataset-items", datasetName=DATASET_NAME))
    assert len(dataset_items) == 36
    proof = {"verified_at": now(), "health_http_status": 200, "health": health, "auth_check": True, "tag": TAG,
             "server_tagged_trace_count": len(tagged), "verified_trace_count": len(live),
             "observation_count": sum(len(row["observations"]) for row in live.values()),
             "score_count": len(scores), "expected_score_count": len(expected), "score_names": dict(Counter(s["name"] for s in scores)),
             "dataset": {"name": DATASET_NAME, "item_count": len(dataset_items)},
             "sample_trace_ids": sample_ids, "sample_traces": samples, "scores": scores,
             "verified_trace_ids": sorted(live), "models": sorted({row["model"] for row in logs}),
             "cost_usd": sum(row["estimated_cost_usd"] for row in logs)}
    (path / "langfuse_live_api_proof.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2) + "\n")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-missing-traces", action="store_true", help="Resend missing traces after an export outage")
    parser.add_argument("--sync-scores", action="store_true", help="Retry missing evaluation scores first")
    args = parser.parse_args()
    path = Settings().artifacts_dir
    if args.retry_missing_traces:
        retry_missing_traces(path)
    if args.sync_scores:
        sync_scores(path)
    proof = verify(path)
    print({key: proof[key] for key in ("health", "auth_check", "server_tagged_trace_count",
                                      "verified_trace_count", "observation_count", "score_count",
                                      "dataset", "sample_trace_ids", "cost_usd")})
