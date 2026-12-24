"""Run deterministic retrieval benchmark followed by live agent and judge evaluation."""
import json
import re
import sys
import uuid
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from eval.metrics import aggregate, retrieval_metrics
from src.agent import CloudOpsAgent
from src.config import ROOT, Settings, PRIMARY_MODEL, SECONDARY_MODEL, build_chat_model, model_provider
from src.knowledge_base import chunk_documents, load_documents
from eval.upload_dataset import export_dataset
from eval.verify_langfuse import sync_scores, verify
from src.vector_store import HybridVectorStore


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def benchmark(store, dataset):
    results = {}
    for mode in ("bm25", "dense", "hybrid"):
        rows = []
        for item in dataset:
            clock = perf_counter()
            chunks = store.search(item["query"], mode=mode, top_k=5)
            latency = (perf_counter() - clock) * 1000
            ranking = [chunk.doc_id for chunk in chunks]
            rows.append({"query_id": item["query_id"], "ranking": ranking,
                         "chunks": [asdict(c) for c in chunks],
                         "metrics": {**retrieval_metrics(ranking, item["relevant_doc_ids"]), "latency_ms": latency}})
        results[mode] = {"metrics": aggregate([r["metrics"] for r in rows]), "queries": rows}
        print(mode, results[mode]["metrics"], flush=True)
    return results


def stratified(dataset):
    groups = defaultdict(list)
    for item in dataset:
        groups[item["category"]].append(item)
    return [group_item for group in groups.values() for difficulty in ("easy", "medium", "hard")
            for group_item in [next(item for item in group if item["difficulty"] == difficulty)]]


def judge_answer(agent, judge, item, trace):
    context = "\n".join(f'[{c["doc_id"]}] {c["text"]}' for c in trace["retrieved_chunks"])
    raw_answer = trace["raw_answer"]
    citations = set(re.findall(r"\[([A-Z][A-Z0-9-]+)\]", raw_answer))
    source_ids = {c["doc_id"] for c in trace["retrieved_chunks"]}
    payload = {"question": item["query"], "expected_facts": item["expected_facts"],
               "answer": raw_answer, "retrieved_context": context}
    messages = [SystemMessage(content="""Ты строгий независимый оценщик RAG. Возвращай только JSON
с числовыми faithfulness, correctness, citation_grounding в диапазоне 0..1.
Faithfulness: доля фактических утверждений ответа, подтверждённых retrieved_context.
Correctness: доля ожидаемых фактов, верно отражённых в ответе, с поправкой на противоречия.
Точные дополнительные факты, явно подтверждённые retrieved_context, не должны снижать
ни faithfulness, ни correctness, даже если они отсутствуют в expected_facts.
Citation grounding: доля ссылок, указывающих на документ контекста, действительно подтверждающий
связанные утверждения; если ссылок нет, 0. Не оценивай стиль. Добавь краткое rationale."""),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
    serialized = [m.model_dump(mode="json") for m in messages]
    agent.tracer.start(trace["thread_id"], f"Judge {item['query_id']}", model=PRIMARY_MODEL)
    try:
        agent.tracer.check_budget(PRIMARY_MODEL, serialized, 500)
        with agent.tracer.observe("rag-judge", "generation", serialized, model=PRIMARY_MODEL) as span:
            response = judge.invoke(messages)
            agent.tracer.record_generation(span, response)
        score = json.loads(response.content)
        for key in ("faithfulness", "correctness", "citation_grounding"):
            if not 0 <= float(score[key]) <= 1:
                raise ValueError("Judge score outside range")
        judge_trace = agent.tracer.finish(response.content)
    except Exception as exc:
        agent.tracer.finish("", error=type(exc).__name__)
        raise
    if agent.tracer.client and judge_trace["live_export"] != "langfuse_live":
        raise RuntimeError("Judge trace export failed")
    if not citations:
        score["citation_grounding"] = 0.0
    precision = len(citations & source_ids) / len(citations) if citations else 0.0
    score = {**score, "citation_precision": precision, "citation_id_precision": precision,
             "citations": sorted(citations), "judge_trace_id": judge_trace["trace_id"]}
    for name in ("faithfulness", "correctness", "citation_grounding", "citation_precision"):
        agent.tracer.log_score(trace["trace_id"], name, score[name], score.get("rationale"))
    return score


def report(summary, path):
    retrieval = pd.DataFrame({mode: result["metrics"] for mode, result in summary["retrieval"].items()}).T
    comparison = pd.DataFrame(summary["comparison"])
    lines = ["# Результаты выполненной оценки CloudOps", "",
             f'Корпус — {summary["documents"]} документов, {summary["chunks"]} чанков. '
             "Поиск по всему корпусу без фильтра категории. Метрики считаются по doc_id в top-k чанках; повтор документа не даёт дополнительной релевантности.",
             "", "## Retrieval (36 вопросов)", "", retrieval.round(4).to_markdown(), "",
             "## Сравнение провайдеров (18 RAG + 12 routing на модель)", "",
             comparison.round(6).to_markdown(index=False),
             "", f'Общие затраты на eval, включая judge gpt-6-luna для обеих моделей — ${summary["cost_usd"]:.6f}.',
             "", "Детальные ответы, идентификаторы трасс, ранги и оценки сохранены в eval_summary.json."]
    (path / "eval_report.md").write_text("\n".join(lines) + "\n")
    ax = retrieval.drop(columns=["latency_ms"]).T.plot(kind="bar", figsize=(11, 5.5),
                color=["#64748b", "#2374ab", "#127c72"], width=.78)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("CloudOps retrieval quality — 36 labeled queries")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=.25)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(path / "retrieval_metrics_comparison.png", dpi=200)
    plt.close()


QUALITY_KEYS = ("faithfulness", "correctness", "citation_grounding", "citation_precision")


def usage(trace):
    return {key: trace[key] for key in ("input_tokens", "output_tokens", "estimated_cost_usd", "latency_ms")}


def evaluate_model(settings, store, data, routes, run_id, progress):
    with CloudOpsAgent(settings, vector_store=store) as agent:
        if agent.tracer.client is None:
            raise RuntimeError("Live Langfuse credentials required for evaluation")
        initial_cost = agent.tracer.cost_total
        judge = build_chat_model(PRIMARY_MODEL, max_completion_tokens=500,
                                 model_kwargs={"response_format": {"type": "json_object"}})
        result = {"rag_quality": {"queries": []}, "routing": {"queries": []}}
        progress["models"][settings.model] = result
        for item in stratified(data):
            trace = agent.invoke(item["query"], f"eval-{run_id}-{model_provider(settings.model)}-{item['query_id']}")
            if trace["live_export"] != "langfuse_live":
                raise RuntimeError("Agent trace export failed")
            score = judge_answer(agent, judge, item, trace)
            result["rag_quality"]["queries"].append({
                "query_id": item["query_id"], "trace_id": trace["trace_id"],
                "answer": trace["raw_answer"], "scores": score, **usage(trace)})
            result["rag_quality"]["metrics"] = aggregate([
                {key: row["scores"][key] for key in QUALITY_KEYS}
                for row in result["rag_quality"]["queries"]])
            result["cost_usd"] = agent.tracer.cost_total - initial_cost
            write_json(settings.artifacts_dir / "eval_summary.json", progress)
            print(settings.model, item["query_id"], {key: score[key] for key in QUALITY_KEYS}, flush=True)
        for item in routes:
            trace = agent.invoke(item["query"], f"eval-{run_id}-{model_provider(settings.model)}-{item['query_id']}")
            if trace["live_export"] != "langfuse_live":
                raise RuntimeError("Agent trace export failed")
            expected, actual = set(item["expected_tools"]), set(trace["selected_tools"])
            metrics = {"exact_match": float(actual == expected),
                       "tool_recall": len(expected & actual) / len(expected)}
            agent.tracer.log_score(trace["trace_id"], "tool_routing_accuracy", metrics["exact_match"])
            result["routing"]["queries"].append({
                "query_id": item["query_id"], "trace_id": trace["trace_id"],
                "expected": sorted(expected), "actual": sorted(actual), "metrics": metrics, **usage(trace)})
            result["routing"]["metrics"] = aggregate([row["metrics"] for row in result["routing"]["queries"]])
            result["cost_usd"] = agent.tracer.cost_total - initial_cost
            write_json(settings.artifacts_dir / "eval_summary.json", progress)
            print(settings.model, item["query_id"], metrics, sorted(actual), flush=True)
        rows = result["rag_quality"]["queries"] + result["routing"]["queries"]
        return {"model": settings.model, "provider": model_provider(settings.model),
                **result["rag_quality"]["metrics"], **result["routing"]["metrics"],
                "latency_ms": sum(row["latency_ms"] for row in rows) / len(rows),
                "input_tokens": sum(row["input_tokens"] for row in rows),
                "output_tokens": sum(row["output_tokens"] for row in rows),
                "agent_cost_usd": sum(row["estimated_cost_usd"] for row in rows),
                "cost_with_judge_usd": result["cost_usd"]}


def main():
    settings = Settings(budget_usd=0.20)
    path = settings.artifacts_dir
    path.mkdir(parents=True, exist_ok=True)
    # Fresh evaluation replaces only generated trace artifacts.
    for file in (path / "traces").glob("trace_*.json"):
        file.unlink()
    for name in ("execution_logs.jsonl", "langfuse_traces_export.json", "langfuse_live_api_proof.json"):
        (path / name).unlink(missing_ok=True)
    data = json.loads((ROOT / "eval/rag_eval_dataset.json").read_text())
    routes = json.loads((ROOT / "eval/tool_routing_dataset.json").read_text())
    docs = load_documents()
    chunks = chunk_documents(docs)
    run_id = uuid.uuid4().hex[:8]
    export_dataset(path)
    with HybridVectorStore(settings.qdrant_path, settings.embedding_model, chunks) as store:
        retrieval = benchmark(store, data)
        summary = {"status": "running", "documents": len(docs), "chunks": len(chunks),
                   "retrieval": retrieval, "run_id": run_id, "models": {}, "comparison": []}
        write_json(path / "eval_summary.json", summary)
        for model in (PRIMARY_MODEL, SECONDARY_MODEL):
            comparison = evaluate_model(replace(settings, model=model, base_url=None),
                                        store, data, routes, run_id, summary)
            summary["comparison"].append(comparison)
    primary = summary["models"][PRIMARY_MODEL]
    summary.update(status="complete", rag_quality=primary["rag_quality"], routing=primary["routing"],
                   cost_usd=sum(row["cost_with_judge_usd"] for row in summary["comparison"]))
    write_json(path / "eval_summary.json", summary)
    report(summary, path)
    sync_scores(path)
    verify(path)
    print("Evaluation complete", summary["comparison"], flush=True)


if __name__ == "__main__":
    main()
