import math

import pytest

from eval.metrics import hit_at_k, recall_at_k, mrr_at_k, ndcg_at_k
from src.knowledge_base import chunk_documents, load_documents
from src.vector_store import HybridVectorStore, reciprocal_rank_fusion


def test_metrics():
    ranking = ["a", "x", "a", "b"]
    relevant = ["a", "b"]
    assert hit_at_k(ranking, relevant, 1) == 1
    assert recall_at_k(ranking, relevant, 3) == .5
    assert recall_at_k(ranking, relevant, 4) == 1
    assert mrr_at_k(["x", "b"], relevant, 5) == .5
    assert ndcg_at_k(ranking, relevant, 4) == pytest.approx((1+1/math.log2(5))/(1+1/math.log2(3)))
    assert ndcg_at_k([], [], 5) == 0
    assert hit_at_k([], relevant, 5) == 0


def test_corpus_chunking():
    docs = load_documents()
    chunks = chunk_documents(docs)
    assert len(docs) == 24
    assert 65 <= len(chunks) <= 80
    assert len(set(c.chunk_id for c in chunks)) == len(chunks)
    assert len({c.category for c in chunks}) == 6
    assert all(c.title and c.text and c.service for c in chunks)
    assert " ".join(docs[0]["content"].split("\n\n")[0].split()[-18:]) in chunks[1].text


def test_rrf():
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
    assert scores["b"] == pytest.approx(1/62+1/61)
    assert scores["b"] > scores["a"] > scores["c"]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_retrieval(vector_store, mode):
    chunks = vector_store.search("Redis OOM maxmemory eviction, команда INFO memory", mode=mode)
    assert len(chunks) == 5
    assert chunks[0].doc_id == "RB-REDIS-001"
    if mode != "bm25":
        assert chunks[0].dense_score > .5
    if mode == "hybrid":
        assert chunks[0].rrf_score > 0


def test_filter_and_persistence(tmp_path, settings):
    chunks = chunk_documents(load_documents())[:12]
    with HybridVectorStore(tmp_path / "vector", settings.embedding_model, chunks) as store:
        result = store.search("Gold", category="sla_policies")
        assert all(c.category == "sla_policies" for c in result)
        assert store.search("Gold", category="runbooks") == []
    with HybridVectorStore(tmp_path / "vector", settings.embedding_model, chunks) as reopened:
        assert reopened.search("Gold")[0].chunk_id == result[0].chunk_id
