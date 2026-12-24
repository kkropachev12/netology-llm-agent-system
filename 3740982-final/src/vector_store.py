"""Persistent cosine search and corpus-wide BM25 with reciprocal rank fusion."""
import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .knowledge_base import Chunk

COLLECTION = "cloudops_kb"


def tokenize(text):
    return re.findall(r"[\w]+", text.lower())


@lru_cache(maxsize=2)
def load_embedder(model_name):
    # CPU is reproducible and fast for this small corpus.
    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except OSError:
        return SentenceTransformer(model_name, device="cpu")


def reciprocal_rank_fusion(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return scores


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    chunk_id: str
    title: str
    category: str
    text: str
    dense_score: float
    bm25_score: float
    rrf_score: float
    rank: int


class HybridVectorStore:
    def __init__(self, path, model_name, chunks):
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.ids = list(self.chunks)
        self.model_name = model_name
        self.embedder = load_embedder(model_name)
        self.client = QdrantClient(path=str(path))
        self.bm25 = BM25Okapi([tokenize(chunk.text) for chunk in chunks])
        try:
            self._index()
        except BaseException:
            self.close()
            raise

    def _encode(self, texts, query=False):
        prefix = ("query: " if query else "passage: ") if "e5" in self.model_name.lower() else ""
        return self.embedder.encode([prefix + text for text in texts], normalize_embeddings=True,
                                    show_progress_bar=False, batch_size=16)

    def _index(self):
        fingerprint = hashlib.sha256(json.dumps([self.model_name, [c.payload() for c in self.chunks.values()]],
                                               ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if self.client.collection_exists(COLLECTION):
            points, _ = self.client.scroll(COLLECTION, limit=1)
            if (points and points[0].payload.get("fingerprint") == fingerprint
                    and self.client.count(COLLECTION, exact=True).count == len(self.ids)):
                return
            self.client.delete_collection(COLLECTION)
        vectors = self._encode([c.text for c in self.chunks.values()])
        self.client.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=vectors.shape[1], distance=models.Distance.COSINE))
        self.client.upsert(COLLECTION, points=[
            models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                               vector=vector.tolist(), payload={**chunk.payload(), "fingerprint": fingerprint})
            for chunk, vector in zip(self.chunks.values(), vectors)
        ])

    def search(self, query, top_k=5, mode="hybrid", category=""):
        if mode not in {"dense", "bm25", "hybrid"} or top_k < 1:
            raise ValueError("Invalid retrieval mode or top_k")
        ids = [cid for cid in self.ids if not category or self.chunks[cid].category == category]
        if not ids:
            return []
        dense = {}
        sparse = {}
        payloads = {}
        if mode in {"dense", "hybrid"}:
            match = models.Filter(must=[models.FieldCondition(key="category", match=models.MatchValue(value=category))]) if category else None
            points = self.client.query_points(COLLECTION, query=self._encode([query], query=True)[0].tolist(),
                                              query_filter=match, limit=len(ids), with_payload=True).points
            dense = {p.payload["chunk_id"]: float(p.score) for p in points}
            payloads = {p.payload["chunk_id"]: p.payload for p in points}
        if mode in {"bm25", "hybrid"}:
            scores = self.bm25.get_scores(tokenize(query))
            sparse = {cid: float(score) for cid, score in zip(self.ids, scores) if cid in ids}
        dense_rank = sorted(dense, key=dense.get, reverse=True)
        bm25_rank = sorted(sparse, key=sparse.get, reverse=True)
        # Exclude zero-evidence sparse hits from fusion.
        fusion = reciprocal_rank_fusion([dense_rank, [cid for cid in bm25_rank if sparse[cid] > 0]])
        order = {"dense": dense_rank, "bm25": bm25_rank,
                 "hybrid": sorted(fusion, key=fusion.get, reverse=True)}[mode]
        result = []
        for rank, cid in enumerate(order[:top_k], 1):
            chunk = payloads.get(cid, self.chunks[cid].payload())
            result.append(RetrievedChunk(chunk["doc_id"], cid, chunk["title"], chunk["category"],
                                         chunk["text"], dense.get(cid, 0.), sparse.get(cid, 0.),
                                         fusion.get(cid, 0.), rank))
        return result

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
