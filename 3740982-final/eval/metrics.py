"""Document-level relevance measured over ranked chunks. Duplicate doc IDs get no extra credit."""
import math
from statistics import mean


def hit_at_k(ranking, relevant, k):
    return float(bool(set(ranking[:k]) & set(relevant)))


def recall_at_k(ranking, relevant, k):
    relevant = set(relevant)
    return len(set(ranking[:k]) & relevant) / len(relevant) if relevant else 0.


def mrr_at_k(ranking, relevant, k):
    relevant = set(relevant)
    return next((1 / rank for rank, doc in enumerate(ranking[:k], 1) if doc in relevant), 0.)


def ndcg_at_k(ranking, relevant, k):
    relevant = set(relevant)
    seen = set()
    dcg = 0.
    for rank, doc in enumerate(ranking[:k], 1):
        if doc in relevant and doc not in seen:
            dcg += 1 / math.log2(rank + 1)
            seen.add(doc)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.


def retrieval_metrics(ranking, relevant):
    return {**{f"Hit@{k}": hit_at_k(ranking, relevant, k) for k in (1, 3, 5)},
            **{f"Recall@{k}": recall_at_k(ranking, relevant, k) for k in (3, 5)},
            "MRR@5": mrr_at_k(ranking, relevant, 5), "NDCG@5": ndcg_at_k(ranking, relevant, 5)}


def aggregate(rows):
    return {key: mean(row[key] for row in rows) for key in rows[0]}
