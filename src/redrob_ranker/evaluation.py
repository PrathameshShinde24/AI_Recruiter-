"""Ranking-evaluation metrics — the same family the challenge scores on.

The JD names this as a must-have: "designing evaluation frameworks for ranking
systems — NDCG, MRR, MAP". This module implements them cleanly so we can measure
a ranking (against any relevance ground truth) instead of eyeballing it, and so
the exact composite the organisers use is reproducible:

    composite = 0.50·NDCG@10 + 0.30·NDCG@50 + 0.15·MAP + 0.05·P@10

Relevance is graded (tier 0..4); "relevant" for binary metrics means tier >= 3,
matching the spec's "P@10 = fraction of top-10 that are tier 3+".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

RELEVANT_TIER = 3  # spec: "relevant" == tier 3 or above


def dcg_at_k(gains: list[float], k: int) -> float:
    """Discounted cumulative gain with exponential gain (2^rel - 1)."""
    dcg = 0.0
    for i, rel in enumerate(gains[:k]):
        dcg += (2 ** rel - 1) / math.log2(i + 2)  # rank i is position i+1
    return dcg


def ndcg_at_k(ranked_ids: list[str], relevance: dict[str, float], k: int) -> float:
    gains = [relevance.get(cid, 0.0) for cid in ranked_ids]
    ideal = sorted(relevance.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(gains, k) / idcg


def average_precision(ranked_ids: list[str], relevance: dict[str, float]) -> float:
    """AP over the ranking using binary relevance (tier >= RELEVANT_TIER)."""
    total_relevant = sum(1 for v in relevance.values() if v >= RELEVANT_TIER)
    if total_relevant == 0:
        return 0.0
    hits, score = 0, 0.0
    for i, cid in enumerate(ranked_ids):
        if relevance.get(cid, 0.0) >= RELEVANT_TIER:
            hits += 1
            score += hits / (i + 1)
    return score / total_relevant


def precision_at_k(ranked_ids: list[str], relevance: dict[str, float], k: int) -> float:
    if k == 0:
        return 0.0
    rel = sum(1 for cid in ranked_ids[:k] if relevance.get(cid, 0.0) >= RELEVANT_TIER)
    return rel / k


def reciprocal_rank(ranked_ids: list[str], relevance: dict[str, float]) -> float:
    for i, cid in enumerate(ranked_ids):
        if relevance.get(cid, 0.0) >= RELEVANT_TIER:
            return 1.0 / (i + 1)
    return 0.0


@dataclass
class EvalResult:
    ndcg_10: float
    ndcg_50: float
    map: float
    p_10: float
    p_5: float
    mrr: float
    composite: float

    def as_row(self) -> str:
        return (f"NDCG@10={self.ndcg_10:.4f}  NDCG@50={self.ndcg_50:.4f}  "
                f"MAP={self.map:.4f}  P@10={self.p_10:.4f}  "
                f"P@5={self.p_5:.4f}  MRR={self.mrr:.4f}  "
                f"=> COMPOSITE={self.composite:.4f}")


def evaluate(ranked_ids: list[str], relevance: dict[str, float]) -> EvalResult:
    n10 = ndcg_at_k(ranked_ids, relevance, 10)
    n50 = ndcg_at_k(ranked_ids, relevance, 50)
    mp = average_precision(ranked_ids, relevance)
    p10 = precision_at_k(ranked_ids, relevance, 10)
    p5 = precision_at_k(ranked_ids, relevance, 5)
    mrr = reciprocal_rank(ranked_ids, relevance)
    composite = 0.50 * n10 + 0.30 * n50 + 0.15 * mp + 0.05 * p10
    return EvalResult(n10, n50, mp, p10, p5, mrr, composite)
