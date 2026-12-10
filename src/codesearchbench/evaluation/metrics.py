"""Ranking metrics for code retrieval evaluation."""

import math
from collections.abc import Mapping, Sequence


def evaluate_query(
    relevant: Mapping[str, int],
    ranked_ids: Sequence[str],
    *,
    k: int = 10,
) -> dict[str, float]:
    """Evaluate one query using graded relevance judgments."""
    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant:
        raise ValueError("Query has no relevance judgments")

    if any(score <= 0 for score in relevant.values()):
        raise ValueError("Relevance scores must be positive")

    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("Duplicate documents in ranking")

    top_k = ranked_ids[:k]
    hits = [relevant.get(document_id, 0) for document_id in top_k]

    # Discounted cumulative gain.
    dcg = sum(
        (2**score - 1) / math.log2(rank + 1) for rank, score in enumerate(hits, start=1)
    )

    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(
        (2**score - 1) / math.log2(rank + 1)
        for rank, score in enumerate(ideal, start=1)
    )

    first_rank = next(
        (rank for rank, score in enumerate(hits, start=1) if score > 0),
        None,
    )

    relevant_found = sum(score > 0 for score in hits)

    return {
        "ndcg@10": dcg / idcg if idcg else 0.0,
        "mrr@10": 1.0 / first_rank if first_rank else 0.0,
        "recall@10": relevant_found / len(relevant),
        "hit@1": float(bool(hits and hits[0] > 0)),
    }


def aggregate(
    per_query: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    """Macro-average metrics over all evaluation queries."""
    if not per_query:
        raise ValueError("No queries to evaluate")

    metrics = ("ndcg@10", "mrr@10", "recall@10", "hit@1")

    return {
        metric: sum(scores[metric] for scores in per_query.values()) / len(per_query)
        for metric in metrics
    }
