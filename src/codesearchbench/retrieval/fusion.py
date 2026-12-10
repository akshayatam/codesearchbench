"""Rank fusion for lexical and dense code retrieval."""

from dataclasses import dataclass

from codesearchbench.retrieval.lexical import SearchResult

DEFAULT_RRF_K = 60


@dataclass(frozen=True)
class HybridResult:
    source_id: str
    title: str
    score: float
    rank: int
    lexical_rank: int | None
    dense_rank: int | None
    lexical_score: float | None
    dense_score: float | None


def reciprocal_rank_fusion(
    lexical: list[SearchResult],
    dense: list[SearchResult],
    *,
    k: int = DEFAULT_RRF_K,
    lexical_weight: float = 1.0,
    dense_weight: float = 1.0,
    limit: int = 10,
) -> list[HybridResult]:
    """Fuse two ordered result lists using weighted RRF."""
    if k <= 0:
        raise ValueError("RRF constant must be positive")

    if limit <= 0:
        raise ValueError("Result limit must be positive")

    if lexical_weight < 0 or dense_weight < 0:
        raise ValueError("Fusion weights cannot be negative")

    if lexical_weight + dense_weight <= 0:
        raise ValueError("At least one weight must be positive")

    scores: dict[str, float] = {}
    metadata: dict[str, dict] = {}

    for name, results, weight in (
        ("lexical", lexical, lexical_weight),
        ("dense", dense, dense_weight),
    ):
        seen: set[str] = set()

        for position, result in enumerate(results, start=1):
            source_id = result.source_id

            if source_id in seen:
                raise ValueError(f"Duplicate source ID in {name}: {source_id}")

            seen.add(source_id)

            if source_id not in metadata:
                metadata[source_id] = {
                    "title": result.title,
                    "lexical_rank": None,
                    "dense_rank": None,
                    "lexical_score": None,
                    "dense_score": None,
                }

            data = metadata[source_id]

            if result.title and not data["title"]:
                data["title"] = result.title

            data[f"{name}_rank"] = position
            data[f"{name}_score"] = result.score

            scores[source_id] = scores.get(source_id, 0.0) + weight / (k + position)

    # Deterministic tie-breaking by source ID.
    ordered = sorted(
        scores,
        key=lambda source_id: (-scores[source_id], source_id),
    )[:limit]

    return [
        HybridResult(
            source_id=source_id,
            title=metadata[source_id]["title"],
            score=scores[source_id],
            rank=rank,
            lexical_rank=metadata[source_id]["lexical_rank"],
            dense_rank=metadata[source_id]["dense_rank"],
            lexical_score=metadata[source_id]["lexical_score"],
            dense_score=metadata[source_id]["dense_score"],
        )
        for rank, source_id in enumerate(ordered, start=1)
    ]
