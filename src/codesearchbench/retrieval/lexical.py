"""BM25 search over code documents."""

from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient, models

from codesearchbench.indexing.lexical import COLLECTION

Strategy = Literal["word", "code"]

FIELD_MAP = {
    "word": "code_word",
    "code": "code_aware",
}


@dataclass(frozen=True)
class SearchResult:
    source_id: str
    title: str
    score: float
    rank: int


def search(
    client: QdrantClient,
    query: str,
    strategy: Strategy = "code",
    limit: int = 10,
    collection_name: str = COLLECTION,
) -> list[SearchResult]:
    """Search source code with the selected BM25 tokenizer."""
    if strategy not in FIELD_MAP:
        raise ValueError(f"Unknown strategy: {strategy}")

    if not query.strip():
        raise ValueError("Search query cannot be empty")

    if limit <= 0:
        raise ValueError("Limit must be positive")

    response = client.query_points(
        collection_name=collection_name,
        query=models.TextQuery(text=query),
        using=FIELD_MAP[strategy],
        limit=limit,
        with_payload=["source_id", "title"],
    )

    return [
        SearchResult(
            source_id=str(point.payload["source_id"]),
            title=str(point.payload.get("title", "")),
            score=point.score,
            rank=rank,
        )
        for rank, point in enumerate(response.points, start=1)
        if point.payload is not None
    ]
