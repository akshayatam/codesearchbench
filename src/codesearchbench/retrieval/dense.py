"""Semantic source-code retrieval."""

from qdrant_client import QdrantClient

from codesearchbench.embeddings.jina import JinaCodeEmbedder
from codesearchbench.indexing.dense import COLLECTION, VECTOR_NAME
from codesearchbench.retrieval.lexical import SearchResult


def search(
    client: QdrantClient,
    embedder: JinaCodeEmbedder,
    query: str,
    limit: int = 10,
    collection_name: str = COLLECTION,
) -> list[SearchResult]:
    if not query.strip():
        raise ValueError("Search query cannot be empty")

    if limit <= 0:
        raise ValueError("Limit must be positive")

    vector = embedder.encode([query])[0]

    response = client.query_points(
        collection_name=collection_name,
        query=vector.tolist(),
        using=VECTOR_NAME,
        limit=limit,
        with_payload=["source_id", "title"],
    )

    results = []

    for rank, point in enumerate(response.points, start=1):
        if point.payload is None:
            raise RuntimeError("Missing payload in search result")

        results.append(
            SearchResult(
                source_id=str(point.payload["source_id"]),
                title=str(point.payload.get("title", "")),
                score=point.score,
                rank=rank,
            )
        )

    return results
