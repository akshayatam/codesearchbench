"""Hybrid retrieval using code-aware BM25 and dense embeddings."""

import math
from dataclasses import dataclass

from qdrant_client import QdrantClient

from codesearchbench.embeddings.jina import JinaCodeEmbedder
from codesearchbench.retrieval.dense import search as dense_search
from codesearchbench.retrieval.fusion import (
    HybridResult,
    reciprocal_rank_fusion,
)
from codesearchbench.retrieval.lexical import (
    SearchResult,
)
from codesearchbench.retrieval.lexical import (
    search as lexical_search,
)


@dataclass(frozen=True)
class HybridSearchResponse:
    results: list[HybridResult]
    lexical_results: list[SearchResult]
    dense_results: list[SearchResult]


def search(
    client: QdrantClient,
    embedder: JinaCodeEmbedder,
    query: str,
    *,
    limit: int = 10,
    candidate_limit: int = 50,
    rrf_k: int = 60,
    lexical_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> HybridSearchResponse:
    """Retrieve candidates from both indexes and fuse rankings."""
    if not query.strip():
        raise ValueError("Search query cannot be empty")

    if limit <= 0:
        raise ValueError("Result limit must be positive")

    if candidate_limit < limit:
        raise ValueError("Candidate limit must be at least the result limit")

    lexical_results = lexical_search(
        client,
        query,
        strategy="code",
        limit=candidate_limit,
    )

    dense_results = dense_search(
        client,
        embedder,
        query,
        limit=candidate_limit,
    )

    if not all(math.isfinite(value) for value in (lexical_weight, dense_weight)):
        raise ValueError("Fusion weights must be finite")

    fused = reciprocal_rank_fusion(
        lexical_results,
        dense_results,
        k=rrf_k,
        lexical_weight=lexical_weight,
        dense_weight=dense_weight,
        limit=limit,
    )

    return HybridSearchResponse(
        results=fused,
        lexical_results=lexical_results,
        dense_results=dense_results,
    )
