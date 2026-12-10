"""Unit tests for the benchmark runner."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from codesearchbench.evaluation.benchmark import (
    dense_retrieve,
    serialize_results,
    summarize_times,
)
from codesearchbench.retrieval.fusion import reciprocal_rank_fusion
from codesearchbench.retrieval.lexical import SearchResult


def make_result(
    source_id: str,
    rank: int,
    score: float,
) -> SearchResult:
    return SearchResult(
        source_id=source_id,
        title=source_id,
        score=score,
        rank=rank,
    )


def test_result_serialization():
    results = [
        make_result("q1", 1, 2.5),
        make_result("q2", 2, 1.8),
    ]

    assert serialize_results(results) == [
        {"source_id": "q1", "rank": 1, "score": 2.5},
        {"source_id": "q2", "rank": 2, "score": 1.8},
    ]


def test_nonfinite_score_rejected():
    results = [make_result("q1", 1, float("nan"))]

    with pytest.raises(ValueError, match="Non-finite"):
        serialize_results(results)


def test_timing_summary():
    summary = summarize_times([10.0, 20.0, 30.0, 40.0, 50.0])

    assert summary["mean_ms"] == 30.0
    assert summary["p50_ms"] == 30.0
    assert summary["p95_ms"] == 48.0


def test_empty_timing_rejected():
    with pytest.raises(ValueError, match="No timing"):
        summarize_times([])


def test_dense_retrieve_preserves_source_ids():
    client = Mock()
    client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                payload={"source_id": "q100035", "title": "get_revisions"},
                score=0.82,
            )
        ]
    )

    results = dense_retrieve(
        client,
        [0.1, 0.2, 0.3],
        limit=10,
    )

    assert len(results) == 1
    assert results[0].source_id == "q100035"
    assert results[0].rank == 1
    assert results[0].score == pytest.approx(0.82)


def test_fused_rankings_can_be_serialized():
    lexical = [make_result("q1", 1, 4.0)]
    dense = [make_result("q1", 1, 0.9)]

    fused = reciprocal_rank_fusion(
        lexical,
        dense,
        k=60,
    )

    serialized = serialize_results(fused)

    assert serialized[0]["source_id"] == "q1"
    assert serialized[0]["rank"] == 1
    assert serialized[0]["score"] == pytest.approx(2 / 61)


def test_dense_retrieve_uses_custom_collection():
    client = Mock()
    client.query_points.return_value = SimpleNamespace(points=[])

    dense_retrieve(
        client,
        [0.1, 0.2, 0.3],
        limit=10,
        collection_name="codesearchbench_dense_codeonly",
    )

    assert (
        client.query_points.call_args.kwargs["collection_name"]
        == "codesearchbench_dense_codeonly"
    )
