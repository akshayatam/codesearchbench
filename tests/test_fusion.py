"""Tests for Reciprocal Rank Fusion."""

import pytest

from codesearchbench.retrieval.fusion import reciprocal_rank_fusion
from codesearchbench.retrieval.lexical import SearchResult


def result(source_id: str, rank: int) -> SearchResult:
    return SearchResult(
        source_id=source_id,
        title=source_id,
        score=1.0 / rank,
        rank=rank,
    )


def test_rrf_matches_expected_formula():
    lexical = [result("A", 1), result("B", 2)]
    dense = [result("B", 1), result("A", 2)]

    fused = reciprocal_rank_fusion(lexical, dense, k=60)

    expected = 1 / 61 + 1 / 62

    assert len(fused) == 2
    assert fused[0].score == pytest.approx(expected)
    assert fused[1].score == pytest.approx(expected)


def test_rrf_uses_deterministic_tie_breaking():
    lexical = [result("B", 1), result("A", 2)]
    dense = [result("A", 1), result("B", 2)]

    fused = reciprocal_rank_fusion(lexical, dense)

    assert [item.source_id for item in fused] == ["A", "B"]


def test_shared_document_receives_both_contributions():
    lexical = [result("A", 1), result("B", 2)]
    dense = [result("B", 1), result("C", 2)]

    fused = reciprocal_rank_fusion(lexical, dense)

    assert fused[0].source_id == "B"
    assert fused[0].lexical_rank == 2
    assert fused[0].dense_rank == 1


def test_missing_rank_is_preserved():
    lexical = [result("A", 1)]
    dense = []

    fused = reciprocal_rank_fusion(lexical, dense)

    assert fused[0].source_id == "A"
    assert fused[0].lexical_rank == 1
    assert fused[0].dense_rank is None
    assert fused[0].dense_score is None


def test_weighted_rrf():
    lexical = [result("A", 1)]
    dense = [result("B", 1)]

    fused = reciprocal_rank_fusion(
        lexical,
        dense,
        lexical_weight=1.0,
        dense_weight=3.0,
    )

    assert fused[0].source_id == "B"
    assert fused[0].score == pytest.approx(3 / 61)


def test_duplicate_source_ids_rejected():
    lexical = [result("A", 1), result("A", 2)]

    with pytest.raises(ValueError, match="Duplicate"):
        reciprocal_rank_fusion(lexical, [])


def test_invalid_weights_rejected():
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(
            [],
            [],
            lexical_weight=0,
            dense_weight=0,
        )


def test_invalid_limit_rejected():
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion([], [], limit=0)
