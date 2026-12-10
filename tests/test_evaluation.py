"""Tests for retrieval metric calculations."""

import pytest

from codesearchbench.evaluation.metrics import (
    aggregate,
    evaluate_query,
)


def test_perfect_ranking():
    scores = evaluate_query(
        {"relevant": 1},
        ["relevant", "other"],
    )

    assert scores["ndcg@10"] == pytest.approx(1.0)
    assert scores["mrr@10"] == pytest.approx(1.0)
    assert scores["recall@10"] == pytest.approx(1.0)
    assert scores["hit@1"] == pytest.approx(1.0)


def test_relevant_document_at_rank_two():
    scores = evaluate_query(
        {"relevant": 1},
        ["other", "relevant"],
    )

    assert scores["ndcg@10"] == pytest.approx(1 / 1.584962500721156)
    assert scores["mrr@10"] == pytest.approx(0.5)
    assert scores["recall@10"] == pytest.approx(1.0)
    assert scores["hit@1"] == 0.0


def test_missing_relevant_document():
    scores = evaluate_query(
        {"relevant": 1},
        ["other"],
    )

    assert all(value == 0.0 for value in scores.values())


def test_empty_results_are_valid():
    scores = evaluate_query({"relevant": 1}, [])

    assert scores["ndcg@10"] == 0.0
    assert scores["recall@10"] == 0.0


def test_duplicate_results_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_query(
            {"relevant": 1},
            ["other", "other"],
        )


def test_multiple_relevant_documents():
    scores = evaluate_query(
        {"A": 1, "B": 1},
        ["A", "C"],
    )

    assert scores["recall@10"] == pytest.approx(0.5)


def test_macro_average():
    per_query = {
        "q1": {
            "ndcg@10": 1.0,
            "mrr@10": 1.0,
            "recall@10": 1.0,
            "hit@1": 1.0,
        },
        "q2": {
            "ndcg@10": 0.0,
            "mrr@10": 0.0,
            "recall@10": 0.0,
            "hit@1": 0.0,
        },
    }

    result = aggregate(per_query)

    assert all(value == 0.5 for value in result.values())
