"""Tests for hybrid retrieval orchestration."""

from unittest.mock import Mock, patch

import pytest

from codesearchbench.retrieval.hybrid import search
from codesearchbench.retrieval.lexical import SearchResult


def make_result(source_id: str) -> SearchResult:
    return SearchResult(
        source_id=source_id,
        title=source_id,
        score=1.0,
        rank=1,
    )


@patch("codesearchbench.retrieval.hybrid.dense_search")
@patch("codesearchbench.retrieval.hybrid.lexical_search")
def test_hybrid_calls_both_retrievers(
    lexical_mock,
    dense_mock,
):
    lexical_mock.return_value = [make_result("A")]
    dense_mock.return_value = [make_result("B")]

    client = Mock()
    embedder = Mock()

    response = search(
        client,
        embedder,
        "paginate revisions",
        candidate_limit=20,
        limit=5,
    )

    lexical_mock.assert_called_once_with(
        client,
        "paginate revisions",
        strategy="code",
        limit=20,
    )

    dense_mock.assert_called_once_with(
        client,
        embedder,
        "paginate revisions",
        limit=20,
    )

    assert len(response.results) == 2


def test_candidate_limit_must_cover_output_limit():
    with pytest.raises(ValueError, match="Candidate limit"):
        search(
            Mock(),
            Mock(),
            "query",
            candidate_limit=5,
            limit=10,
        )


def test_empty_hybrid_query_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        search(Mock(), Mock(), "   ")
