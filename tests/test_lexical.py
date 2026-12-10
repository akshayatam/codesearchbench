"""Tests for the lexical retrieval implementation."""

from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from codesearchbench.indexing.ids import point_id
from codesearchbench.indexing.lexical import batches, make_point
from codesearchbench.retrieval.lexical import search


def test_search_uses_custom_collection():
    client = Mock()
    client.query_points.return_value.points = []

    results = search(
        client,
        "retrieve paginated revision history",
        strategy="code",
        limit=10,
        collection_name="codesearchbench_lexical_codeonly",
    )

    assert results == []
    assert (
        client.query_points.call_args.kwargs["collection_name"]
        == "codesearchbench_lexical_codeonly"
    )


def test_point_ids_are_deterministic():
    first = point_id("q100035")
    second = point_id("q100035")

    assert first == second
    assert UUID(first).version == 5
    assert point_id("q100036") != first


def test_empty_source_id_fails():
    with pytest.raises(ValueError, match="cannot be empty"):
        point_id("")


def test_batched_records():
    records = iter({"id": str(i)} for i in range(5))
    groups = list(batches(records, 2))

    assert [len(group) for group in groups] == [2, 2, 1]


def test_invalid_batch_size():
    with pytest.raises(ValueError, match="positive"):
        list(batches(iter([]), 0))


def test_both_index_fields_contain_identical_text():
    point = make_point(
        {
            "id": "q100035",
            "code": "def get_revisions(): pass",
            "title": "get_revisions",
            "language": "python",
        }
    )

    assert point.payload["code_word"] == point.payload["code_aware"]
    assert point.payload["source_id"] == "q100035"


def test_search_returns_source_ids():
    client = Mock()

    client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                payload={
                    "source_id": "q100035",
                    "title": "get_revisions",
                },
                score=2.5,
            )
        ]
    )

    results = search(
        client,
        "paginate revisions",
        strategy="code",
    )

    assert len(results) == 1
    assert results[0].source_id == "q100035"
    assert results[0].rank == 1
    assert results[0].score == 2.5

    assert client.query_points.call_args.kwargs["using"] == "code_aware"


def test_invalid_search_strategy():
    with pytest.raises(ValueError, match="Unknown strategy"):
        search(Mock(), "test", strategy="invalid")


def test_empty_query_fails():
    with pytest.raises(ValueError, match="cannot be empty"):
        search(Mock(), "   ")
