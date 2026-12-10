"""Unit tests for dense retrieval."""

from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import numpy as np
import pytest

from codesearchbench.indexing.dense import (
    COLLECTION,
    VECTOR_NAME,
    create_collection,
)
from codesearchbench.retrieval.dense import search


def test_dense_collection_configuration():
    client = Mock()
    client.collection_exists.return_value = False

    create_collection(client, dimension=768)

    kwargs = client.create_collection.call_args.kwargs
    params = kwargs["vectors_config"][VECTOR_NAME]

    assert kwargs["collection_name"] == COLLECTION
    assert params.size == 768
    assert params.distance.value == "Cosine"


def test_existing_collection_rejected():
    client = Mock()
    client.collection_exists.return_value = True

    with pytest.raises(ValueError, match="already exists"):
        create_collection(client, dimension=768)


def test_dense_search_returns_source_ids():
    client = Mock()
    embedder = Mock()
    embedder.encode.return_value = np.ones((1, 768), dtype=np.float32)

    client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                id=str(UUID(int=1)),
                payload={
                    "source_id": "q100035",
                    "title": "get_revisions",
                },
                score=0.87,
            )
        ]
    )

    results = search(
        client,
        embedder,
        "paginate revisions",
    )

    assert len(results) == 1
    assert results[0].source_id == "q100035"
    assert results[0].rank == 1
    assert results[0].score == 0.87

    kwargs = client.query_points.call_args.kwargs
    assert kwargs["using"] == VECTOR_NAME
    assert len(kwargs["query"]) == 768


def test_empty_dense_query_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        search(Mock(), Mock(), "  ")


def test_invalid_dense_limit_rejected():
    with pytest.raises(ValueError, match="positive"):
        search(Mock(), Mock(), "database connection", limit=0)
