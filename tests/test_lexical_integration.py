"""Integration checks for the indexed lexical corpus."""

import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from codesearchbench.indexing.ids import point_id
from codesearchbench.indexing.lexical import COLLECTION
from codesearchbench.retrieval.lexical import search


@pytest.fixture(scope="module")
def client():
    instance = QdrantClient(
        url="http://localhost:6333",
        timeout=30,
    )

    try:
        instance.get_collections()
    except ResponseHandlingException as exc:
        pytest.fail(f"Qdrant unavailable: {exc}")

    assert instance.collection_exists(COLLECTION), (
        "Run 'uv run codesearchbench index' first."
    )

    return instance


def test_collection_has_expected_count(client):
    info = client.get_collection(COLLECTION)

    assert info.points_count == 10000
    assert info.status == models.CollectionStatus.GREEN

    assert "code_word" in info.payload_schema
    assert "code_aware" in info.payload_schema


def test_original_id_mapping(client):
    points = client.retrieve(
        collection_name=COLLECTION,
        ids=[point_id("q100035")],
        with_payload=True,
    )

    assert len(points) == 1
    assert points[0].payload["source_id"] == "q100035"


def test_word_and_code_search(client):
    for strategy in ("word", "code"):
        results = search(
            client,
            "paginated queryset",
            strategy=strategy,
        )

        assert results
        assert all(result.source_id for result in results)
        assert all(result.rank > 0 for result in results)
