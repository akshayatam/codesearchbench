"""Integration tests for the Phase 1 Qdrant experiment."""

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from codesearchbench.phase1_demo import COLLECTION, search


@pytest.fixture
def client() -> QdrantClient:
    instance = QdrantClient(
        url="http://localhost:6333",
        timeout=10,
    )

    try:
        instance.get_collections()
    except ResponseHandlingException as exc:
        pytest.fail(f"Cannot connect to local Qdrant: {exc}")

    assert instance.collection_exists(COLLECTION), (
        f"Collection '{COLLECTION}' is missing. "
        "Run the Phase 1 demo with --reset first."
    )

    return instance


def test_identical_content(client: QdrantClient) -> None:
    points, _ = client.scroll(
        collection_name=COLLECTION,
        with_payload=True,
        limit=100,
    )

    assert len(points) == 6

    for point in points:
        assert point.payload is not None
        assert point.payload["code_word"] == point.payload["code_aware"]


def test_code_tokenizer_finds_camel_case(
    client: QdrantClient,
) -> None:
    results = search(
        client,
        "get_user_permissions",
        "code_aware",
    )

    assert 1 in {point.id for point in results}


def test_word_tokenizer_misses_identifier_variation(
    client: QdrantClient,
) -> None:
    results = search(
        client,
        "get_user_permissions",
        "code_word",
    )

    assert 1 not in {point.id for point in results}


def test_code_tokenizer_handles_acronyms(
    client: QdrantClient,
) -> None:
    results = search(
        client,
        "http request",
        "code_aware",
    )

    ids = {point.id for point in results}

    assert 2 in ids
    assert 5 in ids


def test_word_tokenizer_finds_exact_identifier(
    client: QdrantClient,
) -> None:
    results = search(
        client,
        "getUserPermissions",
        "code_word",
    )

    assert 1 in {point.id for point in results}


def test_code_tokenizer_finds_snake_case_identifier(
    client: QdrantClient,
) -> None:
    results = search(
        client,
        "getUserPermissions",
        "code_aware",
    )

    assert 1 in {point.id for point in results}
