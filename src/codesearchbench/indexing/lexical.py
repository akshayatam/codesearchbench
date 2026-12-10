"""Create and populate the lexical Qdrant collection."""

from collections.abc import Iterator
from itertools import islice
from pathlib import Path

from qdrant_client import QdrantClient, models

from codesearchbench.data.records import (
    iter_documents,
    verify_corpus,
)
from codesearchbench.indexing.ids import point_id

COLLECTION = "codesearchbench_lexical"


def create_collection(
    client: QdrantClient,
    *,
    collection_name: str = COLLECTION,
) -> None:
    if client.collection_exists(collection_name):
        raise ValueError(
            f"{collection_name} already exists. Explicitly reset it before recreating."
        )

    client.create_collection(
        collection_name=collection_name,
        vectors_config={},
    )

    for field, tokenizer in (
        ("code_word", models.TokenizerType.WORD),
        ("code_aware", models.TokenizerType.CODE),
    ):
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=tokenizer,
                lowercase=True,
                scoring=True,
            ),
            wait=True,
        )


def make_point(document: dict) -> models.PointStruct:
    """Convert a source record into a Qdrant point."""
    code = document["code"]

    return models.PointStruct(
        id=point_id(document["id"]),
        vector={},
        payload={
            "source_id": document["id"],
            "title": document.get("title", ""),
            "language": document.get("language", "python"),
            "partition": document.get("partition", ""),
            "code": code,
            "code_word": code,
            "code_aware": code,
        },
    )


def batches(
    records: Iterator[dict],
    size: int,
) -> Iterator[list[dict]]:
    """Yield bounded batches of source records."""
    if size <= 0:
        raise ValueError("Batch size must be positive")

    while batch := list(islice(records, size)):
        yield batch


def index_corpus(
    client: QdrantClient,
    root: Path,
    batch_size: int = 100,
    collection_name: str = COLLECTION,
) -> int:
    """Upload and verify all corpus documents."""
    manifest = verify_corpus(root)
    expected = manifest["corpus_count"]

    inserted = 0

    for batch in batches(iter_documents(root), batch_size):
        points = [make_point(document) for document in batch]

        client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True,
        )

        inserted += len(points)
        print(f"\rIndexed {inserted:,}/{expected:,}", end="", flush=True)

    print()

    info = client.get_collection(collection_name)

    if inserted != expected or info.points_count != expected:
        raise RuntimeError(
            f"Incomplete indexing: uploaded={inserted}, "
            f"stored={info.points_count}, expected={expected}"
        )

    if info.status != models.CollectionStatus.GREEN:
        raise RuntimeError(f"Collection is not ready: {info.status}")

    return inserted
