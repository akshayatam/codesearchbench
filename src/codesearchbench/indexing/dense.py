"""Index code embeddings in a dedicated Qdrant collection."""

import time
from pathlib import Path

from qdrant_client import QdrantClient, models

from codesearchbench.data.records import (
    iter_documents,
    verify_corpus,
)
from codesearchbench.embeddings.jina import JinaCodeEmbedder
from codesearchbench.indexing.ids import point_id
from codesearchbench.indexing.lexical import batches

COLLECTION = "codesearchbench_dense"
VECTOR_NAME = "jina_code"


def create_collection(
    client: QdrantClient,
    dimension: int,
    collection_name: str = COLLECTION,
) -> None:
    if client.collection_exists(collection_name):
        raise ValueError(f"Collection already exists: {collection_name}")

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            VECTOR_NAME: models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE,
            )
        },
    )


def index_corpus(
    client: QdrantClient,
    embedder: JinaCodeEmbedder,
    root: Path,
    *,
    collection_name: str = COLLECTION,
    batch_size: int = 8,
    limit: int | None = None,
) -> dict:
    manifest = verify_corpus(root)
    expected = manifest["corpus_count"]

    if limit is not None:
        if limit <= 0 or limit > expected:
            raise ValueError("Invalid document limit")
        expected = limit

    started = time.perf_counter()
    embedding_seconds = 0.0
    upload_seconds = 0.0
    indexed = 0

    records = iter_documents(root)

    if limit is not None:
        from itertools import islice

        records = islice(records, limit)

    for batch in batches(records, batch_size):
        texts = [document["code"] for document in batch]

        t0 = time.perf_counter()
        vectors = embedder.encode(
            texts,
            batch_size=batch_size,
        )
        embedding_seconds += time.perf_counter() - t0

        points = [
            models.PointStruct(
                id=point_id(document["id"]),
                vector={VECTOR_NAME: vector.tolist()},
                payload={
                    "source_id": document["id"],
                    "title": document.get("title", ""),
                    "language": document.get("language", "python"),
                },
            )
            for document, vector in zip(batch, vectors, strict=True)
        ]

        t0 = time.perf_counter()
        client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True,
        )
        upload_seconds += time.perf_counter() - t0

        indexed += len(points)
        print(
            f"\rIndexed {indexed:,}/{expected:,}",
            end="",
            flush=True,
        )

    print()

    info = client.get_collection(collection_name)
    if info.points_count != expected:
        raise RuntimeError(f"Expected {expected} points, found {info.points_count}")

    return {
        "documents": indexed,
        "dimension": embedder.dimension,
        "device": embedder.device,
        "embedding_seconds": round(embedding_seconds, 3),
        "upload_seconds": round(upload_seconds, 3),
        "total_seconds": round(time.perf_counter() - started, 3),
    }
