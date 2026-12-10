"""Phase 1: Compare Qdrant's word and code tokenizers."""

import argparse

from qdrant_client import QdrantClient, models

COLLECTION = "codesearchbench_phase1"

SAMPLES = [
    {
        "id": 1,
        "symbol": "getUserPermissions",
        "code": "def getUserPermissions(user_id): return permissions[user_id]",
    },
    {
        "id": 2,
        "symbol": "parseHTTPRequest",
        "code": "def parseHTTPRequest(raw_request): return parse(raw_request)",
    },
    {
        "id": 3,
        "symbol": "calculateInvoiceTotal",
        "code": "def calculateInvoiceTotal(items): return sum(items)",
    },
    {
        "id": 4,
        "symbol": "sha256_hash",
        "code": "def sha256_hash(data): return hashlib.sha256(data).hexdigest()",
    },
    {
        "id": 5,
        "symbol": "XMLHttpRequest",
        "code": "const XMLHttpRequest = createRequest();",
    },
    {
        "id": 6,
        "symbol": "HashMap",
        "code": "let cache = HashMap::new();",
    },
]


def create_demo_collection(client: QdrantClient) -> None:
    """Create two comparable BM25 indexes."""
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={},
    )

    for field, tokenizer in [
        ("code_word", models.TokenizerType.WORD),
        ("code_aware", models.TokenizerType.CODE),
    ]:
        client.create_payload_index(
            collection_name=COLLECTION,
            field_name=field,
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=tokenizer,
                lowercase=True,
                scoring=True,
            ),
            wait=True,
        )


def insert_samples(client: QdrantClient) -> None:
    """Index identical identifiers with both tokenizers."""
    points = []

    for sample in SAMPLES:
        points.append(
            models.PointStruct(
                id=sample["id"],
                vector={},
                payload={
                    "symbol": sample["symbol"],
                    "code": sample["code"],
                    "code_word": sample["symbol"],
                    "code_aware": sample["symbol"],
                },
            )
        )

    client.upsert(
        collection_name=COLLECTION,
        points=points,
        wait=True,
    )


def search(
    client: QdrantClient,
    query: str,
    field: str,
) -> list[models.ScoredPoint]:
    """Run BM25 against the selected text index."""
    response = client.query_points(
        collection_name=COLLECTION,
        query=models.TextQuery(text=query),
        using=field,
        limit=10,
        with_payload=True,
    )

    return response.points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the Phase 1 demo collection.",
    )
    args = parser.parse_args()

    client = QdrantClient(url="http://localhost:6333", timeout=15)

    if client.collection_exists(COLLECTION):
        if args.reset:
            client.delete_collection(COLLECTION)
        else:
            parser.error(
                f"{COLLECTION} already exists. "
                "Use --reset to recreate this demo collection."
            )

    create_demo_collection(client)
    insert_samples(client)

    queries = [
        "get_user_permissions",
        "http request",
        "invoice total",
        "sha256",
        "hashmap",
    ]

    for query in queries:
        print(f"\nQuery: {query}")

        for field in ("code_word", "code_aware"):
            results = search(client, query, field)

            matches = [
                f"{point.payload['symbol']} ({point.score:.3f})"
                for point in results
                if point.payload is not None
            ]

            print(f"  {field}: {matches or ['No matches']}")


if __name__ == "__main__":
    main()
