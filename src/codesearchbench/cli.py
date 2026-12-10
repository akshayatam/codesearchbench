"""Command-line entry point for CodeSearchBench."""

import argparse

from qdrant_client import QdrantClient

from codesearchbench.data.records import DEFAULT_DATASET
from codesearchbench.indexing.lexical import (
    COLLECTION,
    create_collection,
    index_corpus,
)
from codesearchbench.retrieval.lexical import search


def main() -> None:
    parser = argparse.ArgumentParser(prog="codesearchbench")
    parser.add_argument(
        "--url",
        default="http://localhost:6333",
        help="Qdrant server URL",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    index_parser = commands.add_parser("index")
    index_parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the lexical collection",
    )
    index_parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
    )

    search_parser = commands.add_parser("search")
    search_parser.add_argument("query")
    search_parser.add_argument(
        "--strategy",
        choices=["word", "code"],
        default="code",
    )
    search_parser.add_argument("--limit", type=int, default=10)

    args = parser.parse_args()
    client = QdrantClient(url=args.url, timeout=60)

    if args.command == "index":
        exists = client.collection_exists(COLLECTION)

        if exists and not args.reset:
            parser.error(f"{COLLECTION} already exists. Pass --reset to rebuild it.")

        if exists:
            client.delete_collection(COLLECTION)

        create_collection(client)

        count = index_corpus(
            client,
            DEFAULT_DATASET,
            batch_size=args.batch_size,
        )

        print(f"Indexed {count:,} documents.")

    elif args.command == "search":
        results = search(
            client,
            args.query,
            strategy=args.strategy,
            limit=args.limit,
        )

        if not results:
            print("No matches found.")

        for result in results:
            print(
                f"{result.rank:>2}. "
                f"{result.source_id} "
                f"{result.title!r} "
                f"score={result.score:.4f}"
            )


if __name__ == "__main__":
    main()
