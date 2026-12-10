"""Command-line entry point for CodeSearchBench."""

import argparse
import math

from qdrant_client import QdrantClient

from codesearchbench.data.records import DEFAULT_DATASET
from codesearchbench.embeddings.jina import JinaCodeEmbedder
from codesearchbench.indexing.dense import (
    COLLECTION as DENSE_COLLECTION,
)
from codesearchbench.indexing.dense import (
    create_collection as create_dense_collection,
)
from codesearchbench.indexing.dense import (
    index_corpus as index_dense_corpus,
)
from codesearchbench.indexing.lexical import (
    COLLECTION,
    create_collection,
    index_corpus,
)
from codesearchbench.retrieval.dense import (
    search as dense_search,
)
from codesearchbench.retrieval.hybrid import (
    search as hybrid_search,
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

    dense_index = commands.add_parser("index-dense")
    dense_index.add_argument("--reset", action="store_true")
    dense_index.add_argument("--batch-size", type=int, default=8)
    dense_index.add_argument("--limit", type=int, default=None)
    dense_index.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    dense_index.add_argument("--model-revision", required=True)

    dense_search_parser = commands.add_parser("search-dense")
    dense_search_parser.add_argument("query")
    dense_search_parser.add_argument("--limit", type=int, default=10)
    dense_search_parser.add_argument(
        "--device", choices=["auto", "cpu", "mps"], default="auto"
    )
    dense_search_parser.add_argument("--model-revision", required=True)

    hybrid_parser = commands.add_parser("search-hybrid")
    hybrid_parser.add_argument("query")
    hybrid_parser.add_argument("--limit", type=int, default=10)
    hybrid_parser.add_argument("--candidates", type=int, default=50)
    hybrid_parser.add_argument("--rrf-k", type=int, default=60)
    hybrid_parser.add_argument("--lexical-weight", type=float, default=1.0)
    hybrid_parser.add_argument("--dense-weight", type=float, default=1.0)
    hybrid_parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps"],
        default="auto",
    )
    hybrid_parser.add_argument(
        "--model-revision",
        required=True,
    )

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

    elif args.command == "index-dense":
        # Refuse to destroy an existing index without --reset.
        exists = client.collection_exists(DENSE_COLLECTION)

        if exists and not args.reset:
            parser.error(
                f"{DENSE_COLLECTION} already exists. Pass --reset to rebuild it."
            )

        embedder = JinaCodeEmbedder.load(
            device=args.device,
            revision=args.model_revision,
        )

        if exists:
            client.delete_collection(DENSE_COLLECTION)

        create_dense_collection(client, embedder.dimension)

        statistics = index_dense_corpus(
            client,
            embedder,
            DEFAULT_DATASET,
            batch_size=args.batch_size,
            limit=args.limit,
        )

        import json

        print(json.dumps(statistics, indent=2))

    elif args.command == "search-dense":
        embedder = JinaCodeEmbedder.load(
            device=args.device,
            revision=args.model_revision,
        )

        results = dense_search(
            client,
            embedder,
            args.query,
            limit=args.limit,
        )

        for result in results:
            print(
                f"{result.rank:>2}. "
                f"{result.source_id} "
                f"{result.title!r} "
                f"score={result.score:.4f}"
            )

    elif args.command == "search-hybrid":
        if args.limit <= 0:
            parser.error("--limit must be positive")

        if args.candidates < args.limit:
            parser.error("--candidates must be at least --limit")

        if args.rrf_k <= 0:
            parser.error("--rrf-k must be positive")

        if (
            not math.isfinite(args.lexical_weight)
            or not math.isfinite(args.dense_weight)
            or args.lexical_weight < 0
            or args.dense_weight < 0
            or args.lexical_weight + args.dense_weight <= 0
        ):
            parser.error("Weights must be finite, non-negative, and not both zero")

        embedder = JinaCodeEmbedder.load(
            device=args.device,
            revision=args.model_revision,
        )

        response = hybrid_search(
            client,
            embedder,
            args.query,
            limit=args.limit,
            candidate_limit=args.candidates,
            rrf_k=args.rrf_k,
            lexical_weight=args.lexical_weight,
            dense_weight=args.dense_weight,
        )

        for result in response.results:
            lexical_rank = (
                str(result.lexical_rank) if result.lexical_rank is not None else "-"
            )
            dense_rank = (
                str(result.dense_rank) if result.dense_rank is not None else "-"
            )

            print(
                f"{result.rank:>2}. "
                f"{result.source_id} "
                f"{result.title!r} "
                f"rrf={result.score:.6f} "
                f"bm25_rank={lexical_rank} "
                f"dense_rank={dense_rank}"
            )


if __name__ == "__main__":
    main()
