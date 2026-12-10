"""Execute the four CodeSearchBench retrieval baselines."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from qdrant_client import QdrantClient

from codesearchbench.data.records import (
    DEFAULT_DATASET,
    verify_corpus,
)
from codesearchbench.embeddings.jina import JinaCodeEmbedder
from codesearchbench.evaluation.runner import evaluate_run
from codesearchbench.indexing.dense import (
    COLLECTION as DENSE_COLLECTION,
)
from codesearchbench.indexing.dense import (
    VECTOR_NAME,
)
from codesearchbench.indexing.lexical import (
    COLLECTION as LEXICAL_COLLECTION,
)
from codesearchbench.retrieval.fusion import (
    reciprocal_rank_fusion,
)
from codesearchbench.retrieval.lexical import (
    SearchResult,
)
from codesearchbench.retrieval.lexical import (
    search as lexical_search,
)

STRATEGIES = ("b1_word", "b2_code", "b3_dense", "h1_rrf")
CANDIDATE_LIMIT = 50
RRF_K = 60


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def verify_dataset(root: Path) -> dict:
    """Check all input hashes before benchmarking."""
    manifest = verify_corpus(root)

    for filename in ("queries.jsonl", "qrels.jsonl"):
        path = root / filename
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = manifest["sha256"][filename]

        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {filename}")

    if manifest.get("retrieval_direction") != "text_to_code":
        raise ValueError("Expected text-to-code dataset")

    return manifest


def validate_collections(
    client: QdrantClient,
    expected: int,
    *,
    lexical_collection: str = LEXICAL_COLLECTION,
    dense_collection: str = DENSE_COLLECTION,
) -> None:
    """Require both previously indexed collections."""
    for collection in (lexical_collection, dense_collection):
        info = client.get_collection(collection)

        if info.points_count != expected:
            raise RuntimeError(
                f"{collection}: expected {expected} points, found {info.points_count}"
            )

        if info.status.value != "green":
            raise RuntimeError(f"{collection} is not ready: {info.status}")


def dense_retrieve(
    client: QdrantClient,
    vector: list[float],
    *,
    limit: int,
    collection_name: str = DENSE_COLLECTION,
) -> list[SearchResult]:
    """Search the existing Jina vector index."""
    response = client.query_points(
        collection_name=collection_name,
        query=vector,
        using=VECTOR_NAME,
        limit=limit,
        with_payload=["source_id", "title"],
    )

    results = []

    for rank, point in enumerate(response.points, start=1):
        if point.payload is None:
            raise RuntimeError("Dense result has no payload")

        results.append(
            SearchResult(
                source_id=str(point.payload["source_id"]),
                title=str(point.payload.get("title", "")),
                score=float(point.score),
                rank=rank,
            )
        )

    return results


def serialize_results(results: list) -> list[dict]:
    """Store independent and fused rankings identically."""
    serialized = []

    for result in results:
        score = float(result.score)

        if not math.isfinite(score):
            raise ValueError("Non-finite retrieval score")

        serialized.append(
            {
                "source_id": result.source_id,
                "rank": result.rank,
                "score": score,
            }
        )

    return serialized


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def summarize_times(values: list[float]) -> dict:
    if not values:
        raise ValueError("No timing measurements")

    ordered = sorted(values)

    def percentile(p: float) -> float:
        position = (len(ordered) - 1) * p
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower

        return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

    return {
        "mean_ms": round(statistics.mean(values), 3),
        "p50_ms": round(statistics.median(values), 3),
        "p95_ms": round(percentile(0.95), 3),
    }


def sequential_request_costs(
    *,
    word_ms: float,
    code_ms: float,
    embedding_ms: float,
    dense_search_ms: float,
    fusion_ms: float,
) -> dict[str, float]:
    """Estimate sequential request cost from per-query stage durations."""
    return {
        "word_bm25": word_ms,
        "code_bm25": code_ms,
        "dense": embedding_ms + dense_search_ms,
        "hybrid": code_ms + embedding_ms + dense_search_ms + fusion_ms,
    }


def execute_benchmark(
    client: QdrantClient,
    embedder: JinaCodeEmbedder,
    dataset_root: Path,
    output_dir: Path,
    *,
    model_revision: str,
    candidate_limit: int = CANDIDATE_LIMIT,
    rrf_k: int = RRF_K,
    lexical_collection: str = LEXICAL_COLLECTION,
    dense_collection: str = DENSE_COLLECTION,
) -> dict:
    """Run each query once per base retriever and cache results."""
    if candidate_limit < 10:
        raise ValueError("Candidate limit must be at least 10")

    if rrf_k <= 0:
        raise ValueError("RRF constant must be positive")

    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")

    manifest = verify_dataset(dataset_root)
    queries = read_jsonl(dataset_root / "queries.jsonl")

    if len(queries) != manifest["query_count"]:
        raise ValueError("Query count differs from manifest")

    query_ids = [row["id"] for row in queries]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs")

    validate_collections(
        client,
        manifest["corpus_count"],
        lexical_collection=lexical_collection,
        dense_collection=dense_collection,
    )

    runs = {name: [] for name in STRATEGIES}
    timings = {
        "b1_word_search": [],
        "b2_code_search": [],
        "query_embedding": [],
        "b3_dense_search": [],
        "h1_fusion": [],
    }

    request_timings = {
        "word_bm25": [],
        "code_bm25": [],
        "dense": [],
        "hybrid": [],
    }
    per_query_timings = []

    started = time.perf_counter()

    for number, query in enumerate(queries, start=1):
        query_id = query["id"]
        text = query["text"]

        t0 = time.perf_counter()
        word_results = lexical_search(
            client,
            text,
            strategy="word",
            limit=candidate_limit,
            collection_name=lexical_collection,
        )
        word_ms = (time.perf_counter() - t0) * 1000
        timings["b1_word_search"].append(word_ms)

        t0 = time.perf_counter()
        code_results = lexical_search(
            client,
            text,
            strategy="code",
            limit=candidate_limit,
            collection_name=lexical_collection,
        )
        code_ms = (time.perf_counter() - t0) * 1000
        timings["b2_code_search"].append(code_ms)

        t0 = time.perf_counter()
        vector = embedder.encode([text], batch_size=1)[0]
        embedding_ms = (time.perf_counter() - t0) * 1000
        timings["query_embedding"].append(embedding_ms)

        t0 = time.perf_counter()
        dense_results = dense_retrieve(
            client,
            vector.tolist(),
            limit=candidate_limit,
            collection_name=dense_collection,
        )
        dense_search_ms = (time.perf_counter() - t0) * 1000
        timings["b3_dense_search"].append(dense_search_ms)

        t0 = time.perf_counter()
        hybrid_results = reciprocal_rank_fusion(
            code_results,
            dense_results,
            k=rrf_k,
            limit=candidate_limit,
        )
        fusion_ms = (time.perf_counter() - t0) * 1000
        timings["h1_fusion"].append(fusion_ms)

        request_costs = sequential_request_costs(
            word_ms=word_ms,
            code_ms=code_ms,
            embedding_ms=embedding_ms,
            dense_search_ms=dense_search_ms,
            fusion_ms=fusion_ms,
        )
        for name, duration in request_costs.items():
            request_timings[name].append(duration)

        per_query_timings.append(
            {
                "query_id": query_id,
                "stages_ms": {
                    "word_search": word_ms,
                    "code_search": code_ms,
                    "embedding": embedding_ms,
                    "dense_search": dense_search_ms,
                    "fusion": fusion_ms,
                },
                "estimated_requests_ms": request_costs,
            }
        )

        result_sets = {
            "b1_word": word_results,
            "b2_code": code_results,
            "b3_dense": dense_results,
            "h1_rrf": hybrid_results,
        }

        for strategy, results in result_sets.items():
            runs[strategy].append(
                {
                    "query_id": query_id,
                    "results": serialize_results(results),
                }
            )

        print(
            f"\rEvaluated {number:,}/{len(queries):,} queries",
            end="",
            flush=True,
        )

    print()

    output_dir.mkdir(parents=True)

    reports = {}

    for strategy, records in runs.items():
        run_path = output_dir / f"{strategy}.jsonl"
        write_jsonl(run_path, records)

        report = evaluate_run(dataset_root, run_path)
        reports[strategy] = report["metrics"]

        (output_dir / f"{strategy}_metrics.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    timing_report = {name: summarize_times(values) for name, values in timings.items()}
    request_timing_report = {
        name: summarize_times(values) for name, values in request_timings.items()
    }
    write_jsonl(output_dir / "request_timings.jsonl", per_query_timings)

    metadata = {
        "created_at": datetime.now(UTC).isoformat(),
        "dataset_revision": manifest["revision"],
        "corpus_sha256": manifest["sha256"]["corpus.jsonl"],
        "query_sha256": manifest["sha256"]["queries.jsonl"],
        "qrels_sha256": manifest["sha256"]["qrels.jsonl"],
        "model_revision": model_revision,
        "model_name": "jinaai/jina-embeddings-v2-base-code",
        "embedding_device": embedder.device,
        "embedding_dimension": embedder.dimension,
        "python_version": platform.python_version(),
        "candidate_limit": candidate_limit,
        "rrf_k": rrf_k,
        "rrf_weights": {"lexical": 1.0, "dense": 1.0},
        "query_count": len(queries),
        "timing_unit": "milliseconds",
        "timing_method": "sequential client-observed execution",
        "timings": timing_report,
        "request_timings": request_timing_report,
        "request_timing_method": "sum of sequential per-query stage durations",
        "request_timing_includes_model_loading": False,
        "total_execution_seconds": round(time.perf_counter() - started, 3),
        "lexical_collection": lexical_collection,
        "dense_collection": dense_collection,
        "dataset_path": str(dataset_root),
    }

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    summary = {
        "metrics": reports,
        "timings": timing_report,
        "request_timings": request_timing_report,
        "output_directory": str(output_dir),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--url", default="http://localhost:6333")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps"],
        default="auto",
    )
    parser.add_argument(
        "--lexical-collection",
        default=LEXICAL_COLLECTION,
    )
    parser.add_argument(
        "--dense-collection",
        default=DENSE_COLLECTION,
    )
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output directory already exists")

    # Validate data before loading the embedding model.
    verify_dataset(args.dataset)

    client = QdrantClient(url=args.url, timeout=60)
    embedder = JinaCodeEmbedder.load(
        device=args.device,
        revision=args.model_revision,
    )

    summary = execute_benchmark(
        client,
        embedder,
        args.dataset,
        args.output,
        model_revision=args.model_revision,
        candidate_limit=args.candidates,
        rrf_k=args.rrf_k,
        lexical_collection=args.lexical_collection,
        dense_collection=args.dense_collection,
    )

    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
