"""Evaluate saved retrieval rankings against dataset judgments."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from codesearchbench.data.records import DEFAULT_DATASET
from codesearchbench.evaluation.metrics import (
    aggregate,
    evaluate_query,
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate_run(
    dataset_root: Path,
    run_path: Path,
) -> dict:
    """Validate and score a complete saved retrieval run."""
    queries = read_jsonl(dataset_root / "queries.jsonl")
    qrels = read_jsonl(dataset_root / "qrels.jsonl")
    corpus = read_jsonl(dataset_root / "corpus.jsonl")
    run = read_jsonl(run_path)

    query_ids = {row["id"] for row in queries}
    document_ids = {row["id"] for row in corpus}

    if len(query_ids) != len(queries):
        raise ValueError("Duplicate query IDs")

    if len(document_ids) != len(corpus):
        raise ValueError("Duplicate corpus IDs")

    relevance = defaultdict(dict)

    for row in qrels:
        query_id = row["query_id"]
        document_id = row["document_id"]

        if query_id not in query_ids:
            raise ValueError(f"Unknown qrel query: {query_id}")

        if document_id not in document_ids:
            raise ValueError(f"Unknown qrel document: {document_id}")

        if document_id in relevance[query_id]:
            raise ValueError("Duplicate relevance judgment")

        relevance[query_id][document_id] = row["score"]

    if set(relevance) != query_ids:
        raise ValueError("Some queries lack relevance judgments")

    rankings = {}

    for row in run:
        query_id = row["query_id"]

        if query_id not in query_ids:
            raise ValueError(f"Unknown run query: {query_id}")

        if query_id in rankings:
            raise ValueError(f"Duplicate run query: {query_id}")

        results = row["results"]

        if not isinstance(results, list):
            raise TypeError("Results must be a list")

        ranked_ids = []

        for rank, result in enumerate(results, start=1):
            if result["rank"] != rank:
                raise ValueError("Nonsequential result ranks")

            source_id = result["source_id"]

            if source_id not in document_ids:
                raise ValueError(f"Unknown document: {source_id}")

            score = result["score"]
            if not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError("Invalid retrieval score")

            ranked_ids.append(source_id)

        rankings[query_id] = ranked_ids

    if set(rankings) != query_ids:
        raise ValueError("Run must contain exactly the evaluation queries")

    per_query = {
        query_id: evaluate_query(
            relevance[query_id],
            rankings[query_id],
        )
        for query_id in sorted(query_ids)
    }

    return {
        "query_count": len(query_ids),
        "metrics": aggregate(per_query),
        "per_query": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = evaluate_run(args.dataset, args.run)

    rendered = json.dumps(report, indent=2, sort_keys=True)

    if args.output:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        args.output.write_text(
            rendered + "\n",
            encoding="utf-8",
        )

    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
