"""Build a reproducible, reduced CoIR CodeSearchNet benchmark."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from datasets import load_dataset

DATASET = "CoIR-Retrieval/CodeSearchNet"
DEFAULT_OUTPUT = Path("datasets/processed/coir-python-text-to-code-10k")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()

    with path.open("wb") as handle:
        for record in records:
            line = (
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")

            handle.write(line)
            digest.update(line)

    return digest.hexdigest()


def normalize_document(row: dict[str, Any]) -> dict[str, Any]:
    document_id = row["_id"]
    code = row["text"]

    if not isinstance(document_id, str) or not document_id:
        raise ValueError("Invalid document ID")

    if not isinstance(code, str) or not code.strip():
        raise ValueError(f"Empty code for {document_id}")

    source_language = row.get("language")

    if source_language is not None and not isinstance(source_language, str):
        raise ValueError(f"Invalid language type for {document_id}")

    if (
        isinstance(source_language, str)
        and source_language.strip()
        and source_language.strip().lower() != "python"
    ):
        raise ValueError(f"Unexpected language for {document_id}: {source_language!r}")

    return {
        "id": document_id,
        "code": code,
        "title": row.get("title") or "",
        "language": "python",
        "source_language": source_language,
        "partition": row.get("partition") or "",
        "meta_information": row.get("meta_information") or {},
    }


def normalize_query(row: dict[str, Any]) -> dict[str, Any]:
    query_id = row["_id"]
    text = row["text"]

    if not isinstance(query_id, str) or not query_id:
        raise ValueError("Invalid query ID")

    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Empty query for {query_id}")

    return {
        "id": query_id,
        "text": text,
        "partition": row.get("partition") or "",
    }


def index_unique(
    rows: Any,
    normalizer: Any,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}

    for row in rows:
        record = normalizer(row)
        record_id = record["id"]

        if record_id in indexed:
            raise ValueError(f"Duplicate ID: {record_id}")

        indexed[record_id] = record

    return indexed


def invert_qrels(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reverse CodeSearchNet code-to-text relevance judgments."""
    inverted = []

    for row in rows:
        inverted.append(
            {
                "query-id": row["corpus-id"],
                "corpus-id": row["query-id"],
                "score": row["score"],
            }
        )

    return inverted


def build_subset(
    corpus: dict[str, dict[str, Any]],
    queries: dict[str, dict[str, Any]],
    qrels: list[dict[str, Any]],
    *,
    corpus_size: int,
    query_count: int,
    seed: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    if corpus_size <= 0 or query_count <= 0:
        raise ValueError("Corpus and query sizes must be positive")

    if corpus_size > len(corpus):
        raise ValueError("Requested corpus exceeds available documents")

    relations: dict[str, dict[str, int]] = {}

    for row in qrels:
        query_id = row["query-id"]
        document_id = row["corpus-id"]
        score = row["score"]

        if query_id not in queries:
            raise ValueError(f"Missing query: {query_id}")

        if document_id not in corpus:
            raise ValueError(f"Missing document: {document_id}")

        if not isinstance(score, int) or score <= 0:
            raise ValueError("Expected positive relevance score")

        targets = relations.setdefault(query_id, {})

        if document_id in targets:
            raise ValueError("Duplicate relevance judgment")

        targets[document_id] = score

    eligible = sorted(relations)

    if query_count > len(eligible):
        raise ValueError("Not enough eligible queries")

    rng = random.Random(seed)

    selected_query_ids = sorted(rng.sample(eligible, query_count))

    relevant_ids = {
        document_id
        for query_id in selected_query_ids
        for document_id in relations[query_id]
    }

    if len(relevant_ids) > corpus_size:
        raise ValueError("Required relevant documents exceed corpus size")

    available_ids = sorted(set(corpus) - relevant_ids)
    distractor_count = corpus_size - len(relevant_ids)

    distractor_ids = rng.sample(
        available_ids,
        distractor_count,
    )

    selected_document_ids = sorted(relevant_ids | set(distractor_ids))

    selected_corpus = [corpus[document_id] for document_id in selected_document_ids]

    selected_queries = [queries[query_id] for query_id in selected_query_ids]

    selected_qrels = sorted(
        [
            {
                "query_id": query_id,
                "document_id": document_id,
                "score": score,
            }
            for query_id in selected_query_ids
            for document_id, score in relations[query_id].items()
        ],
        key=lambda row: (
            row["query_id"],
            row["document_id"],
        ),
    )

    return selected_corpus, selected_queries, selected_qrels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-size", type=int, default=10000)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty")

    revision = (
        HfApi()
        .dataset_info(
            DATASET,
            revision=args.revision,
        )
        .sha
    )

    if not revision:
        raise RuntimeError("Could not resolve dataset revision")

    print(f"Dataset revision: {revision}")

    corpus_raw = load_dataset(
        DATASET,
        "python-corpus",
        split="corpus",
        revision=revision,
    )
    queries_raw = load_dataset(
        DATASET,
        "python-queries",
        split="queries",
        revision=revision,
    )
    qrels_raw = load_dataset(
        DATASET,
        "python-qrels",
        split="test",
        revision=revision,
    )

    # CoIR CodeSearchNet contains documentation in python-corpus
    # and source code in python-queries.
    # Reverse their roles for natural-language-to-code retrieval.
    corpus = index_unique(
        queries_raw,
        normalize_document,
    )
    queries = index_unique(
        corpus_raw,
        normalize_query,
    )

    reversed_qrels = invert_qrels(list(qrels_raw))

    documents, selected_queries, qrels = build_subset(
        corpus,
        queries,
        reversed_qrels,
        corpus_size=args.corpus_size,
        query_count=args.queries,
        seed=args.seed,
    )

    args.output.mkdir(parents=True, exist_ok=True)

    hashes = {
        "corpus.jsonl": write_jsonl(
            args.output / "corpus.jsonl",
            documents,
        ),
        "queries.jsonl": write_jsonl(
            args.output / "queries.jsonl",
            selected_queries,
        ),
        "qrels.jsonl": write_jsonl(
            args.output / "qrels.jsonl",
            qrels,
        ),
    }

    manifest = {
        "source": DATASET,
        "revision": revision,
        "language": "python",
        "qrels_split": "test",
        "seed": args.seed,
        "corpus_count": len(documents),
        "query_count": len(selected_queries),
        "qrel_count": len(qrels),
        "sha256": hashes,
        "benchmark_type": "reduced_corpus",
        "retrieval_direction": "text_to_code",
        "source_query_config": "python-corpus",
        "source_document_config": "python-queries",
        "qrels_inverted": True,
    }

    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
