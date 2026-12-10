"""Create a documentation-stripped CodeSearchBench corpus."""

import argparse
import hashlib
import json
import shutil
import tokenize
from collections import Counter
from pathlib import Path

from codesearchbench.data.code_only import transform_code
from codesearchbench.data.records import DEFAULT_DATASET


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def build(source: Path, destination: Path) -> dict:
    if destination.exists():
        raise FileExistsError(destination)

    original_manifest = json.loads(
        (source / "manifest.json").read_text(encoding="utf-8")
    )

    for filename in ("corpus.jsonl", "queries.jsonl", "qrels.jsonl"):
        expected = original_manifest["sha256"][filename]

        if sha256(source / filename) != expected:
            raise ValueError(f"Source checksum mismatch: {filename}")

    destination.mkdir(parents=True)

    for filename in ("queries.jsonl", "qrels.jsonl"):
        shutil.copyfile(
            source / filename,
            destination / filename,
        )

    counts = Counter()
    issues = []
    seen_ids = set()

    with (
        (source / "corpus.jsonl").open(encoding="utf-8") as incoming,
        (destination / "corpus.jsonl").open("w", encoding="utf-8") as outgoing,
    ):
        for line_number, line in enumerate(incoming, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            source_id = record["id"]

            if source_id in seen_ids:
                raise ValueError(f"Duplicate ID: {source_id}")

            seen_ids.add(source_id)
            original_code = record["code"]

            try:
                result = transform_code(original_code)
            except (
                SyntaxError,
                ValueError,
                tokenize.TokenError,
                IndentationError,
            ) as exc:
                # A transformation failure is visible in the
                # report. Never silently discard a document.
                counts["failed"] += 1
                issues.append(
                    {
                        "source_id": source_id,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                result_code = original_code
            else:
                counts[result.status] += 1
                counts["docstrings_removed"] += result.docstrings_removed
                counts["comments_removed"] += result.comments_removed

                result_code = result.code

                if result.status != "transformed":
                    issues.append(
                        {
                            "source_id": source_id,
                            "status": result.status,
                            "error": result.error,
                        }
                    )

            record["code"] = result_code

            outgoing.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )

            if line_number % 1000 == 0:
                print(f"Processed {line_number:,} documents")

    if len(seen_ids) != original_manifest["corpus_count"]:
        raise ValueError("Corpus count differs from source manifest")

    report = {
        "source_corpus": str(source),
        "document_count": len(seen_ids),
        "counts": dict(counts),
        "issues": issues,
    }

    (destination / "transformation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest = dict(original_manifest)
    manifest["sha256"] = {
        filename: sha256(destination / filename)
        for filename in (
            "corpus.jsonl",
            "queries.jsonl",
            "qrels.jsonl",
        )
    }
    manifest["transformation"] = {
        "name": "code_only_v1",
        "method": "AST docstring replacement and tokenize comments",
        "source_manifest_sha256": sha256(source / "manifest.json"),
        "transformed_documents": counts["transformed"],
        "unparsed_documents": counts["unparsed"],
        "failed_documents": counts["failed"],
        "docstrings_removed": counts["docstrings_removed"],
        "comments_removed": counts["comments_removed"],
    }

    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = build(args.source, args.output)

    print(
        json.dumps(
            {
                "document_count": report["document_count"],
                "counts": report["counts"],
                "issue_count": len(report["issues"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
