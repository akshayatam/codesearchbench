"""Read and validate processed benchmark artifacts."""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

DEFAULT_DATASET = Path("datasets/processed/coir-python-text-to-code-10k")


def load_manifest(root: Path) -> dict:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def verify_corpus(root: Path) -> dict:
    """Verify artifact integrity before indexing."""
    manifest = load_manifest(root)

    if manifest.get("retrieval_direction") != "text_to_code":
        raise ValueError("Expected a text-to-code benchmark")

    path = root / "corpus.jsonl"
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = manifest["sha256"]["corpus.jsonl"]

    if actual != expected:
        raise ValueError("Corpus SHA-256 mismatch")

    return manifest


def iter_documents(root: Path) -> Iterator[dict]:
    """Stream validated code records from JSONL."""
    seen: set[str] = set()

    with (root / "corpus.jsonl").open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = json.loads(line)
            source_id = record.get("id")
            code = record.get("code")

            if not isinstance(source_id, str) or not source_id:
                raise ValueError(f"Invalid ID at line {line_number}")

            if source_id in seen:
                raise ValueError(f"Duplicate ID: {source_id}")

            if not isinstance(code, str) or not code.strip():
                raise ValueError(f"Empty code for {source_id}")

            seen.add(source_id)
            yield record
