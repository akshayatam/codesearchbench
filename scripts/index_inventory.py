"""Inspect existing Qdrant collection configurations and counts."""

import json
from pathlib import Path

from qdrant_client import QdrantClient

COLLECTIONS = (
    "codesearchbench_lexical",
    "codesearchbench_dense",
    "codesearchbench_lexical_codeonly",
    "codesearchbench_dense_codeonly",
)

OUTPUT = Path("results/performance/index-inventory.json")


def main() -> None:
    client = QdrantClient(url="http://localhost:6333")
    records = []

    for name in COLLECTIONS:
        info = client.get_collection(name)

        record = {
            "collection": name,
            "status": info.status.value,
            "points_count": info.points_count,
            "indexed_vectors_count": info.indexed_vectors_count,
            "segments_count": info.segments_count,
            "config": info.config.model_dump(mode="json"),
            "payload_schema": {
                key: value.model_dump(mode="json")
                for key, value in (info.payload_schema or {}).items()
            },
        }

        records.append(record)

        print(
            f"{name:<40} "
            f"points={info.points_count:<8} "
            f"segments={info.segments_count:<5} "
            f"status={info.status.value}"
        )

        assert info.points_count == 10_000
        assert info.status.value == "green"

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(records, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved inventory to {OUTPUT}")


if __name__ == "__main__":
    main()
