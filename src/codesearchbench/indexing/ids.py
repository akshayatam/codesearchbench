"""Stable Qdrant IDs derived from source dataset IDs."""

from uuid import NAMESPACE_URL, uuid5

DATASET_NAMESPACE = "codesearchbench:coir-codesearchnet:python"


def point_id(source_id: str) -> str:
    """Convert a source ID into a deterministic UUID."""
    if not source_id:
        raise ValueError("Source ID cannot be empty")

    return str(uuid5(NAMESPACE_URL, f"{DATASET_NAMESPACE}:{source_id}"))
