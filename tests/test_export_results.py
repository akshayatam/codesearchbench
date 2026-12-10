"""Regression tests for the publication exporter (no Qdrant or model needed)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def exporter():
    path = Path(__file__).resolve().parents[1] / "scripts" / "export_results.py"
    spec = importlib.util.spec_from_file_location("export_results", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_missing_source_artifact_fails_clearly(exporter, tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="Missing required artifact"):
        exporter.load_json(missing)


def test_storage_requires_four_named_collections(exporter, tmp_path):
    path = tmp_path / "storage-kib.txt"
    path.write_text(
        "51300 /qdrant/storage/collections/codesearchbench_lexical\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Storage collections differ"):
        exporter.parse_storage(path)


def test_paired_analysis_counts_and_is_deterministic(exporter, monkeypatch):
    monkeypatch.setattr(exporter, "BOOTSTRAP_REPETITIONS", 100)
    better = {"q1": 1.0, "q2": 0.0, "q3": 0.5}
    other = {"q1": 0.0, "q2": 1.0, "q3": 0.5}
    first = exporter.paired_analysis(better, other, seed=42)
    second = exporter.paired_analysis(better, other, seed=42)
    assert first == second
    assert first["difference_ndcg_at_10"] == 0.0
    assert first["improved_queries"] == 1
    assert first["worsened_queries"] == 1
    assert first["unchanged_queries"] == 1
    assert len(first["ci_95_percentile"]) == 2


def test_publication_contract(exporter, monkeypatch, tmp_path):
    """Export complete synthetic artifacts and check cross-condition controls."""
    monkeypatch.setattr(exporter, "BOOTSTRAP_REPETITIONS", 50)
    datasets = tmp_path / "datasets" / "processed"
    results = tmp_path / "results"
    output = tmp_path / "published"
    strategies = exporter.STRATEGIES
    query_rows = [{"id": f"c{i}", "text": f"query {i}"} for i in range(200)]
    qrel_rows = [{"query_id": f"c{i}", "document_id": f"q{i}"} for i in range(200)]
    metrics = {
        strategy: {metric: 1.0 for metric in exporter.METRICS}
        for strategy in strategies
    }

    for condition, dataset_name, run_name in (
        ("original", "coir-python-text-to-code-10k", "baseline-6b-001"),
        ("codeonly", "coir-python-codeonly-v2-10k", "codeonly-6c-002"),
    ):
        dataset = datasets / dataset_name
        write_jsonl(dataset / "corpus.jsonl", [{"id": "q0", "code": condition}])
        write_jsonl(dataset / "queries.jsonl", query_rows)
        write_jsonl(dataset / "qrels.jsonl", qrel_rows)
        run = results / "trials" / run_name
        write_json(run / "summary.json", {"metrics": metrics})
        metadata = {
            "corpus_sha256": exporter.file_sha256(dataset / "corpus.jsonl"),
            "query_sha256": exporter.file_sha256(dataset / "queries.jsonl"),
            "qrels_sha256": exporter.file_sha256(dataset / "qrels.jsonl"),
            "model_revision": "model-revision-test",
            "candidate_limit": 50,
            "rrf_k": 60,
        }
        if condition == "codeonly":
            metadata.update(
                lexical_collection="codesearchbench_lexical_codeonly",
                dense_collection="codesearchbench_dense_codeonly",
            )
        write_json(run / "metadata.json", metadata)
        for strategy in strategies:
            write_jsonl(
                run / f"{strategy}.jsonl",
                [
                    {
                        "query_id": f"c{i}",
                        "results": [{"source_id": f"q{i}", "rank": 1, "score": 1.0}],
                    }
                    for i in range(200)
                ],
            )
        write_json(
            results
            / "performance"
            / "latency"
            / f"{condition}-e2e-001"
            / "summary.json",
            {
                "metrics": metrics,
                "request_timings": {
                    "word_bm25": {"p50_ms": 3.0, "p95_ms": 4.0},
                    "dense": {"p50_ms": 27.0, "p95_ms": 40.0},
                },
            },
        )

    write_json(
        results / "trials" / "fusion-sweep-6c-001" / "summary.json",
        {
            "exploratory": True,
            "rrf_k": 60,
            "results": {"rrf_lexical_1.00": {"ndcg@10": 1.0}},
        },
    )
    names = (
        "codesearchbench_lexical",
        "codesearchbench_dense",
        "codesearchbench_lexical_codeonly",
        "codesearchbench_dense_codeonly",
    )
    write_json(
        results / "performance" / "index-inventory.json",
        [
            {"collection": name, "points_count": 10_000, "status": "green"}
            for name in names
        ],
    )
    storage = results / "performance" / "storage-kib.txt"
    storage.write_text(
        "".join(f"1000 /qdrant/storage/collections/{name}\n" for name in names),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_results.py",
            "--results",
            str(results),
            "--datasets",
            str(datasets),
            "--output",
            str(output),
        ],
    )
    exporter.main()

    quality = json.loads((output / "quality-summary.json").read_text())
    provenance = json.loads((output / "experiment-provenance.json").read_text())
    sweep = json.loads((output / "fusion-sweep-summary.json").read_text())
    paired = json.loads((output / "paired-analysis.json").read_text())

    assert quality["query_count"] == 200
    assert set(quality["results"]) == {"original", "codeonly"}
    assert all(
        set(condition) == set(strategies) for condition in quality["results"].values()
    )
    original_hash = provenance["conditions"]["original"]["metadata"]
    codeonly_hash = provenance["conditions"]["codeonly"]["metadata"]
    assert original_hash["query_sha256"] == codeonly_hash["query_sha256"]
    assert original_hash["qrels_sha256"] == codeonly_hash["qrels_sha256"]
    assert original_hash["corpus_sha256"] != codeonly_hash["corpus_sha256"]
    assert sweep["exploratory"] is True
    assert paired["bootstrap_repetitions"] == 50

    # An absent benchmark source must not silently export partial results.
    (results / "trials" / "baseline-6b-001" / "metadata.json").unlink()
    with pytest.raises(FileNotFoundError, match="Missing required artifact"):
        exporter.main()
