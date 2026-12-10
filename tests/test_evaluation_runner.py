"""Tests for evaluating saved retrieval runs."""

import json

import pytest

from codesearchbench.evaluation.runner import evaluate_run


def write_jsonl(path, records):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in records),
        encoding="utf-8",
    )


def make_dataset(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()

    write_jsonl(
        root / "corpus.jsonl",
        [
            {"id": "d1", "code": "def a(): pass"},
            {"id": "d2", "code": "def b(): pass"},
        ],
    )
    write_jsonl(
        root / "queries.jsonl",
        [
            {"id": "q1", "text": "Find a"},
            {"id": "q2", "text": "Find b"},
        ],
    )
    write_jsonl(
        root / "qrels.jsonl",
        [
            {"query_id": "q1", "document_id": "d1", "score": 1},
            {"query_id": "q2", "document_id": "d2", "score": 1},
        ],
    )
    return root


def test_evaluate_complete_run(tmp_path):
    root = make_dataset(tmp_path)
    run_path = tmp_path / "run.jsonl"

    write_jsonl(
        run_path,
        [
            {
                "query_id": "q1",
                "results": [{"source_id": "d1", "rank": 1, "score": 2.5}],
            },
            {
                "query_id": "q2",
                "results": [],
            },
        ],
    )

    report = evaluate_run(root, run_path)

    assert report["query_count"] == 2
    assert report["metrics"]["recall@10"] == 0.5
    assert report["metrics"]["mrr@10"] == 0.5
    assert report["metrics"]["ndcg@10"] == 0.5


def test_missing_query_is_rejected(tmp_path):
    root = make_dataset(tmp_path)
    run_path = tmp_path / "incomplete.jsonl"

    write_jsonl(
        run_path,
        [{"query_id": "q1", "results": []}],
    )

    with pytest.raises(ValueError, match="exactly"):
        evaluate_run(root, run_path)


def test_unknown_document_is_rejected(tmp_path):
    root = make_dataset(tmp_path)
    run_path = tmp_path / "invalid.jsonl"

    write_jsonl(
        run_path,
        [
            {
                "query_id": "q1",
                "results": [{"source_id": "missing", "rank": 1, "score": 1.0}],
            },
            {"query_id": "q2", "results": []},
        ],
    )

    with pytest.raises(ValueError, match="Unknown document"):
        evaluate_run(root, run_path)


def test_non_list_results_rejected(tmp_path):
    root = make_dataset(tmp_path)
    run_path = tmp_path / "invalid_type.jsonl"

    write_jsonl(
        run_path,
        [
            {"query_id": "q1", "results": "not a list"},
            {"query_id": "q2", "results": []},
        ],
    )

    with pytest.raises(TypeError, match="Results must be a list"):
        evaluate_run(root, run_path)
