"""Tests for deterministic dataset ingestion."""

import pytest

from codesearchbench.data.ingest import (
    build_subset,
    invert_qrels,
    normalize_document,
)


def make_fixture():
    corpus = {
        f"c{i}": {"id": f"c{i}", "code": f"def function_{i}(): pass"} for i in range(20)
    }
    queries = {f"q{i}": {"id": f"q{i}", "text": f"Find function {i}"} for i in range(5)}
    qrels = [
        {
            "query-id": f"q{i}",
            "corpus-id": f"c{i}",
            "score": 1,
        }
        for i in range(5)
    ]
    return corpus, queries, qrels


def test_deterministic_sampling():
    corpus, queries, qrels = make_fixture()

    first = build_subset(
        corpus,
        queries,
        qrels,
        corpus_size=10,
        query_count=3,
        seed=42,
    )
    second = build_subset(
        corpus,
        queries,
        qrels,
        corpus_size=10,
        query_count=3,
        seed=42,
    )

    assert first == second


def test_relevant_documents_are_retained():
    corpus, queries, qrels = make_fixture()

    documents, selected_queries, selected_qrels = build_subset(
        corpus,
        queries,
        qrels,
        corpus_size=10,
        query_count=3,
        seed=42,
    )

    document_ids = {item["id"] for item in documents}
    query_ids = {item["id"] for item in selected_queries}

    assert len(documents) == 10
    assert len(selected_queries) == 3

    for relation in selected_qrels:
        assert relation["document_id"] in document_ids
        assert relation["query_id"] in query_ids


def test_missing_relevant_document_fails():
    corpus, queries, qrels = make_fixture()
    del corpus["c0"]

    with pytest.raises(ValueError, match="Missing document"):
        build_subset(
            corpus,
            queries,
            qrels,
            corpus_size=10,
            query_count=3,
            seed=42,
        )


def test_empty_code_is_rejected():
    with pytest.raises(ValueError, match="Empty code"):
        normalize_document(
            {
                "_id": "c1",
                "text": "",
                "language": "python",
            }
        )


def test_invalid_corpus_size_fails():
    corpus, queries, qrels = make_fixture()

    with pytest.raises(ValueError, match="Corpus and query"):
        build_subset(
            corpus,
            queries,
            qrels,
            corpus_size=0,
            query_count=3,
            seed=42,
        )


def test_missing_language_metadata_is_accepted():
    record = normalize_document(
        {
            "_id": "c0",
            "text": "def hello(): return 'world'",
            "language": "",
            "partition": "train",
        }
    )

    assert record["language"] == "python"
    assert record["source_language"] == ""


def test_incorrect_language_is_rejected():
    with pytest.raises(ValueError, match="Unexpected language"):
        normalize_document(
            {
                "_id": "c1",
                "text": "function hello() {}",
                "language": "javascript",
            }
        )


def test_qrels_inversion():
    original = [
        {
            "query-id": "q265840",
            "corpus-id": "c265713",
            "score": 1,
        }
    ]

    inverted = invert_qrels(original)

    assert inverted == [
        {
            "query-id": "c265713",
            "corpus-id": "q265840",
            "score": 1,
        }
    ]


def test_reversed_qrels_preserve_relevance_scores():
    original = [
        {
            "query-id": "q1",
            "corpus-id": "c1",
            "score": 1,
        },
        {
            "query-id": "q2",
            "corpus-id": "c2",
            "score": 2,
        },
    ]

    inverted = invert_qrels(original)

    assert len(inverted) == len(original)
    assert [item["score"] for item in inverted] == [1, 2]


def test_reverse_direction_sampling():
    # Source code originally lives in the query configuration.
    code_documents = {
        "q1": {"id": "q1", "code": "def connect(): pass"},
        "q2": {"id": "q2", "code": "def disconnect(): pass"},
        "q3": {"id": "q3", "code": "def retry(): pass"},
    }

    # Documentation originally lives in the corpus configuration.
    descriptions = {
        "c1": {"id": "c1", "text": "Connect to a server"},
        "c2": {"id": "c2", "text": "Disconnect from a server"},
    }

    original_qrels = [
        {"query-id": "q1", "corpus-id": "c1", "score": 1},
        {"query-id": "q2", "corpus-id": "c2", "score": 1},
    ]

    documents, queries, qrels = build_subset(
        code_documents,
        descriptions,
        invert_qrels(original_qrels),
        corpus_size=3,
        query_count=2,
        seed=42,
    )

    document_ids = {item["id"] for item in documents}
    query_ids = {item["id"] for item in queries}

    assert document_ids == {"q1", "q2", "q3"}
    assert query_ids == {"c1", "c2"}

    assert {(item["query_id"], item["document_id"]) for item in qrels} == {
        ("c1", "q1"),
        ("c2", "q2"),
    }
