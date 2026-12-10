"""Explore RRF weights using cached CodeSearchBench retrieval rankings."""

import json
import math
from collections import defaultdict
from pathlib import Path

RUN = Path("results/trials/codeonly-6c-002")
DATASET = Path("datasets/processed/coir-python-codeonly-v2-10k")
OUTPUT = Path("results/trials/fusion-sweep-6c-001")

K = 60
CUTOFF = 10
WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def load_rankings(strategy):
    rows = read_jsonl(RUN / f"{strategy}.jsonl")
    rankings = {}

    for row in rows:
        qid = row["query_id"]
        assert qid not in rankings
        rankings[qid] = [
            (result["source_id"], result["rank"]) for result in row["results"]
        ]

        ids = [source_id for source_id, _ in rankings[qid]]
        ranks = [rank for _, rank in rankings[qid]]

        assert len(ids) == len(set(ids))
        assert ranks == list(range(1, len(ranks) + 1))
        assert len(ranks) <= 50

    return rankings


def fuse(lexical, dense, lexical_weight):
    scores = defaultdict(float)

    for source_id, rank in lexical:
        scores[source_id] += lexical_weight / (K + rank)

    for source_id, rank in dense:
        scores[source_id] += 1.0 / (K + rank)

    return sorted(
        scores,
        key=lambda source_id: (-scores[source_id], source_id),
    )


def ndcg_at_10(ranking, relevant_id):
    try:
        rank = ranking.index(relevant_id) + 1
    except ValueError:
        return 0.0

    return 1 / math.log2(rank + 1) if rank <= CUTOFF else 0.0


def query_metrics(ranking, relevant_id):
    try:
        rank = ranking.index(relevant_id) + 1
    except ValueError:
        rank = None

    found = rank is not None and rank <= CUTOFF

    return {
        "ndcg@10": ndcg_at_10(ranking, relevant_id),
        "mrr@10": 1 / rank if found else 0.0,
        "recall@10": float(found),
        "hit@1": float(rank == 1),
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    lexical = load_rankings("b2_code")
    dense = load_rankings("b3_dense")
    original_hybrid = load_rankings("h1_rrf")

    relevant = {
        row["query_id"]: row["document_id"]
        for row in read_jsonl(DATASET / "qrels.jsonl")
    }

    qids = sorted(relevant)

    assert len(qids) == 200
    assert set(qids) == set(lexical) == set(dense) == set(original_hybrid)

    summary = {}
    details = []

    for weight in WEIGHTS:
        name = f"rrf_lexical_{weight:.2f}"
        all_metrics = []
        per_query = []

        for qid in qids:
            ranking = fuse(lexical[qid], dense[qid], weight)

            if weight == 1.0:
                expected = [source_id for source_id, _ in original_hybrid[qid]]
                assert ranking[: len(expected)] == expected, (
                    f"H1 parity failed for {qid}"
                )

            if weight == 0.0:
                expected = [source_id for source_id, _ in dense[qid]]
                assert ranking[:CUTOFF] == expected[:CUTOFF], (
                    f"Dense parity failed for {qid}"
                )

            metrics = query_metrics(ranking, relevant[qid])
            all_metrics.append(metrics)

            per_query.append(
                {
                    "query_id": qid,
                    "lexical_weight": weight,
                    "relevant_id": relevant[qid],
                    "metrics": metrics,
                    "top10": ranking[:CUTOFF],
                }
            )

        summary[name] = {
            metric: sum(row[metric] for row in all_metrics) / len(qids)
            for metric in ("ndcg@10", "mrr@10", "recall@10", "hit@1")
        }

        details.extend(per_query)

    # Check the saved baseline's published aggregate.
    assert abs(summary["rrf_lexical_1.00"]["ndcg@10"] - 0.8354331168791744) < 1e-10

    assert abs(summary["rrf_lexical_0.00"]["ndcg@10"] - 0.8740863162030815) < 1e-10

    (OUTPUT / "summary.json").write_text(
        json.dumps(
            {
                "source_run": str(RUN),
                "dataset": str(DATASET),
                "exploratory": True,
                "rrf_k": K,
                "dense_weight": 1.0,
                "results": summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with (OUTPUT / "per_query.jsonl").open("w", encoding="utf-8") as handle:
        for row in details:
            handle.write(json.dumps(row) + "\n")

    print("Baseline parity checks passed.")
    print(
        f"{'Lexical weight':<16} {'nDCG@10':>10} {'MRR@10':>10} "
        f"{'Recall@10':>12} {'Hit@1':>10}"
    )

    for weight in WEIGHTS:
        result = summary[f"rrf_lexical_{weight:.2f}"]
        print(
            f"{weight:<16.2f} "
            f"{result['ndcg@10']:>10.4f} "
            f"{result['mrr@10']:>10.4f} "
            f"{result['recall@10']:>12.4f} "
            f"{result['hit@1']:>10.4f}"
        )

    print(f"\nResults saved to {OUTPUT}")


if __name__ == "__main__":
    main()
