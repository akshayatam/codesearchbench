"""Export compact, validated CodeSearchBench publication artifacts.

Run from the repository root after producing the baseline, code-only, and
exploratory fusion-sweep trials. Original trial directories remain untouched.
"""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

STRATEGIES = ("b1_word", "b2_code", "b3_dense", "h1_rrf")
METRICS = ("ndcg@10", "mrr@10", "recall@10", "hit@1")
BOOTSTRAP_REPETITIONS = 10_000
BOOTSTRAP_SEED = 42
REQUIRED_PROVENANCE = (
    "corpus_sha256",
    "query_sha256",
    "qrels_sha256",
    "model_revision",
    "candidate_limit",
    "rrf_k",
)


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_metrics(metrics: dict, label: str) -> None:
    if set(metrics) != set(STRATEGIES):
        raise ValueError(f"{label}: expected strategies {STRATEGIES}")
    for strategy in STRATEGIES:
        for metric in METRICS:
            value = metrics[strategy].get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{label}/{strategy}: missing or invalid {metric}")
            if not 0 <= value <= 1:
                raise ValueError(f"{label}/{strategy}: {metric} outside [0,1]")


def validate_manifest(dataset_dir: Path, metadata: dict) -> None:
    for filename, metadata_key in (
        ("corpus.jsonl", "corpus_sha256"),
        ("queries.jsonl", "query_sha256"),
        ("qrels.jsonl", "qrels_sha256"),
    ):
        expected = metadata.get(metadata_key)
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"Invalid {metadata_key} in benchmark metadata")
        actual = file_sha256(dataset_dir / filename)
        if expected != actual:
            raise ValueError(f"SHA-256 mismatch: {dataset_dir / filename}")


def relevance_map(path: Path) -> dict[str, str]:
    relevance = {}
    for row in read_jsonl(path):
        qid = row["query_id"]
        if qid in relevance:
            raise ValueError(f"Duplicate relevance query: {qid}")
        relevance[qid] = row["document_id"]
    return relevance


def ndcg_per_query(run_file: Path, relevance: dict[str, str]) -> dict[str, float]:
    scores = {}
    for row in read_jsonl(run_file):
        qid = row["query_id"]
        if qid not in relevance or qid in scores:
            raise ValueError(f"Invalid or duplicate query ID in {run_file}: {qid}")
        ranks = [
            result["rank"]
            for result in row["results"]
            if result["source_id"] == relevance[qid]
        ]
        if len(ranks) > 1:
            raise ValueError(f"Duplicate relevant document in {run_file}: {qid}")
        rank = ranks[0] if ranks else None
        scores[qid] = (
            1 / math.log2(rank + 1) if rank is not None and rank <= 10 else 0.0
        )
    if scores.keys() != relevance.keys():
        raise ValueError(f"Incomplete queries in {run_file}")
    return scores


def paired_analysis(
    better: dict[str, float], other: dict[str, float], *, seed: int
) -> dict:
    if better.keys() != other.keys():
        raise ValueError("Paired strategies have different query IDs")
    diffs = [better[qid] - other[qid] for qid in sorted(better)]
    rng = random.Random(seed)
    n = len(diffs)
    samples = sorted(
        sum(rng.choices(diffs, k=n)) / n for _ in range(BOOTSTRAP_REPETITIONS)
    )
    return {
        "difference_ndcg_at_10": sum(diffs) / n,
        "ci_95_percentile": [
            samples[int(0.025 * len(samples))],
            samples[int(0.975 * len(samples))],
        ],
        "improved_queries": sum(value > 0 for value in diffs),
        "worsened_queries": sum(value < 0 for value in diffs),
        "unchanged_queries": sum(value == 0 for value in diffs),
    }


def parse_storage(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing storage measurement: {path}")
    storage = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed du line: {line}")
        kib_str, collection_path = parts
        name = Path(collection_path).name
        if name in storage:
            raise ValueError(f"Duplicate storage measurement: {name}")
        kib = int(kib_str)
        if kib <= 0:
            raise ValueError(f"Nonpositive storage measurement: {name}")
        storage[name] = {"allocated_kib": kib, "allocated_mib": kib / 1024}
    expected = {
        "codesearchbench_lexical",
        "codesearchbench_dense",
        "codesearchbench_lexical_codeonly",
        "codesearchbench_dense_codeonly",
    }
    if storage.keys() != expected:
        raise ValueError(f"Storage collections differ: {set(storage) ^ expected}")
    return storage


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets/processed"))
    parser.add_argument("--output", type=Path, default=Path("results/published"))
    args = parser.parse_args()

    baseline = args.results / "trials/baseline-6b-001"
    codeonly = args.results / "trials/codeonly-6c-002"
    sweep = args.results / "trials/fusion-sweep-6c-001"
    original_dataset = args.datasets / "coir-python-text-to-code-10k"
    codeonly_dataset = args.datasets / "coir-python-codeonly-v2-10k"

    runs = {}
    for name, root, dataset in (
        ("original", baseline, original_dataset),
        ("codeonly", codeonly, codeonly_dataset),
    ):
        summary = load_json(root / "summary.json")
        metadata = load_json(root / "metadata.json")
        for key in REQUIRED_PROVENANCE:
            if key not in metadata:
                raise ValueError(f"{root}/metadata.json is missing {key}")
        validate_manifest(dataset, metadata)
        check_metrics(summary["metrics"], name)
        runs[name] = {
            "root": root,
            "dataset": dataset,
            "summary": summary,
            "metadata": metadata,
        }

    original_meta = runs["original"]["metadata"]
    codeonly_meta = runs["codeonly"]["metadata"]
    for key in (
        "query_sha256",
        "qrels_sha256",
        "model_revision",
        "candidate_limit",
        "rrf_k",
    ):
        if original_meta[key] != codeonly_meta[key]:
            raise ValueError(f"Experiment control mismatch: {key}")
    if original_meta["corpus_sha256"] == codeonly_meta["corpus_sha256"]:
        raise ValueError("Original and code-only corpus hashes are identical")

    if codeonly_meta.get("lexical_collection") != "codesearchbench_lexical_codeonly":
        raise ValueError("Code-only lexical collection provenance mismatch")
    if codeonly_meta.get("dense_collection") != "codesearchbench_dense_codeonly":
        raise ValueError("Code-only dense collection provenance mismatch")

    original_relevance = relevance_map(original_dataset / "qrels.jsonl")
    codeonly_relevance = relevance_map(codeonly_dataset / "qrels.jsonl")
    if original_relevance != codeonly_relevance or len(codeonly_relevance) != 200:
        raise ValueError(
            "Relevance labels differ between conditions or query count is not 200"
        )

    quality = {
        "benchmark": "CodeSearchBench reversed CoIR CodeSearchNet Python text-to-code",
        "query_count": len(codeonly_relevance),
        "results": {name: entry["summary"]["metrics"] for name, entry in runs.items()},
        "note": "This is a custom inverted CoIR benchmark, not an official leaderboard result.",
    }
    scores = {
        strategy: ndcg_per_query(codeonly / f"{strategy}.jsonl", codeonly_relevance)
        for strategy in STRATEGIES
    }
    analysis = {
        "metric": "nDCG@10",
        "resampling_unit": "query ID",
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "seed": BOOTSTRAP_SEED,
        "comparisons": {
            "code_bm25_minus_word_bm25": paired_analysis(
                scores["b2_code"], scores["b1_word"], seed=BOOTSTRAP_SEED
            ),
            "dense_minus_equal_weight_rrf": paired_analysis(
                scores["b3_dense"], scores["h1_rrf"], seed=BOOTSTRAP_SEED
            ),
        },
        "caution": "Intervals assume query-level resampling; no independent held-out evaluation.",
    }

    fusion = load_json(sweep / "summary.json")
    if (
        fusion.get("exploratory") is not True
        or fusion.get("rrf_k") != codeonly_meta["rrf_k"]
    ):
        raise ValueError("Fusion sweep provenance is inconsistent")
    if fusion.get("results", {}).get("rrf_lexical_1.00") is None:
        raise ValueError("Fusion sweep is missing equal-weight baseline")
    if (
        abs(
            fusion["results"]["rrf_lexical_1.00"]["ndcg@10"]
            - quality["results"]["codeonly"]["h1_rrf"]["ndcg@10"]
        )
        > 1e-10
    ):
        raise ValueError("Fusion sweep baseline parity failed")

    inventory_path = args.results / "performance/index-inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if not isinstance(inventory, list) or len(inventory) != 4:
        raise ValueError("Index inventory must contain four collections")
    inventory_by_name = {entry["collection"]: entry for entry in inventory}
    if len(inventory_by_name) != 4 or any(
        entry.get("points_count") != 10_000 or entry.get("status") != "green"
        for entry in inventory
    ):
        raise ValueError("Index inventory has missing/invalid collections")

    storage = parse_storage(args.results / "performance/storage-kib.txt")
    if storage.keys() != inventory_by_name.keys():
        raise ValueError("Storage and index inventory do not match")

    request_latency = {}
    for name in ("original", "codeonly"):
        path = args.results / f"performance/latency/{name}-e2e-001/summary.json"
        latency_summary = load_json(path)
        if latency_summary["metrics"] != quality["results"][name]:
            raise ValueError(
                f"Instrumented latency run changed quality metrics: {name}"
            )
        request_latency[name] = latency_summary["request_timings"]

    provenance = {
        "conditions": {
            name: {
                "dataset": str(entry["dataset"]),
                "run": str(entry["root"]),
                "metadata": entry["metadata"],
                "metadata_file_sha256": file_sha256(entry["root"] / "metadata.json"),
                "summary_file_sha256": file_sha256(entry["root"] / "summary.json"),
            }
            for name, entry in runs.items()
        },
        "original_collection_names_inferred": {
            "lexical": "codesearchbench_lexical",
            "dense": "codesearchbench_dense",
            "reason": "Original baseline predates explicit collection-name metadata.",
        },
        "index_inventory": inventory,
        "allocated_storage": storage,
        "estimated_sequential_request_latency": request_latency,
        "latency_caution": "Stage-summed query costs, single instrumented run per condition; excludes model loading and explicit warmup/MPS synchronization.",
    }

    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {
        "quality-summary.json": quality,
        "paired-analysis.json": analysis,
        "fusion-sweep-summary.json": fusion,
        "experiment-provenance.json": provenance,
    }
    for filename, content in outputs.items():
        target = args.output / filename
        write_json(target, content)
        print(f"Wrote {target}")
    print("Publication export validated successfully.")


if __name__ == "__main__":
    main()
