<div align="center">

# CodeSearchBench

**What happens to code search when the documentation disappears?**

A reproducible comparison of lexical, embedding-based, and hybrid retrieval over Python functions.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white" />
  <img alt="Qdrant" src="https://img.shields.io/badge/Qdrant-1.20.3-DC244C?logo=qdrant&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-MPS-EE4C2C?logo=pytorch&logoColor=white" />
  <img alt="uv" src="https://img.shields.io/badge/uv-dependencies-6D44C9?logo=uv&logoColor=white" />
</p>

<p>
  <img alt="10,000 code functions" src="https://img.shields.io/badge/Code%20functions-10%2C000-263746" />
  <img alt="200 queries" src="https://img.shields.io/badge/Queries-200-263746" />
  <img alt="Four retrieval methods" src="https://img.shields.io/badge/Retrievers-4-263746" />
  <img alt="Research status" src="https://img.shields.io/badge/Status-research%20benchmark-0D9488" />
</p>

[Results](docs/results.md) · [Reproduce](docs/reproducibility.md) · [Dataset](docs/DATASET.md) · [Code-only ablation](docs/code-only-ablation.md)

</div>

## The question

A code-search system might look accurate because a function's docstring nearly repeats the query. CodeSearchBench tests that possibility by comparing retrieval on two versions of the same 10,000 Python functions: the original implementations and a documentation-stripped version. Both versions use the same 200 natural-language queries and relevance labels.

The source is a **custom, reversed subset** of the Python portion of `CoIR-Retrieval/CodeSearchNet`. This is **not** the official CoIR evaluation protocol or leaderboard. There is one *known* relevant function per query; other relevant functions may be unjudged.

## Methods

| ID | Retriever | Implementation |
|---|---|---|
| B1 | Word BM25 | Qdrant `word` text tokenizer |
| B2 | Code-aware BM25 | Qdrant `code` text tokenizer |
| B3 | Dense search | `jinaai/jina-embeddings-v2-base-code`, 768-d cosine vectors |
| H1 | Hybrid search | Reciprocal rank fusion of B2 and B3; `k=60`, equal weights |

All methods retrieve up to 50 candidates per query; effectiveness is reported at rank 10. The original and code-only conditions have separate Qdrant collections to prevent cross-contamination.

## Results

### Retrieval quality

| Method | Original nDCG@10 | Code-only nDCG@10 | Code-only Hit@1 |
|---|---:|---:|---:|
| Word BM25 | 0.9929 | 0.6260 | 52.0% |
| Code-aware BM25 | 0.9891 | 0.6660 | 58.0% |
| **Jina dense** | 0.9825 | **0.8741** | **79.5%** |
| Equal-weight RRF | **0.9953** | 0.8354 | 74.0% |

The original corpus had exact normalized query text inside **200/200** labeled source functions; **198/200** were found in parsed docstrings. After the code-only v2 transformation, that exact containment fell to **0/200**. The near-perfect original scores therefore need to be read in light of documentation overlap.

On code-only input, code-aware BM25 exceeded word BM25 by **0.0400 nDCG@10** (paired 95% bootstrap interval **[+0.0129, +0.0698]**). Dense retrieval exceeded equal-weight RRF by **0.0387** (**[+0.0062, +0.0708]**).

### Latency and storage, code-only condition

| Method | Estimated sequential p50 | Estimated sequential p95 | Qdrant storage |
|---|---:|---:|---:|
| Word BM25 | 3.307 ms | 5.460 ms | 34.34 MiB* |
| Code-aware BM25 | 3.469 ms | 5.153 ms | 34.34 MiB* |
| Dense | 27.074 ms | 42.332 ms | 69.24 MiB |
| Equal-weight RRF | 30.737 ms | 47.444 ms | 103.58 MiB |

*The two BM25 methods share one lexical collection with both text indexes; 34.34 MiB is not the storage cost of either index alone. Hybrid storage is the sum of the two collection directories. Latencies are **sums of measured per-query sequential stages**, not separately timed production requests. They exclude model loading and concurrent traffic.*

An exploratory fusion sweep reached **0.8793 nDCG@10** with lexical weight 0.10 and dense weight 1.0, versus 0.8741 for dense-only. The difference was small, and its descriptive bootstrap interval included zero. We did **not** adopt that tuned weight as a validated default.

[Read the complete results, uncertainty analysis, and limitations](docs/results.md).

## Get started

Prerequisites: Python/`uv`, Docker, and sufficient memory for the Jina model. The reported inference runs used Apple Silicon MPS; CPU is available but has different performance characteristics.

```bash
uv sync --extra dense
docker compose up -d
curl -fsS http://localhost:6333/collections
uv run --extra dense pytest -q -rs
```

The generated datasets are intentionally excluded from Git. To rebuild them, use the pinned CoIR source revision and the ingestion and code-only transformation procedures described in [the reproducibility guide](docs/reproducibility.md). The initial ingestion's exact CLI invocation should be checked against `src/codesearchbench/data/ingest.py` in the working checkout; do not assume the dataset comes with the repository.

Once the two processed datasets are present:

```bash
export CSB_MODEL_REVISION=516f4baf13dec4ddddda8631e019b5737c8bc250

# Original collection, word and code BM25 fields
uv run --extra dense codesearchbench index \
  --dataset datasets/processed/coir-python-text-to-code-10k \
  --collection codesearchbench_lexical

# Original dense collection
uv run --extra dense codesearchbench index-dense \
  --dataset datasets/processed/coir-python-text-to-code-10k \
  --collection codesearchbench_dense \
  --batch-size 8 --device mps \
  --model-revision "$CSB_MODEL_REVISION"
```

Do not use `--reset` unless you intend to delete the specified collection. Index the code-only corpus under `codesearchbench_lexical_codeonly` and `codesearchbench_dense_codeonly` before reproducing the ablation.

Run the predefined code-only evaluation:

```bash
uv run --extra dense python -m codesearchbench.evaluation.benchmark \
  --model-revision "$CSB_MODEL_REVISION" \
  --dataset datasets/processed/coir-python-codeonly-v2-10k \
  --lexical-collection codesearchbench_lexical_codeonly \
  --dense-collection codesearchbench_dense_codeonly \
  --candidates 50 --rrf-k 60 --device mps \
  --output results/trials/codeonly-6c-002
```

The benchmark refuses to overwrite an existing output directory. Use a new name when rerunning. See [docs/reproducibility.md](docs/reproducibility.md) for the complete four-collection setup, original benchmark, fusion sweep, latency and publication export.

## Repository layout

```text
src/codesearchbench/
  data/             # ingestion, corpus validation, code-only transformation
  embeddings/       # pinned Jina model wrapper
  indexing/         # Qdrant lexical and dense indexes
  retrieval/        # lexical, dense and RRF retrieval
  evaluation/       # metrics, runner, benchmark and timing
scripts/            # fusion sweep, collection inventory, results exporter
tests/              # unit and integration tests
docs/               # methodology and individual experiment notes
results/published/  # compact machine-readable summaries (generated)
```

Large local corpora, raw ranked trials, and repeated latency runs are Git-ignored. The publication summaries do not replace raw per-query evidence. For independent auditing, the exact ranked outputs and manifests should be retained as release artifacts where redistribution is permitted.

## Reading the results responsibly

- **Dataset:** a fixed 10,000-function subset, not a representative sample of all repositories or languages.
- **Labels:** one known positive per query; unjudged implementations can still satisfy a description.
- **Ablation:** the code-only v2 transformation removed **10,109 docstrings** and **11,721 comments**. Three legacy Python distractors remain unparsed/unstripped, with no labeled relevant document among them.
- **Timing:** sequential client-observed stage measurements on a local MPS machine. No controlled warmup, MPS synchronization, or concurrent-load test was used for the published request estimates.
- **Tuning:** the RRF weight sweep used the same 200 evaluation queries. Its selected configuration is exploratory, not held-out evidence.

For implementation decisions and failure cases, see [docs/results.md](docs/results.md), [docs/evaluation.md](docs/evaluation.md), and [docs/hybrid-retrieval.md](docs/hybrid-retrieval.md).

## Documentation

| Guide | Contents |
|---|---|
| [Dataset methodology](docs/DATASET.md) | Sampling, direction inversion, hashes and relevance labels |
| [Word/code lexical retrieval](docs/lexical-retrieval.md) | Qdrant text indexes and tokenizer behavior |
| [Dense retrieval](docs/dense-retrieval.md) | Pinned Jina model, indexing measurements, MPS notes |
| [Hybrid retrieval](docs/hybrid-retrieval.md) | RRF configuration, failure analysis, exploratory weighting |
| [Code-only ablation](docs/code-only-ablation.md) | AST/token fallback, v1/v2 audits, remaining gaps |
| [Evaluation](docs/evaluation.md) | Metrics, test harness, timing methodology |
| [Original baseline](docs/benchmark-baselines.md) | High initial scores and overlap audit |
| [Full results](docs/results.md) | Tables, uncertainty, latency and storage |
| [Reproducibility](docs/reproducibility.md) | Full experiment procedure and artifact export |

## Scope and licensing

This repository is an experimental benchmark, not a general-purpose code-search service. No project license was supplied with these materials; **do not assume a reuse license until one is added**. Check the upstream dataset and model terms separately before redistributing corpora, model files, or raw ranked outputs.
