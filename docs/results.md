# CodeSearchBench: Retrieval Results

## Scope

This report describes measurements from the completed CodeSearchBench experiments, rather than a proposed search product. Unless labeled exploratory, configuration choices were fixed before the code-only comparison.

CodeSearchBench evaluates text-to-code retrieval over a **custom inverted subset of CoIR CodeSearchNet Python**. The benchmark contains **10,000 code documents**, **200 natural-language queries**, and **one known relevant document per query**. It is **not** an official CoIR leaderboard result. The query/document direction was inverted from the source data, so its scores must not be compared directly with standard CodeSearchNet or CoIR results.

Two conditions share the same queries, relevance judgments, embedding model, candidate depth, and fusion configuration:

- **Original:** source code including documentation and comments.
- **Code-only v2:** a transformation that removes Python docstrings and comments while retaining program text and document identities as far as the transformation permits.

The initial dataset audit found normalized exact query containment in **200/200** original labeled code documents (including **198/200** within AST docstrings). After the code-only v2 transformation, this exact containment fell to **0/200**. These facts motivate the ablation; they do not establish that every remaining result is free from lexical hints or semantic overlap.

## Retrieval configurations

| Identifier | Retrieval strategy |
|---|---|
| B1 | Qdrant text BM25, `word` tokenizer |
| B2 | Qdrant text BM25, `code` tokenizer |
| B3 | `jinaai/jina-embeddings-v2-base-code`, 768-dimensional cosine vectors |
| H1 | Reciprocal rank fusion of B2 and B3, equal weights, `k=60` |

The candidate depth is **50** for all four strategies; quality metrics are evaluated at **10**. The embedding model revision is pinned to `516f4baf13dec4ddddda8631e019b5737c8bc250`.

## Retrieval quality

### Original, documentation present

| Strategy | nDCG@10 | MRR@10 | Recall@10 | Hit@1 |
|---|---:|---:|---:|---:|
| B1 — Word BM25 | 0.9929 | 0.9906 | 1.000 | 0.985 |
| B2 — Code-aware BM25 | 0.9891 | 0.9856 | 1.000 | 0.975 |
| B3 — Dense | 0.9825 | 0.9817 | 0.985 | 0.980 |
| H1 — Equal-weight RRF | **0.9953** | **0.9938** | **1.000** | **0.990** |

### Code-only v2

| Strategy | nDCG@10 | MRR@10 | Recall@10 | Hit@1 |
|---|---:|---:|---:|---:|
| B1 — Word BM25 | 0.6260 | 0.5903 | 0.740 | 0.520 |
| B2 — Code-aware BM25 | 0.6660 | 0.6377 | 0.755 | 0.580 |
| B3 — Dense | **0.8741** | **0.8510** | **0.945** | **0.795** |
| H1 — Equal-weight RRF | 0.8354 | 0.8029 | 0.940 | 0.740 |

Removing documentation changes the relative ranking of methods. Code-aware BM25 exceeds word BM25 on code-only input, but the dense retriever performs best among the predefined code-only strategies. Equal-weight RRF is worse than dense alone on all four reported code-only metrics.

### Paired comparisons on code-only queries

The analysis uses **10,000 paired query-level bootstrap resamples**, seed **42**, with percentile intervals:

| Comparison | Mean nDCG@10 difference | 95% bootstrap interval |
|---|---:|---:|
| Code-aware BM25 minus word BM25 | +0.0400 | [+0.0129, +0.0698] |
| Dense minus equal-weight RRF | +0.0387 | [+0.0062, +0.0708] |

For code-aware versus word BM25, 21 queries improved, 20 worsened, and 159 tied on per-query nDCG@10. For dense versus equal-weight RRF, 34 favored dense, 15 favored RRF, and 151 tied. These intervals quantify uncertainty under query-level resampling; related queries or dataset construction can limit how broadly they apply.

## Exploratory fusion-weight sweep

Using the cached top-50 B2 and B3 rankings, the lexical weight was varied while the dense weight remained 1.0 and RRF `k` remained 60:

| Lexical weight | nDCG@10 | MRR@10 | Recall@10 | Hit@1 |
|---:|---:|---:|---:|---:|
| 1.00 | 0.8354 | 0.8029 | 0.940 | 0.740 |
| 0.75 | 0.8455 | 0.8160 | 0.940 | 0.760 |
| 0.50 | 0.8585 | 0.8313 | 0.945 | 0.780 |
| 0.25 | 0.8702 | 0.8475 | 0.940 | 0.800 |
| 0.10 | **0.8793** | **0.8566** | **0.950** | **0.805** |
| 0.00 (dense-only) | 0.8741 | 0.8510 | 0.945 | 0.795 |

At lexical weight 0.10, 12 queries improved, 13 worsened, and 175 were unchanged relative to dense-only. The observed nDCG@10 difference was approximately **+0.00526**; a descriptive paired bootstrap interval was **[-0.0114, +0.0226]**. This configuration was chosen after examining the 200 evaluation queries. It is **exploratory tuning, not independently validated performance**. The repository's equal-weight RRF baseline remains unchanged.

## Storage footprint

Measured with `du -sk` inside the running Qdrant v1.20.3 container, from its collection directories:

| Collection | Allocated KiB | Allocated MiB |
|---|---:|---:|
| Original lexical, two BM25 indexes | 51,300 | 50.10 |
| Original dense | 70,912 | 69.25 |
| Code-only lexical, two BM25 indexes | 35,164 | 34.34 |
| Code-only dense | 70,904 | 69.24 |

Documentation removal reduced allocated lexical collection space by approximately **31.5%**, while dense collection storage stayed essentially constant. Each lexical collection stores **both** BM25 fields; its space cannot be attributed independently to B1 or B2. Measurements exclude model weights, Python environment, and peak memory, and include collection-specific index and storage overhead.

## Latency

### Repeated operation timings

Three measured sequential runs per condition, each processing 200 queries. Values below are the **median of run-level percentiles**, not a pooled 600-query distribution. Units are milliseconds.

| Stage | Original p50 | Code-only p50 | Original p95 | Code-only p95 |
|---|---:|---:|---:|---:|
| Word BM25 query | 3.295 | 3.123 | 5.290 | 4.729 |
| Code-aware BM25 query | 3.469 | 3.278 | 5.620 | 5.160 |
| Vector search, excluding embedding | 4.790 | 4.826 | 6.345 | 6.295 |
| Query embedding | 21.645 | 21.411 | 33.958 | 34.619 |
| RRF computation | 0.131 | 0.132 | 0.147 | 0.151 |

The original initial benchmark recorded an unusually high embedding p95 (182.999 ms); the repeated results were substantially lower. The same query text is embedded in both conditions, so changes in query-embedding latency should not be attributed to the indexed corpus transformation.

### Estimated sequential request latency

For each query, the instrumented runner sums the measured stages for each hypothetical sequential request **before computing p50 and p95**. The instrumented request run was performed once per condition. Units are milliseconds.

| Method | Original p50 | Code-only p50 | Original p95 | Code-only p95 |
|---|---:|---:|---:|---:|
| Word BM25 | 3.461 | 3.307 | 5.705 | 5.460 |
| Code-aware BM25 | 3.940 | 3.469 | 6.016 | 5.153 |
| Dense, embedding + vector search | 27.711 | 27.074 | 42.004 | 42.332 |
| Hybrid, code BM25 + embedding + vector search + fusion | 31.765 | 30.737 | 48.280 | 47.444 |

These are **stage-summed sequential estimates**, not directly timed independent end-to-end requests or throughput measurements. They exclude model loading, do not include a controlled explicit warmup protocol, and may be affected by asynchronous MPS execution. No concurrent-load benchmark was conducted.

## Interpretation and limits

- Original near-perfect scores are strongly affected by overlap between descriptions and source documentation; documentation removal yields a more discriminating **ablation**, not a newly annotated benchmark.
- Each query has only one known relevant document. Unjudged code may also satisfy a query; metrics therefore measure recovery of the known match, not exhaustive relevance.
- The code-only transformation removed **10,109 docstrings** and **11,721 comments**. It used AST-based transformation for **9,931** documents and conservative legacy-token fallback for **66**. **Three** legacy Python documents remained unparsed and unstripped; none was a labeled relevant document. Syntax and formatting differences can remain.
- Model quality, index configuration, and latency are specific to this small Python corpus, Qdrant configuration, and Apple Silicon/MPS environment. They should not be generalized to large repositories, other languages, or production concurrent workloads without further testing.
- The fusion sweep was evaluated on the same queries used to select its best weight. An independent validation/test separation would be needed to confirm a tuned configuration.

## Evidence and regeneration

Published machine-readable summaries are generated, not hand-maintained:

- [`../results/published/quality-summary.json`](../results/published/quality-summary.json)
- [`../results/published/paired-analysis.json`](../results/published/paired-analysis.json)
- [`../results/published/fusion-sweep-summary.json`](../results/published/fusion-sweep-summary.json)
- [`../results/published/experiment-provenance.json`](../results/published/experiment-provenance.json)
- [`../results/performance/index-inventory.json`](../results/performance/index-inventory.json)
- [`../results/performance/storage-kib.txt`](../results/performance/storage-kib.txt)

The underlying trial directories are excluded from Git by default. See [reproducibility.md](reproducibility.md) to rebuild them and rerun the exporter. The invalid mixed-collection run `codeonly-6c-001` must not be used for reported code-only metrics.
