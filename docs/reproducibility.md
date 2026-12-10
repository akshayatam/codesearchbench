# CodeSearchBench: Reproducibility Guide

This guide reconstructs the original and documentation-stripped text-to-code comparisons. It assumes commands are run **from the repository root** on a machine with Python, `uv`, Docker, and a running Qdrant instance. The reported model-inference measurements used **Apple Silicon with MPS**; on other hardware use `--device cpu` or `--device auto` and report the new environment.

For background and implementation details, see [DATASET.md](DATASET.md), [code-only-ablation.md](code-only-ablation.md), [lexical-retrieval.md](lexical-retrieval.md), [dense-retrieval.md](dense-retrieval.md), [evaluation.md](evaluation.md), and [hybrid-retrieval.md](hybrid-retrieval.md).

## 1. Versions and setup

- Python dependencies and resolved versions: `pyproject.toml`, `uv.lock`, `.python-version`.
- Qdrant image used for this evaluation: `qdrant/qdrant:v1.20.3`.
- Model: `jinaai/jina-embeddings-v2-base-code`, revision `516f4baf13dec4ddddda8631e019b5737c8bc250`.
- Dense vectors: 768-dimensional, cosine distance, named `jina_code`.
- Dataset: pinned CoIR CodeSearchNet source revision `25e0292562b7bee26dd9b2d83a03981795862c77`, inverted to text-to-code for this project.

Install and start the local dependencies:

```bash
uv sync --extra dense
# Start Qdrant using the checked-in compose.yaml configuration.
docker compose up -d
uv run --extra dense pytest -q -rs
uv run --extra dense ruff check .
uv run --extra dense ruff format --check .
```

Confirm the Qdrant API responds at `http://localhost:6333`. Ensure the Docker volume has enough room for four collections and that no other process is modifying them during measurements.

```bash
curl -fsS http://localhost:6333/collections
export CSB_MODEL_REVISION=516f4baf13dec4ddddda8631e019b5737c8bc250
```

The Jina model loads third-party remote model code (`trust_remote_code=True` in the existing implementation). Use only the pinned revision from a source you trust, and review security requirements before reproducing on shared infrastructure.

## 2. Reconstruct the datasets

The two relevant processed dataset directories are:

```text
datasets/processed/coir-python-text-to-code-10k/
datasets/processed/coir-python-codeonly-v2-10k/
```

Each contains `corpus.jsonl`, `queries.jsonl`, `qrels.jsonl`, and a manifest. These directories are **generated and Git-ignored**, so cloning the repository alone does not provide the corpus. Follow the ingest procedure documented in [DATASET.md](DATASET.md) to recreate the original inverted CodeSearchNet subset (10,000 documents, 200 queries, seed 42), followed by the v2 transformation procedure in [code-only-ablation.md](code-only-ablation.md). The implementation modules are `src/codesearchbench/data/ingest.py` and `src/codesearchbench/data/build_code_only.py`.

**Reconstruction gap to verify:** the source files uploaded for this report do not include the exact `ingest.py` and `build_code_only.py` CLI signatures. Inspect those modules in the cloned checkout and confirm their usage before publishing a claim of one-command reproduction. The pinned source revision, seed, input/output corpus hashes, and transformation audit above provide checks for whether the reconstructed dataset matches the reference. Do not substitute a different CoIR release if the hashes differ.

Verify the SHA-256 fingerprints with the local manifests. The reference experiment hashes are:

| File | Original SHA-256 | Code-only v2 SHA-256 |
|---|---|---|
| `corpus.jsonl` | `7ae250914296787851b5a7e8daf1002211a739fa538ca9c7b46ffa0fcecf781b` | `977c7ab07ed606f2fb413fe4b65801afae3d0d56b856fde94e8e17fc3d4e2ec3` |
| `queries.jsonl` | `3de7436da7c92dd7aeaf67cedcc0c098964ea7b652b2ab5a0493849a0de56f4f` | same |
| `qrels.jsonl` | `255096445fa447d30eaee624459fcd604a6cc38b492aeb03a537ff29bbea6446` | same |

The code-only v2 transformation removed docstrings/comments and retained 10,000 IDs. Three unparseable legacy-Python distractor documents remain unstripped; none has a relevance label. The original and transformed datasets must not be merged.

## 3. Create four isolated Qdrant collections

Original indexes:

```bash
uv run --extra dense codesearchbench index \
  --dataset datasets/processed/coir-python-text-to-code-10k \
  --collection codesearchbench_lexical

uv run --extra dense codesearchbench index-dense \
  --dataset datasets/processed/coir-python-text-to-code-10k \
  --collection codesearchbench_dense \
  --batch-size 8 --device mps \
  --model-revision "$CSB_MODEL_REVISION"
```

Documentation-stripped indexes:

```bash
uv run --extra dense codesearchbench index \
  --dataset datasets/processed/coir-python-codeonly-v2-10k \
  --collection codesearchbench_lexical_codeonly

uv run --extra dense codesearchbench index-dense \
  --dataset datasets/processed/coir-python-codeonly-v2-10k \
  --collection codesearchbench_dense_codeonly \
  --batch-size 8 --device mps \
  --model-revision "$CSB_MODEL_REVISION"
```

**Do not use `--reset` on existing collections** unless you intentionally intend to delete and rebuild that exact collection. Confirm the routing of custom collection names and check that each collection has 10,000 points and status `green`. The lexical collection contains two BM25 text fields, `code_word` and `code_aware`.

## 4. Reproduce the predefined retrieval benchmarks

Original condition:

```bash
uv run --extra dense python -m codesearchbench.evaluation.benchmark \
  --model-revision "$CSB_MODEL_REVISION" \
  --dataset datasets/processed/coir-python-text-to-code-10k \
  --lexical-collection codesearchbench_lexical \
  --dense-collection codesearchbench_dense \
  --candidates 50 --rrf-k 60 --device mps \
  --output results/trials/baseline-6b-001
```

Code-only v2 condition:

```bash
uv run --extra dense python -m codesearchbench.evaluation.benchmark \
  --model-revision "$CSB_MODEL_REVISION" \
  --dataset datasets/processed/coir-python-codeonly-v2-10k \
  --lexical-collection codesearchbench_lexical_codeonly \
  --dense-collection codesearchbench_dense_codeonly \
  --candidates 50 --rrf-k 60 --device mps \
  --output results/trials/codeonly-6c-002
```

The benchmark runner **refuses to overwrite output directories**. If these directories already exist, preserve them and choose new trial names instead. For the publication exporter as currently configured, the reference trial names shown above must exist (copying or renaming files without provenance verification is not recommended).

Each run writes four ranked JSONL result files, per-strategy metric files, `summary.json`, and `metadata.json`. The instrumented runner also writes `request_timings.jsonl` with stage measurements and sequential request cost estimates.

> `results/trials/codeonly-6c-001` was an **invalid diagnostic run**: its lexical results came from the original collection while dense results came from the code-only collection. Do not use it as benchmark evidence.

## 5. Reproduce the exploratory RRF weight sweep

After the two baseline trials exist, run:

```bash
uv run --extra dense python scripts/fusion_sweep.py
```

The script reads the code-only top-50 rankings and writes `results/trials/fusion-sweep-6c-001/`. It tests lexical weights 1.00, 0.75, 0.50, 0.25, 0.10, and 0.00 against a fixed dense weight of 1.00 with `k=60`. It checks exact parity with the predefined equal-weight RRF result and dense-only baseline. This sweep is **exploratory**; the 200 evaluation queries were also used to inspect/choose the weight.

## 6. Performance and storage measurements

The repeated stage-level latency comparison used **three sequential 200-query runs per condition**, alternating condition order. These trials are stored below `results/performance/latency/` and are Git-ignored. For instrumented per-query sequential cost estimates, run the benchmark in the same way as step 4, but with outputs:

```text
results/performance/latency/original-e2e-001/
results/performance/latency/codeonly-e2e-001/
```

The exporter expects both instrumented runs under these names. It verifies that their retrieval-quality metrics match the original predefined runs. Report stage-summed latency estimates separately from directly measured end-to-end request latency; explicit warmup, MPS synchronization, and concurrent-load tests were not part of the reference benchmark.

Create the index inventory:

```bash
uv run --extra dense python scripts/index_inventory.py
```

Measure physical collection sizes inside Docker (for the reference compose setup, container name `codesearchbench-qdrant`):

```bash
mkdir -p results/performance
docker exec codesearchbench-qdrant sh -c '
for name in codesearchbench_lexical codesearchbench_dense \
  codesearchbench_lexical_codeonly codesearchbench_dense_codeonly
do
  du -sk "/qdrant/storage/collections/$name"
done
' | tee results/performance/storage-kib.txt
```

These are allocated disk KiB, **not** model sizes or RAM footprint. The reporter uses the four precise values from `storage-kib.txt` and checks their names against the four-index inventory.

## 7. Export publication results

Once the required trial, latency, dataset, and storage artifacts exist:

```bash
uv run --extra dense python scripts/export_results.py
```

The exporter verifies dataset hashes, equality of the two conditions' query and qrels hashes, pinned model revision, candidate depth and RRF constant, collection attribution, fusion baseline parity, index inventory, storage names, and unchanged retrieval metrics in the instrumented latency runs.

It writes:

```text
results/published/quality-summary.json
results/published/paired-analysis.json
results/published/fusion-sweep-summary.json
results/published/experiment-provenance.json
```

The paired bootstrap calculation uses **10,000** query-level resamples with seed **42**. Values in [results.md](results.md) were rounded for readability; these JSON files contain the machine-readable results.

## 8. What is and is not versioned

- **Commit:** code, tests, source documentation, exporter and analysis scripts, `results/published/` summaries, `results/performance/index-inventory.json`, and `results/performance/storage-kib.txt`.
- **Generate locally:** downloaded/processed datasets, Qdrant indexes, and raw trial folders under `results/trials/`.
- **Keep out of Git:** `results/performance/latency/` raw repeated and instrumented runs, virtual environments, caches, and any secrets.

Published JSON summaries are **not** replacements for full raw run artifacts. For third-party audit without re-running Jina, distribute the exact saved rankings, manifests, and reference checksums as a separate release artifact, subject to source dataset licensing and distribution requirements.

## 9. Validation checklist

```bash
uv run --extra dense ruff check .
uv run --extra dense ruff format --check .
uv run --extra dense pytest -q -rs
uv run --extra dense python scripts/export_results.py

git status --short
```

Confirm that all four collections are green with 10,000 points, that the code-only and original queries and labels have identical hashes, and that the publication export reports success. For limitations and interpretation, see [results.md](results.md).
