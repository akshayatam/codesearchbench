# Dense retrieval with Jina code embeddings

The dense baseline embeds 10,000 Python functions and searches a 768-dimensional cosine vector collection in Qdrant.

| Setting | Reference value |
|---|---|
| Model | `jinaai/jina-embeddings-v2-base-code` |
| Model revision | `516f4baf13dec4ddddda8631e019b5737c8bc250` |
| Embedding dimension | 768 |
| Vector name | `jina_code` |
| Distance | Cosine |
| Reported compute device | Apple Silicon MPS |
| Indexing batch size | 8 |
| Reference Qdrant version | 1.20.3 |
| Original collection | `codesearchbench_dense` |
| Code-only collection | `codesearchbench_dense_codeonly` |

The embedding wrapper uses Hugging Face remote model code; pin the revision and review the external model-code dependency before running in a sensitive environment. The original implementation's configured input window is 1,024 tokens; longer functions can lose information beyond that limit.

## Indexing runs

| Stage | Original | Code-only v2 |
|---|---:|---:|
| Embedding generation | 514.823 s | 345.020 s |
| Qdrant upload | 8.519 s | 8.324 s |
| Total | 523.839 s | 353.812 s |

The code-only indexing run took approximately **32.5% less elapsed time**, although these are single indexing trials under different system conditions, not a controlled throughput comparison. Shorter inputs may reduce embedding work, but cached model code and MPS load can also affect runtime.

## Code-only retrieval quality

Dense retrieval achieved **0.8741 nDCG@10**, **0.8510 MRR@10**, **0.945 Recall@10**, and **0.795 Hit@1**. It placed the known relevant function first for 159/200 queries and within the top 10 for 189/200.

The code-only dense collection consumed **70,904 KiB (69.24 MiB)**, versus **70,912 KiB (69.25 MiB)** for the original. Fixed vector count and width largely explain the stable storage footprint; payloads and Qdrant overhead account for the remainder.

The single-run estimated sequential median retrieval latency was **27.074 ms**, composed of query embedding and Qdrant vector search. Stage-level repeat runs reported around 21.4 ms p50 for embedding and 4.8 ms p50 for vector search. Adding stage medians is not a valid calculation of request p50: the published estimated request figures sum per-query durations **before** taking percentiles.

## Caveats

CLI invocations that load a model per search have additional initialization overhead. The latency study excludes model loading and did not implement an explicit warmup, MPS synchronization, or concurrent-user load. The Qdrant `indexed_vectors_count` field should not be interpreted as the number of vectors stored; the inventory listed 10,000 points in each dense collection.

See [results.md](results.md) and [reproducibility.md](reproducibility.md).
