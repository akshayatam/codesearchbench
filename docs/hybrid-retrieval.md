# Hybrid retrieval and reciprocal rank fusion

## Method

The hybrid baseline combines code-aware BM25 (B2) and Jina dense retrieval (B3) through client-side reciprocal rank fusion (RRF). It avoids directly comparing raw BM25 and cosine scores.

For a document `d`, with rank `r` within a retriever's candidate list:

```text
RRF(d) = w_lexical / (k + rank_lexical(d))
       + w_dense   / (k + rank_dense(d))
```

A document absent from a candidate list contributes zero for that retriever. The predefined benchmark uses `k=60`, candidate depth 50, lexical weight 1.0 and dense weight 1.0, with deterministic tie-breaking by source ID.

## Initial spot checks

For the query "retrieve paginated revision history", the function `get_revisions` ranked first after fusion, appearing second in code-aware BM25 and first in dense retrieval. A manual dense-weight experiment changed other ranks; candidate depth 50 versus 100 left that query's top ten unchanged. These spot checks are diagnostics, not evidence that fusion improves labeled relevance.

## Predefined evaluation

| Condition | Dense nDCG@10 | Equal-weight RRF nDCG@10 |
|---|---:|---:|
| Original documentation | 0.9825 | **0.9953** |
| Code-only v2 | **0.8741** | 0.8354 |

On the code-only condition, the known relevant document's rank improved for 15 queries, worsened for 37, and tied for 148 compared with dense-only when missing top-50 results were treated as rank 51. Queries such as `c275959` moved from dense rank 1 to hybrid rank 14 because neither lexical retrieval returned the known relevant document among its top 50 candidates.

The paired code-only nDCG@10 difference in favor of dense retrieval was **+0.0387**, with a 95% query-bootstrap interval of **[+0.0062, +0.0708]**.

## Offline weight sweep (exploratory)

The cached B2/B3 top-50 results were fused without new model inference. The sweep used dense weight 1.0 and `k=60` throughout.

| Lexical weight | nDCG@10 | Hit@1 |
|---:|---:|---:|
| 1.00 | 0.8354 | 0.740 |
| 0.75 | 0.8455 | 0.760 |
| 0.50 | 0.8585 | 0.780 |
| 0.25 | 0.8702 | 0.800 |
| 0.10 | **0.8793** | **0.805** |
| 0.00 (dense-only) | 0.8741 | 0.795 |

The 0.10 configuration improved nDCG@10 for 12 queries, worsened 13 and tied 175 relative to dense-only. Its mean improvement was approximately +0.00526, with a descriptive 95% paired bootstrap interval of **[-0.0114, +0.0226]**. Because the same queries guided selection, the result is **not a held-out test**; equal-weight RRF remains the predefined baseline.

The offline sweep script is `scripts/fusion_sweep.py`. See [results.md](results.md) for all metrics and the latency/storage costs of hybrid retrieval.
