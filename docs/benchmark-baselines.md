## Initial Four-Way Retrieval Benchmark

The first baseline evaluated 200 natural-language queries against a reduced corpus of 10,000 Python functions.

| Strategy | nDCG@10 | MRR@10 | Recall@10 | Hit@1 |
|---|---:|---:|---:|---:|
| Word BM25 | 0.9929 | 0.9906 | 1.0000 | 0.9850 |
| Code-aware BM25 | 0.9891 | 0.9856 | 1.0000 | 0.9750 |
| Jina dense | 0.9825 | 0.9817 | 0.9850 | 0.9800 |
| Hybrid RRF | 0.9953 | 0.9938 | 1.0000 | 0.9900 |

The hybrid configuration achieved the highest nDCG@10, but its advantage over word BM25 was small: one additional query had its known relevant document at rank 1.

All methods performed close to the maximum possible score, limiting the benchmark's ability to distinguish retrieval quality.

A likely explanation is the overlap between natural-language queries and the original docstrings preserved in indexed implementations. This hypothesis requires a separate overlap audit.

These results are specific to the reduced, reversed CoIR CodeSearchNet dataset. They are not official CoIR leaderboard scores, and they do not establish that hybrid retrieval is generally superior to BM25.

Further experiments will examine query/document overlap and evaluate more challenging code-search queries before optimizing fusion settings.
