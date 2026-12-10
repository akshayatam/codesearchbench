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

### Dataset Integrity Audit

An audit of the initial 200 relevance-labeled query/document pairs found that all 200 query descriptions appeared within their associated source-code documents after text normalization. Of these, 198 were confirmed within parsed Python docstrings. Python AST parsing succeeded for 199 of the 200 implementations.

This overlap explains the unusually high retrieval scores and limits the usefulness of the initial benchmark for comparing code-aware tokenization, dense embeddings, and hybrid retrieval.

The baseline remains valid as a test of retrieval over documented code, but it should not be used to claim that any method is generally superior at retrieving implementations from behavioral descriptions.

Nine queries produced at least one non-first-place result across the four methods. These cases showed complementary lexical and dense behavior, including examples where RRF demoted a correct rank-one result.

The next experiment will preserve the original corpus and evaluate an additional code-only condition, removing docstrings and comments from indexed implementations while retaining the same query/document relevance relationships. This will provide a controlled measure of documentation dependence.
