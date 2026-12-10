# Original retrieval benchmark and overlap audit

## Initial results

The original condition indexes 10,000 Python functions with their docstrings and comments. Each of 200 natural-language queries has one known relevant function.

| Strategy | nDCG@10 | MRR@10 | Recall@10 | Hit@1 |
|---|---:|---:|---:|---:|
| Word BM25 | 0.9929 | 0.9906 | 1.0000 | 0.9850 |
| Code-aware BM25 | 0.9891 | 0.9856 | 1.0000 | 0.9750 |
| Jina dense | 0.9825 | 0.9817 | 0.9850 | 0.9800 |
| Equal-weight RRF | **0.9953** | **0.9938** | **1.0000** | **0.9900** |

The fused method ranked the known relevant function first in 198/200 cases. Word BM25 did so for 197/200. That narrow difference was not enough to make a broad claim about hybrid superiority.

## Why these scores were unusually high

An audit subsequently found **200/200 exact normalized query-text matches** within the corresponding labeled source functions. For **198/200**, the match occurred in a parsed docstring. Python AST parsing succeeded for 199 of these 200 labeled functions.

The benchmark is therefore measuring retrieval over highly documented code, where copying terms from the query often provides an almost direct path to the labeled result. Nine queries produced a non-first-place result in at least one of the four methods, but most queries were at the ceiling.

## Follow-up ablation

To test dependence on that overlap, the second condition removed comments and docstrings from indexed code while keeping all query IDs, labels, and source identities. Exact query containment fell to **0/200** in the final v2 transformation.

The corrected code-only results are materially different: nDCG@10 falls to **0.6260** for word BM25, **0.6660** for code-aware BM25, **0.8741** for dense search, and **0.8354** for equal-weight RRF.

The first code-only benchmark run (`codeonly-6c-001`) mistakenly routed BM25 searches to the original lexical collection. It is invalid as an ablation result. The fixed run is `codeonly-6c-002`; the regression was prevented by testing custom collection routing.

See [code-only-ablation.md](code-only-ablation.md) for transformation details and [results.md](results.md) for the complete paired comparison. Neither condition is an official CoIR result.
