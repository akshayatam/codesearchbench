# Dataset and sampling methodology

## Source and retrieval direction

CodeSearchBench uses the Python portion of `CoIR-Retrieval/CodeSearchNet`, pinned at source revision `25e0292562b7bee26dd9b2d83a03981795862c77`. The original source configuration is code-to-text. This project inverts the relationship to evaluate **natural-language-to-code retrieval**:

| Benchmark role | Source records |
|---|---|
| Indexed code documents | `python-queries` |
| Natural-language queries | `python-corpus` |
| Relevance labels | Original query/document relationships with IDs reversed |

This inversion creates a **custom benchmark**. Do not compare its results directly with official CoIR or CodeSearchNet leaderboard metrics.

## Construction

- Random seed: **42**.
- Select **200** natural-language query IDs linked to the source relevance judgments.
- Include all selected labeled code documents, then sample distractor implementations to reach **10,000** source functions.
- Sort source records by identifier, write `corpus.jsonl`, `queries.jsonl` and `qrels.jsonl`, and record provenance and SHA-256 hashes in `manifest.json`.
- Preserve source IDs and partition metadata so records remain traceable. Partitions reflect upstream record metadata and need not correspond to the chosen relevance split.

| Quantity | Count |
|---|---:|
| Indexed Python functions | 10,000 |
| Natural-language queries | 200 |
| Known positive judgments | 200 (one per query) |

The ingestion code checks invalid/empty records, duplicates, missing query-document references, and invalid relevance scores. It does not perform semantic deduplication or exhaustively label every function that might satisfy a query.

## Two conditions

| Condition | Dataset directory | Code SHA-256 |
|---|---|---|
| Documentation present | `datasets/processed/coir-python-text-to-code-10k/` | `7ae250914296787851b5a7e8daf1002211a739fa538ca9c7b46ffa0fcecf781b` |
| Documentation stripped, v2 | `datasets/processed/coir-python-codeonly-v2-10k/` | `977c7ab07ed606f2fb413fe4b65801afae3d0d56b856fde94e8e17fc3d4e2ec3` |

Both use identical query SHA-256 `3de7436da7c92dd7aeaf67cedcc0c098964ea7b652b2ab5a0493849a0de56f4f` and qrels SHA-256 `255096445fa447d30eaee624459fcd604a6cc38b492aeb03a537ff29bbea6446`.

The first audit found exact normalized query containment within the corresponding indexed function for **all 200** original labeled pairs. The v2 code-only transformation reduced it to **0/200** after stripping 10,109 docstrings and 11,721 comments. Three unparseable legacy distractors remain unstripped. Full transformation details are in [code-only-ablation.md](code-only-ablation.md).

## Limits

The source descriptions were derived from source documentation and are not independent human-authored requirements. Exact phrase removal does not eliminate all semantic or lexical clues, and the reversed, sampled corpus is not a representative distribution of Python codebases. Each query has one known relevant function; unjudged functions may also be correct. The datasets are generated and Git-ignored; see [reproducibility.md](reproducibility.md) for provenance and preparation notes.
