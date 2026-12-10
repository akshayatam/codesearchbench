# Dataset and Sampling Methodology

## Source

CodeSearchBench uses the Python portion of the CoIR CodeSearchNet dataset.

- **Dataset:** `CoIR-Retrieval/CodeSearchNet`
- **Revision:** `25e0292562b7bee26dd9b2d83a03981795862c77`
- **Language:** Python
- **Random seed:** `42`
- **Benchmark type:** Reduced corpus, natural-language-to-code retrieval

## Retrieval Direction

The original CoIR CodeSearchNet configuration represents code-to-text retrieval.

CodeSearchBench reverses the relationship:

- **Documents:** Python implementations from `python-queries`
- **Queries:** Natural-language descriptions from `python-corpus`
- **Relevance judgments:** Original relationships with query and document identifiers reversed

Source identifiers are preserved so records remain traceable to the original dataset.

This transformation creates a custom benchmark and must not be interpreted as the official CoIR evaluation protocol.

## Dataset Size

| Component | Count |
|---|---:|
| Code documents | 10,000 |
| Natural-language queries | 200 |
| Relevance judgments | 200 |

## Sampling Method

1. Select 200 query identifiers associated with the source test relevance judgments using a fixed random seed.
2. Include every document marked relevant to the selected queries.
3. Sample additional source-code documents as distractors until the corpus contains 10,000 documents.
4. Sort records by their source identifiers.
5. Write the corpus, queries, and relevance judgments to JSONL files.
6. Record the dataset revision and SHA-256 hashes in `manifest.json`.

## Validation

The ingestion pipeline checks for invalid identifiers, empty content, duplicate identifiers, invalid relevance scores, and missing query-document references.

All selected queries must have at least one relevant document in the resulting corpus.

## Limitations

- This is a reduced-corpus benchmark, not a full CoIR evaluation.
- Original relevance judgments may omit additional relevant implementations.
- Natural-language descriptions originate from source-code documentation and may contain vocabulary overlapping with implementations.
- The source records retain their original partition metadata, which does not necessarily match the selected relevance-judgment split.
- No semantic deduplication is performed.
- Code docstrings are preserved, which may make retrieval easier than searching uncommented implementations.
- The corpus does not yet include a dedicated identifier-search evaluation set.

Results must be reported as measurements on this specific sampled corpus, not as official CodeSearchNet leaderboard scores.
