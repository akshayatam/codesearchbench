## Initial Hybrid Retrieval Observations

The first hybrid retrieval experiments combined code-aware BM25 and Jina dense search using client-side Reciprocal Rank Fusion.

**Configuration:**
- RRF constant: `k=60`
- Candidate depth: 50 per retriever
- Output limit: 10
- Default weights: lexical `1.0`, dense `1.0`

For the query "retrieve paginated revision history," `get_revisions` ranked first in the fused results, appearing at rank 2 in code-aware BM25 and rank 1 in dense retrieval.

Increasing the dense weight to 3 changed several rankings. `DefaultPagination.get_paginated_response` rose from rank 5 to rank 3, while `within_history` fell from rank 4 to rank 9.

Increasing candidate depth from 50 to 100 did not change the top-ten results for this query.

Both Qdrant collections were verified to contain the same 10,000 source identifiers.

These observations confirm that fusion behaves as expected, but they do not establish a relevance improvement. Formal evaluation against labeled queries is reserved for Phase 6.
