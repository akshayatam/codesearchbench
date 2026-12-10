### Initial Corpus Transformation Audit

The code-only ablation preserves all 10,000 source identifiers and retains the original 200 queries and relevance judgments.

The transformation processed 9,931 documents successfully (99.31%). The remaining 69 documents could not be parsed or safely transformed under the current Python environment and were retained with their exceptions recorded. Across successfully transformed documents, 10,043 docstrings and 11,721 comments were removed.

Normalized exact-query containment in the 200 known relevant implementations fell from 200/200 (100%) to 1/200 (0.5%).

The remaining match and the 69 unparsed documents require inspection before indexing. The transformed corpus is therefore an audited documentation-stripped ablation, not yet a guaranteed documentation-free corpus.

The ablation preserves identifiers, executable string literals, and source-code structure wherever AST verification succeeds. It should not be interpreted as an independent benchmark dataset or as evidence of performance on unseen projects.
