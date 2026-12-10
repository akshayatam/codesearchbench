### Benchmark results

CodeSearchBench compares word-based BM25, code-aware BM25, Jina dense retrieval, and reciprocal rank fusion on a 10,000-function Python corpus with 200 natural-language queries.

The benchmark includes a documentation-stripped ablation to examine how retrieval methods perform when docstrings and comments are removed.

- [Results and analysis](docs/results.md)
- [Reproducibility guide](docs/reproducibility.md)
- [Code-only ablation methodology](docs/code-only-ablation.md)

Machine-readable summaries are available in [`results/published/`](results/published/). Raw benchmark trials and generated datasets are excluded from Git and can be recreated using the documented workflow.
