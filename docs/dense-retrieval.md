## Initial Dense Indexing Results

The first full-corpus indexing run used Jina Embeddings v2 Base Code to generate 768-dimensional vectors for 10,000 Python implementations.

| Configuration | Value |
|---|---|
| Model | `jinaai/jina-embeddings-v2-base-code` |
| Model revision | Pinned Hugging Face commit (record actual SHA) |
| Device | Apple Silicon MPS |
| Maximum sequence length | 1,024 tokens |
| Batch size | 8 |
| Qdrant collection | `codesearchbench_dense` |
| Distance metric | Cosine |
| Corpus size | 10,000 |

### Indexing Performance

| Operation | Time |
|---|---:|
| Embedding generation | 514.823 seconds |
| Qdrant uploads | 8.519 seconds |
| Total | 523.839 seconds |

The run generated approximately 19.4 document embeddings per second.

Embedding generation accounted for most of the indexing time. These figures describe one local indexing run and should not be interpreted as controlled performance benchmark results.

### Limitations

- Source functions contain original docstrings.
- Inputs are limited to the first 1,024 tokens.
- The model runs locally through PyTorch and MPS.
- Indexing currently has no checkpoint/resume functionality.
- Search commands load the model on each invocation, so CLI wall-clock time includes model initialization and is not representative of Qdrant query latency.
- The main model revision and any separately loaded custom-code revisions must be recorded to reproduce the environment.
