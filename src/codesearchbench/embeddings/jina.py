"""Jina code embeddings for dense retrieval."""

from dataclasses import dataclass

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "jinaai/jina-embeddings-v2-base-code"
MAX_SEQUENCE_LENGTH = 1024


@dataclass
class JinaCodeEmbedder:
    model: SentenceTransformer
    device: str
    dimension: int

    @classmethod
    def load(
        cls,
        *,
        device: str = "auto",
        revision: str | None = None,
    ) -> JinaCodeEmbedder:
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"

        model = SentenceTransformer(
            MODEL_NAME,
            revision=revision,
            trust_remote_code=True,
            device=device,
        )

        model.max_seq_length = MAX_SEQUENCE_LENGTH

        dimension = model.get_sentence_embedding_dimension()
        if dimension is None or dimension <= 0:
            raise RuntimeError("Invalid embedding dimension")

        return cls(
            model=model,
            device=device,
            dimension=dimension,
        )

    def encode(
        self,
        texts: list[str],
        batch_size: int = 8,
    ) -> np.ndarray:
        if not texts:
            raise ValueError("Embedding input cannot be empty")

        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.shape != (len(texts), self.dimension):
            raise RuntimeError(f"Unexpected embedding shape: {vectors.shape}")

        if not np.isfinite(vectors).all():
            raise RuntimeError("Non-finite embedding values")

        return vectors
