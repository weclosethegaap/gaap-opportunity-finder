"""Thin wrappers around the embedding and reranking models, behind small protocols so
tests (and later caches) can swap them out."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def encode_passages(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray: ...
    def encode_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray: ...


class STEmbedder:
    """sentence-transformers bi-encoder. Vectors are L2-normalised, so inner product = cosine."""

    def __init__(self, model_name: str, query_instruction: str = "", batch_size: int = 64,
                 device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name, device=device)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or \
            self._model.get_sentence_embedding_dimension  # renamed in sentence-transformers 6
        self.dim = int(get_dim())

    def encode_passages(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        vecs = self._model.encode(list(texts), batch_size=self.batch_size,
                                  normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=show_progress)
        return np.ascontiguousarray(vecs, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        vec = self._model.encode([self.query_instruction + text], normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
        return np.ascontiguousarray(vec[0], dtype=np.float32)


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 32, device: str | None = None):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.batch_size = batch_size
        self._model = CrossEncoder(model_name, device=device)

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        pairs = [(query, p) for p in passages]
        return np.asarray(self._model.predict(pairs, batch_size=self.batch_size,
                                              show_progress_bar=False), dtype=np.float32)
