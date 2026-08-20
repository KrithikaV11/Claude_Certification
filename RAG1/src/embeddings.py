"""Dense (sentence-transformers) and sparse (BM25) text embedders."""
from __future__ import annotations

import os
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class DenseEmbedder:
    """Wraps a sentence-transformers model, returning L2-normalized vectors."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype="float32")
        vecs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype("float32")


class SparseIndex:
    """BM25 sparse index over a fixed corpus of chunk texts."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self._tokenized = [_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(self._tokenized) if self._tokenized else None

    def scores(self, query: str) -> np.ndarray:
        if self.bm25 is None:
            return np.zeros(0, dtype="float32")
        return np.asarray(self.bm25.get_scores(_tokenize(query)), dtype="float32")
