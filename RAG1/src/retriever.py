"""Hybrid dense (FAISS) + sparse (BM25) retrieval over indexed chunks."""
from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from src.chunker import Chunk
from src.embeddings import DenseEmbedder, SparseIndex


@dataclass
class RetrievedChunk:
    chunk: Chunk
    dense_score: float
    sparse_score: float
    fused_score: float


def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < 1e-9:
        # All scores identical (e.g. a single-chunk corpus): treat as fully relevant
        # if there's any signal at all, rather than collapsing everything to zero.
        return np.ones_like(scores) if hi > 1e-9 else np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


class HybridRetriever:
    """Builds a FAISS + BM25 index over chunks and fuses their scores at query time."""

    def __init__(self, chunks: list[Chunk], embedder: DenseEmbedder | None = None) -> None:
        self.chunks = chunks
        self.embedder = embedder or DenseEmbedder()
        texts = [c.text for c in chunks]

        self.sparse_index = SparseIndex(texts)

        if chunks:
            dense_vecs = self.embedder.encode(texts)
            self.index = faiss.IndexFlatIP(dense_vecs.shape[1])
            self.index.add(dense_vecs)
        else:
            self.index = None

    def search(self, query: str, k: int = 5, alpha: float = 0.5) -> list[RetrievedChunk]:
        if not self.chunks or self.index is None:
            return []

        query_vec = self.embedder.encode([query])
        n = len(self.chunks)
        top_n = min(n, max(k * 4, k))

        dense_scores_full = np.zeros(n, dtype="float32")
        d_scores, d_idx = self.index.search(query_vec, top_n)
        for score, idx in zip(d_scores[0], d_idx[0]):
            if idx >= 0:
                dense_scores_full[idx] = score

        sparse_scores_full = self.sparse_index.scores(query)

        dense_norm = _min_max_normalize(dense_scores_full)
        sparse_norm = _min_max_normalize(sparse_scores_full)

        fused = alpha * dense_norm + (1 - alpha) * sparse_norm

        order = np.argsort(-fused)[:k]
        results = [
            RetrievedChunk(
                chunk=self.chunks[i],
                dense_score=float(dense_norm[i]),
                sparse_score=float(sparse_norm[i]),
                fused_score=float(fused[i]),
            )
            for i in order
        ]
        return results
