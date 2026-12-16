"""Vector store abstraction.

The in-memory implementation keeps a contiguous float32 matrix and does a
single matrix-vector product per query, which is exact and fast to roughly
10^5 chunks. Beyond that, an ANN-backed store (pgvector, Qdrant, LanceDB)
implements the same three methods; nothing above this module changes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from argus.core.models import Chunk, ScoredChunk
from argus.retrieval.embeddings import Vector


@runtime_checkable
class VectorStore(Protocol):
    async def upsert(self, chunks: Sequence[Chunk], vectors: Vector) -> None: ...

    async def search(self, query: Vector, k: int) -> list[ScoredChunk]: ...

    def __len__(self) -> int: ...


class InMemoryVectorStore:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self._matrix = np.zeros((0, dimensions), dtype=np.float32)
        self._chunks: list[Chunk] = []
        self._index: dict[str, int] = {}
        self._lock = asyncio.Lock()

    def __len__(self) -> int:
        return len(self._chunks)

    async def upsert(self, chunks: Sequence[Chunk], vectors: Vector) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if len(vectors) and vectors.shape[1] != self.dimensions:
            raise ValueError(f"expected {self.dimensions}-d vectors, got {vectors.shape[1]}")
        async with self._lock:
            new_rows: list[Vector] = []
            for chunk, vec in zip(chunks, vectors, strict=True):
                if chunk.id in self._index:
                    self._matrix[self._index[chunk.id]] = vec
                    continue
                self._index[chunk.id] = len(self._chunks)
                self._chunks.append(chunk)
                new_rows.append(vec)
            if new_rows:
                self._matrix = np.vstack([self._matrix, np.stack(new_rows)])

    async def search(self, query: Vector, k: int) -> list[ScoredChunk]:
        if not self._chunks:
            return []
        scores = self._matrix @ query.astype(np.float32)
        k = min(k, len(self._chunks))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [
            ScoredChunk(chunk=self._chunks[i], score=float(scores[i]), retriever="dense")
            for i in top
        ]
