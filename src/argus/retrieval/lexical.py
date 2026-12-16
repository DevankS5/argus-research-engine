"""Okapi BM25.

Dense retrieval is weak on rare technical tokens (model names, acronyms,
library names), which are exactly what a research engine cares about. BM25
covers that gap; hybrid fusion takes the best of both.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from argus.core.models import Chunk, ScoredChunk
from argus.retrieval.chunking import index_text
from argus.retrieval.text import tokenize


class BM25Index:
    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._tfs: list[Counter[str]] = []
        self._lengths: list[int] = []
        self._df: Counter[str] = Counter()
        self._seen: set[str] = set()

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def _avgdl(self) -> float:
        return sum(self._lengths) / len(self._lengths) if self._lengths else 0.0

    def add(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            if chunk.id in self._seen:
                continue
            self._seen.add(chunk.id)
            tokens = tokenize(index_text(chunk))
            tf = Counter(tokens)
            self._chunks.append(chunk)
            self._tfs.append(tf)
            self._lengths.append(len(tokens))
            self._df.update(tf.keys())

    def _idf(self, term: str) -> float:
        n = len(self._chunks)
        df = self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        terms = tokenize(query)
        if not terms or not self._chunks:
            return []
        avgdl = self._avgdl or 1.0
        scores: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tfs):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * self._lengths[i] / avgdl)
            for term in terms:
                f = tf.get(term, 0)
                if f:
                    score += self._idf(term) * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                scores.append((score, i))
        scores.sort(reverse=True)
        return [
            ScoredChunk(chunk=self._chunks[i], score=s, retriever="bm25") for s, i in scores[:k]
        ]
