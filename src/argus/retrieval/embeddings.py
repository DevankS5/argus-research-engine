"""Embedding providers.

``HashingEmbedder`` is a deterministic feature-hashing embedder over unigrams
and bigrams with sublinear TF and L2 normalisation. It is not a semantic
model, but it is free, fast, reproducible and good enough to exercise the
dense path of hybrid retrieval in tests and offline runs. Real deployments
swap in ``OpenAIEmbedder`` through configuration.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import httpx
import numpy as np
from numpy.typing import NDArray

from argus.core.errors import ProviderError
from argus.retrieval.text import tokenize

Vector = NDArray[np.float32]


@runtime_checkable
class Embedder(Protocol):
    dimensions: int

    async def embed(self, texts: Sequence[str]) -> Vector: ...


class HashingEmbedder:
    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dimensions, 1.0 if (value >> 63) & 1 else -1.0

    def embed_one(self, text: str) -> Vector:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in itertools.pairwise(tokens)]
        counts: dict[str, int] = {}
        for f in features:
            counts[f] = counts.get(f, 0) + 1
        for feature, count in counts.items():
            idx, sign = self._bucket(feature)
            vec[idx] += sign * (1.0 + np.log(count))
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    async def embed(self, texts: Sequence[str]) -> Vector:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        return np.stack([self.embed_one(t) for t in texts])


class OpenAIEmbedder:
    """Embeddings via any OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(
        self,
        *,
        model: str,
        dimensions: int,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        batch_size: int = 128,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self._batch = batch_size
        self._client = client or httpx.AsyncClient(
            base_url=base_url, headers={"authorization": f"Bearer {api_key}"}, timeout=60
        )

    async def embed(self, texts: Sequence[str]) -> Vector:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch):
            batch = list(texts[start : start + self._batch])
            resp = await self._client.post(
                "/embeddings",
                json={"model": self.model, "input": batch, "dimensions": self.dimensions},
            )
            if resp.status_code >= 400:
                raise ProviderError(f"embeddings: HTTP {resp.status_code}: {resp.text[:200]}")
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            rows.extend(d["embedding"] for d in data)
        arr = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms
