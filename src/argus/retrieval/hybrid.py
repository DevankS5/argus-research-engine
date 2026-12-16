"""Hybrid retrieval with weighted reciprocal rank fusion (RRF).

RRF only uses ranks, so it needs no score calibration between BM25 (unbounded)
and cosine similarity ([-1, 1]). After fusion we apply a per-document cap so
one verbose source cannot crowd out the evidence set: diversity of sources is
worth more to a critic than five near-duplicate chunks from one paper.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from argus.core.models import Chunk, Document, ScoredChunk
from argus.observability import get_tracer
from argus.retrieval.chunking import chunk_document, index_text
from argus.retrieval.embeddings import Embedder
from argus.retrieval.lexical import BM25Index
from argus.retrieval.vector_store import VectorStore


def reciprocal_rank_fusion(
    rankings: Sequence[tuple[Sequence[ScoredChunk], float]], *, k: int = 60
) -> list[ScoredChunk]:
    fused: dict[str, float] = defaultdict(float)
    chunks: dict[str, Chunk] = {}
    for ranking, weight in rankings:
        for rank, item in enumerate(ranking):
            fused[item.chunk.id] += weight / (k + rank + 1)
            chunks[item.chunk.id] = item.chunk
    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return [ScoredChunk(chunk=chunks[cid], score=score, retriever="rrf") for cid, score in ordered]


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        *,
        lexical: BM25Index | None = None,
        chunk_tokens: int = 160,
        chunk_overlap: int = 32,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        lexical_weight: float = 1.0,
        max_chunks_per_document: int = 2,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._lexical = lexical or BM25Index()
        self._chunk_tokens = chunk_tokens
        self._chunk_overlap = chunk_overlap
        self._rrf_k = rrf_k
        self._weights = (vector_weight, lexical_weight)
        self._per_doc = max_chunks_per_document

    async def index(self, documents: Sequence[Document]) -> int:
        with get_tracer().span("retrieval.index", documents=len(documents)) as span:
            chunks = [
                c
                for d in documents
                for c in chunk_document(
                    d, max_tokens=self._chunk_tokens, overlap=self._chunk_overlap
                )
            ]
            if not chunks:
                return 0
            vectors = await self._embedder.embed([index_text(c) for c in chunks])
            await self._store.upsert(chunks, vectors)
            self._lexical.add(chunks)
            span.set(chunks=len(chunks))
            return len(chunks)

    async def retrieve(self, query: str, k: int = 8) -> list[ScoredChunk]:
        with get_tracer().span("retrieval.search", k=k) as span:
            pool = max(k * 4, 20)
            qvec = (await self._embedder.embed([query]))[0]
            dense = await self._store.search(qvec, pool)
            lexical = self._lexical.search(query, pool)
            fused = reciprocal_rank_fusion(
                [(dense, self._weights[0]), (lexical, self._weights[1])], k=self._rrf_k
            )
            per_doc: dict[str, int] = defaultdict(int)
            result: list[ScoredChunk] = []
            for item in fused:
                if per_doc[item.chunk.document_id] >= self._per_doc:
                    continue
                per_doc[item.chunk.document_id] += 1
                result.append(item)
                if len(result) == k:
                    break
            span.set(dense=len(dense), lexical=len(lexical), returned=len(result))
            return result
