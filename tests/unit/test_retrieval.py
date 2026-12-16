from datetime import UTC, datetime

import numpy as np
import pytest

from argus.core.models import Chunk, Document, ScoredChunk, SourceKind
from argus.retrieval import BM25Index, HashingEmbedder, HybridRetriever, InMemoryVectorStore
from argus.retrieval.chunking import chunk_document
from argus.retrieval.hybrid import reciprocal_rank_fusion


def doc(i: int, summary: str, title: str = "") -> Document:
    return Document(
        id=f"d{i}",
        kind=SourceKind.PAPER,
        title=title or f"Doc {i}",
        url=f"https://example.org/{i}",
        summary=summary,
        source="test",
        published_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def chunk(cid: str, text: str, doc_id: str = "d") -> Chunk:
    return Chunk(id=cid, document_id=doc_id, text=text, ordinal=0)


def test_chunker_respects_sentence_boundaries_and_overlap() -> None:
    sentences = [f"Sentence number {i} has exactly seven words." for i in range(20)]
    chunks = chunk_document(doc(1, " ".join(sentences)), max_tokens=30, overlap=8)
    assert len(chunks) > 3
    for c in chunks:
        assert c.text.endswith(".")
        assert "Doc 1" not in c.text  # titles stay in metadata
    # consecutive chunks share at least one sentence
    assert set(chunks[0].text.split(". ")) & set(chunks[1].text.split(". "))
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_chunker_is_deterministic() -> None:
    d = doc(1, "Alpha beta gamma. Delta epsilon zeta.")
    assert chunk_document(d) == chunk_document(d)


async def test_hashing_embedder_is_normalised_and_deterministic() -> None:
    emb = HashingEmbedder(64)
    a, b = await emb.embed(["speculative decoding latency", "speculative decoding latency"])
    assert np.allclose(a, b)
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    similar = float(emb.embed_one("speculative decoding") @ emb.embed_one("decoding speculative"))
    unrelated = float(emb.embed_one("speculative decoding") @ emb.embed_one("protein folding"))
    assert similar > unrelated


async def test_vector_store_upsert_is_idempotent_and_search_is_ordered() -> None:
    emb = HashingEmbedder(64)
    store = InMemoryVectorStore(64)
    chunks = [chunk("a", "retrieval augmented generation"), chunk("b", "graph neural networks")]
    vectors = await emb.embed([c.text for c in chunks])
    await store.upsert(chunks, vectors)
    await store.upsert(chunks, vectors)
    assert len(store) == 2
    hits = await store.search(emb.embed_one("retrieval augmented generation"), k=2)
    assert [h.chunk.id for h in hits] == ["a", "b"]
    assert hits[0].score >= hits[1].score


async def test_vector_store_rejects_wrong_dimensions() -> None:
    store = InMemoryVectorStore(8)
    with pytest.raises(ValueError, match="8-d"):
        await store.upsert([chunk("a", "x")], np.zeros((1, 4), dtype=np.float32))


def test_bm25_prefers_rare_exact_terms() -> None:
    index = BM25Index()
    index.add(
        [
            chunk("1", "Models improve with more data and more compute."),
            chunk("2", "FlashAttention-3 reduces memory traffic for attention kernels."),
            chunk("3", "Attention is a core component of transformer models."),
        ]
    )
    hits = index.search("flashattention-3 memory", k=3)
    assert hits[0].chunk.id == "2"
    assert index.search("", k=3) == []


def test_rrf_rewards_agreement_between_rankers() -> None:
    a, b, c = chunk("a", "a"), chunk("b", "b"), chunk("c", "c")
    dense = [ScoredChunk(chunk=x, score=1, retriever="dense") for x in (a, b, c)]
    lexical = [ScoredChunk(chunk=x, score=1, retriever="bm25") for x in (b, c, a)]
    fused = reciprocal_rank_fusion([(dense, 1.0), (lexical, 1.0)], k=60)
    assert fused[0].chunk.id == "b"
    assert {f.chunk.id for f in fused} == {"a", "b", "c"}


async def test_hybrid_retriever_caps_chunks_per_document() -> None:
    long_summary = " ".join(f"Speculative decoding result {i} improves latency." for i in range(30))
    docs = [doc(1, long_summary), doc(2, "Speculative decoding also helps code models.")]
    emb = HashingEmbedder(128)
    retriever = HybridRetriever(
        emb, InMemoryVectorStore(128), chunk_tokens=20, chunk_overlap=4, max_chunks_per_document=2
    )
    assert await retriever.index(docs) > 3
    hits = await retriever.retrieve("speculative decoding latency", k=5)
    per_doc: dict[str, int] = {}
    for h in hits:
        per_doc[h.chunk.document_id] = per_doc.get(h.chunk.document_id, 0) + 1
    assert max(per_doc.values()) <= 2
    assert "d2" in per_doc
