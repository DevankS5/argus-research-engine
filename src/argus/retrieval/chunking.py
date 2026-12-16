"""Sentence-aware sliding-window chunker.

Chunks never split a sentence, because claims are quoted at sentence
granularity downstream; a half sentence is useless as evidence. Window size
and overlap are expressed in (approximate) tokens.
"""

from __future__ import annotations

from argus.core.ids import content_hash
from argus.core.models import Chunk, Document
from argus.retrieval.text import split_sentences


def index_text(chunk: Chunk) -> str:
    """Text used for indexing: title-prefixed so short chunks keep their context."""
    title = chunk.metadata.get("title", "")
    return f"{title}. {chunk.text}" if title else chunk.text


def _approx_tokens(sentence: str) -> int:
    return max(1, len(sentence.split()))


def chunk_document(doc: Document, *, max_tokens: int = 160, overlap: int = 32) -> list[Chunk]:
    # The title is kept out of chunk text (it would fuse with the first
    # sentence and pollute quotes); retrievers index it via chunk metadata.
    body = "\n\n".join(p for p in (doc.summary, doc.body) if p)
    sentences = [s for para in body.split("\n\n") for s in split_sentences(para)]
    if not sentences:
        return []
    chunks: list[Chunk] = []
    window: list[str] = []
    size = 0
    for sentence in sentences:
        n = _approx_tokens(sentence)
        if window and size + n > max_tokens:
            chunks.append(_make(doc, window, len(chunks)))
            # carry trailing sentences forward until the overlap is satisfied
            carried: list[str] = []
            carried_size = 0
            for prev in reversed(window):
                if carried_size >= overlap:
                    break
                carried.insert(0, prev)
                carried_size += _approx_tokens(prev)
            window, size = carried, carried_size
        window.append(sentence)
        size += n
    if window:
        chunks.append(_make(doc, window, len(chunks)))
    return chunks


def _make(doc: Document, sentences: list[str], ordinal: int) -> Chunk:
    text = " ".join(sentences)
    return Chunk(
        id=f"{doc.id}#{ordinal}-{content_hash(text, length=8)}",
        document_id=doc.id,
        text=text,
        ordinal=ordinal,
        metadata={"title": doc.title, "url": str(doc.url), "kind": doc.kind.value},
    )
