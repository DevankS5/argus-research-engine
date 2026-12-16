# 0003: Hybrid BM25 + dense retrieval with reciprocal rank fusion

**Status:** Accepted

## Context

Research text is full of rare, exact tokens: model names, benchmark names,
library names, numbers. Dense embeddings blur those; lexical search misses
paraphrase. The two scores live on different scales and cannot be added.

## Decision

- Index every chunk twice: a vector store (`VectorStore` protocol, exact
  in-memory matrix by default) and an Okapi BM25 index.
- Fuse with weighted reciprocal rank fusion, which uses ranks only and needs
  no calibration.
- Cap chunks per document after fusion so a single verbose source cannot
  crowd out the evidence set.
- Chunk on sentence boundaries; titles are indexed through metadata, not
  embedded in chunk text, so quotes stay clean.

## Consequences

- Robust recall across both query styles with no tuning.
- The in-memory store is exact and fast up to roughly 10^5 chunks per run.
  Beyond that, a pgvector/Qdrant implementation of the same protocol is a
  drop-in change in `runtime.py`.
- The default `HashingEmbedder` is deterministic and free but not semantic;
  production config selects a real embedding model.
