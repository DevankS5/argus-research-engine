# Architecture Decision Records

Decisions that shape the system, with the context and trade-offs at the time
they were made. New ADRs are append-only; a reversed decision gets a new ADR
that supersedes the old one.

| # | Decision | Status |
|---|----------|--------|
| [0001](0001-narrow-agents-explicit-orchestration.md) | Narrow typed agents, composed by an explicit orchestrator | Accepted |
| [0002](0002-provider-agnostic-llm-boundary.md) | Provider-agnostic LLM boundary with retries, fallback and budgets | Accepted |
| [0003](0003-hybrid-retrieval-rrf.md) | Hybrid BM25 + dense retrieval fused with RRF | Accepted |
| [0004](0004-critic-revision-loop.md) | Bounded critic-revision loop as the verification mechanism | Accepted |
| [0005](0005-deterministic-signal-scoring.md) | Deterministic, explainable signal scoring instead of LLM ranking | Accepted |
| [0006](0006-untrusted-content-handling.md) | Treat every ingested document as untrusted input | Accepted |
| [0007](0007-in-process-queue-and-sqlite.md) | In-process queue and SQLite behind protocols | Accepted |
| [0008](0008-offline-first-mock-provider.md) | Offline-first development with a deterministic mock model | Accepted |
