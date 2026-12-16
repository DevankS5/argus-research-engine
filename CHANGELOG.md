# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-16

### Added
- Seven-agent research pipeline (planner, scout, triage, librarian, analyst,
  critic, editor) with a bounded critic-revision loop.
- Provider-agnostic LLM client: Anthropic, OpenAI-compatible and mock
  providers; retries, fallback chain, budgets, structured output repair.
- Hybrid BM25 + dense retrieval with reciprocal rank fusion.
- Deterministic signal scoring with IDF relevance and redundancy penalty.
- Guardrails: injection quarantine, untrusted content fencing, PII redaction,
  quote fidelity checks.
- FastAPI service with async runs, SSE progress, traces, metrics, API keys.
- Evaluation harness with golden cases and a CI gate.
- Docker image, compose stack, CI pipeline, ADRs and runbook.
