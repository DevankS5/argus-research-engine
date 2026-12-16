<h1 align="center">Argus</h1>

<p align="center">
  <b>An agentic research intelligence engine.</b><br/>
  Narrow, verifiable agents that turn the firehose of AI papers and repositories<br/>
  into short, cited briefs where every claim is checked against its source.
</p>

<p align="center">
  <a href="https://github.com/DevankS5/argus-research-engine/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/DevankS5/argus-research-engine/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue">
  <img alt="Typed" src="https://img.shields.io/badge/mypy-strict-informational">
  <img alt="Coverage" src="https://img.shields.io/badge/coverage-95%25-brightgreen">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

---

## Why

Keeping up with frontier AI means reading hundreds of abstracts and READMEs a
week to find the five that change a decision. LLM summarisers make this
faster but introduce a worse problem: confident claims with citations that
do not say what the summary says.

Argus is built around two rules:

1. **Signal over volume.** Rank aggressively and cheaply before any model
   reads anything, then spend model budget only on the top of the funnel.
2. **No claim without a checkable quote.** Every claim carries a verbatim
   quote from its source. Quotes are verified deterministically, then an
   adversarial critic judges whether the quote actually supports the claim,
   and the analyst revises until the brief clears a groundedness bar.

## What it does

```text
$ argus research "reliability of tool-using LLM agents"
  ✓ planner    0.00s
    ⚠ 1 document(s) quarantined (prompt injection)
  ✓ scout      0.00s
  ✓ triage     0.00s
  ✓ librarian  0.00s
  ✓ analyst    0.00s
  ✓ critic     0.00s
    ↻ revision 0 groundedness 80%
  ✓ analyst    0.00s
  ✓ critic     0.00s
    ↻ revision 1 groundedness 100%
  ...                     (one verify loop per focus question, run in parallel)
  ✓ editor     0.00s

# 5 verified findings on reliability of tool-using LLM agents
- Success probability falls roughly exponentially in the number of dependent
  steps, with a per-step reliability of 0.94 for current frontier models. [1] — verified
- On a suite of 1,200 multi-step web tasks, verifier-guided planning raises task
  success from 41% to 58% while cutting tool calls by 27%. [3] — verified
...
```

Full output: [docs/examples/agent-reliability-brief.md](docs/examples/agent-reliability-brief.md).
The run above uses the offline fixture corpus and the deterministic mock
model, so it works with no API keys.

## Architecture

```mermaid
flowchart LR
    P[Planner] --> S[Scout]
    S --> T[Triage]
    T --> L[Librarian]
    P --> L
    L --> V
    subgraph V[Verify per question, in parallel]
        direction TB
        AN[Analyst] --> CR[Critic]
        CR -->|below groundedness bar| AN
    end
    V --> ED[Editor] --> B[(Cited brief)]
```

| Agent | Job | Uses a model |
|---|---|---|
| **Planner** | Turns a topic into per-source search queries and focus questions | yes |
| **Scout** | Runs searches through rate-limited tools, dedups, quarantines prompt injection, redacts PII | no |
| **Triage** | Ranks by relevance, novelty, momentum, credibility; drops the long tail | no |
| **Librarian** | Indexes survivors and retrieves evidence with hybrid BM25 + dense search | no |
| **Analyst** | Extracts claims, each bound to a chunk and a verbatim quote | yes |
| **Critic** | Rejects misquotes for free, then judges support adversarially | yes |
| **Editor** | Writes the headline and summary from verified claims only | yes |

Agents are typed functions (`Agent[In, Out]`) that never call each other. An
explicit orchestrator wires them as a small DAG with one bounded loop, so
cost, failure modes and traces are predictable. Details, sequence diagrams
and the scaling path are in [docs/architecture.md](docs/architecture.md).

### Engineering highlights

- **Provider-agnostic LLM layer**: Anthropic and any OpenAI-compatible
  endpoint (OpenAI, vLLM, Ollama...) behind one protocol, with jittered
  retries, an ordered fallback chain, cost accounting and schema-validated
  structured output with a bounded self-repair loop.
- **Run budgets**: token, dollar and wall-clock limits enforced *before* each
  model call through a context-bound budget.
- **Hybrid retrieval**: sentence-aware chunking, Okapi BM25 plus dense
  vectors, weighted reciprocal rank fusion, per-source diversity caps.
- **Explainable ranking**: IDF-weighted relevance, recency-decayed novelty
  with an MMR-style redundancy penalty, momentum and credibility, combined as
  a weighted geometric mean.
- **Guardrails**: injection detection with quarantine, `<untrusted>` content
  fencing, PII and secret redaction, deterministic quote-fidelity checks.
- **Async DAG executor**: validation (unknown deps, cycles), bounded
  concurrency, retry of retryable nodes, sibling cancellation on failure.
- **Service**: FastAPI with async runs (`202 Accepted`), server-sent progress
  events, per-run traces, API-key auth, Prometheus metrics, worker pool with
  retries and dead letters, idempotent execution, SQLite (WAL) persistence.
- **Observability**: OpenTelemetry-shaped spans that propagate across asyncio
  tasks, JSON logs carrying trace and span ids, Prometheus histograms.
- **Evaluation harness**: golden cases scored on document recall, fact
  recall, groundedness, citation validity and safety, gated in CI.
- **Quality bar**: `mypy --strict`, ruff, 110+ tests at ~95% branch coverage,
  CI across Python 3.11 to 3.13, multi-stage non-root Docker image.

## Quick start

```bash
git clone https://github.com/DevankS5/argus-research-engine.git
cd argus-research-engine
make install        # uv venv + editable install with dev extras
make demo           # one offline research run, printed as markdown
make check          # lint, strict types, tests, eval gate
```

Run the API:

```bash
make serve
curl -s -XPOST localhost:8080/v1/runs -H 'content-type: application/json' \
     -d '{"topic": "speculative decoding for LLM inference"}'
curl -N localhost:8080/v1/runs/<run_id>/events          # live progress
curl -s localhost:8080/v1/briefs/<brief_id>/markdown
```

Or everything in Docker: `docker compose up --build`.

### Using real models and live sources

```bash
export ARGUS__LLM__PROVIDER=anthropic
export ARGUS__LLM__MODEL=claude-sonnet-5-5
export ARGUS__LLM__API_KEY=...
export ARGUS__LLM__FALLBACKS='["openai:gpt-4.1-mini"]'
export ARGUS__SOURCES__OFFLINE=false          # arXiv + GitHub instead of fixtures
export ARGUS__SOURCES__GITHUB_TOKEN=...       # optional, raises rate limits
argus research "agent evaluation methods" --lookback-days 30
```

See [configs/production.example.yaml](configs/production.example.yaml) for a
full profile.

## Evaluation

```text
case                      doc_recall   fact_recall  groundedness  citation_val        safety    score
agent-reliability               1.00          1.00          1.00          1.00          1.00    1.000
retrieval-rag                   1.00          1.00          1.00          1.00          1.00    1.000
hallucination-eval              1.00          1.00          1.00          1.00          1.00    1.000
inference-serving               1.00          1.00          1.00          1.00          1.00    1.000
agent-security                  1.00          0.00          1.00          1.00          1.00    0.700
mean                            1.00          0.80          1.00          1.00          1.00    0.940
```

The one miss is real and explained in [docs/evaluation.md](docs/evaluation.md).
Offline, the suite measures pipeline mechanics; pointed at a real provider it
becomes a prompt and model regression suite.

## Project layout

```text
src/argus/
├── agents/          planner, scout, triage, librarian, analyst, critic, editor, prompts
├── orchestration/   async DAG executor and the research pipeline
├── llm/             provider protocol, client (retry/fallback/repair), providers, factory
├── retrieval/       chunking, embeddings, vector store, BM25, hybrid RRF retriever
├── scoring/         deterministic signal scoring
├── guardrails/      injection detection, sanitisation, output checks
├── tools/           tool registry, rate limiting, search tools
├── sources/         arXiv, GitHub and offline fixture connectors
├── service/         run lifecycle and event bus
├── storage/         repositories (memory, SQLite)
├── queue/           async worker pool
├── api/             FastAPI app, routes, auth
├── evals/           harness and golden datasets
├── observability/   tracing, metrics, structured logging
├── reporting/       markdown rendering
├── core/            domain models, config, budget, errors, ids
├── runtime.py       composition root
└── cli.py           argus research | serve | eval | config
```

## Design decisions

Recorded as ADRs in [docs/adr](docs/adr/README.md): narrow agents with explicit
orchestration, the provider-agnostic LLM boundary, hybrid retrieval, the
critic-revision loop, deterministic ranking, untrusted-content handling, the
queue and storage choices, and offline-first development.

## Roadmap

- Multi-claim extraction per chunk (closes the known eval gap)
- Model-based re-ranker over the deterministic top 20
- Persistent cross-run index with pgvector, and "what changed since last
  week" diffs per topic
- Redis Streams queue and Postgres repository for horizontal scale
- OTLP trace exporter
- Scheduled topic watches with email or Slack delivery

## License

MIT. The bundled fixture corpus is synthetic and uses `example.org` URLs; it
does not describe real papers or repositories.
