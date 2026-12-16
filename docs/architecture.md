# Architecture

Argus turns a research topic into a short, cited, verified brief. It is built
as a set of narrow agents composed by an explicit orchestrator, behind a
small HTTP service. This document covers the system view, the request path,
the agent pipeline, and the cross-cutting concerns.

## System context

```mermaid
flowchart LR
    user([Analyst / client]) -->|REST + SSE| api[FastAPI service]
    api --> svc[Run service]
    svc --> q[(Task queue)]
    q --> worker[Worker pool]
    worker --> engine[Research engine]
    engine --> llm[LLM client]
    llm --> p1[Anthropic]
    llm --> p2[OpenAI-compatible]
    llm --> p3[Mock]
    engine --> tools[Tool registry]
    tools --> arxiv[arXiv API]
    tools --> gh[GitHub API]
    tools --> fx[Fixture corpus]
    svc --> repo[(Run / brief store)]
    engine -. spans .-> tracer[Tracer]
    engine -. counters .-> metrics[Metrics /metrics]
```

## Layering

```mermaid
flowchart TB
    subgraph Interface
        API[api/] --- CLI[cli.py]
    end
    subgraph Application
        SVC[service/] --- EVAL[evals/]
    end
    subgraph Orchestration
        PIPE[orchestration/pipeline.py] --- DAG[orchestration/graph.py]
    end
    subgraph Agents
        AG[agents/*]
    end
    subgraph Capabilities
        LLM[llm/] --- RET[retrieval/] --- TOOLS[tools/ + sources/] --- SCORE[scoring/] --- GUARD[guardrails/]
    end
    subgraph Foundation
        CORE[core/: models, config, budget, errors] --- OBS[observability/]
    end
    Interface --> Application --> Orchestration --> Agents --> Capabilities --> Foundation
```

Dependencies only point downward. `runtime.py` is the composition root and
the only module that names concrete implementations; everything else depends
on protocols (`LLMProvider`, `Embedder`, `VectorStore`, `SourceConnector`,
`TaskQueue`, `Repository`).

## Request path

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as API
    participant S as RunService
    participant Q as Queue
    participant E as Engine
    C->>A: POST /v1/runs {topic}
    A->>S: submit(request)
    S->>S: persist Run(status=queued)
    S->>Q: enqueue(research.run)
    A-->>C: 202 Accepted + Location
    C->>A: GET /v1/runs/{id}/events (SSE)
    Q->>S: handle_job
    S->>E: research(request, emit)
    E-->>S: agent.* / verify.round events
    S-->>C: streamed events
    E->>S: PipelineResult(brief, usage, trace_id)
    S->>S: persist Brief, Run(status=succeeded)
    C->>A: GET /v1/briefs/{brief_id}/markdown
```

## Agent pipeline

```mermaid
flowchart LR
    P[Planner<br/><small>LLM</small>] --> S[Scout<br/><small>tools + guardrails</small>]
    S --> T[Triage<br/><small>deterministic</small>]
    T --> L[Librarian<br/><small>hybrid retrieval</small>]
    P --> L
    L --> V
    subgraph V[Verify, per question, in parallel]
        direction TB
        AN[Analyst<br/><small>LLM</small>] --> CR[Critic<br/><small>LLM + quote check</small>]
        CR -->|groundedness below bar,<br/>revisions left| AN
    end
    V --> ED[Editor<br/><small>LLM</small>]
    T --> ED
    ED --> B[(Brief)]
```

| Agent | Input | Output | Model? | Key guarantees |
|---|---|---|---|---|
| Planner | `ResearchRequest` | `ResearchPlan` | yes | Only requested sources; deduped queries; at least one query per source |
| Scout | request + plan | `IngestResult` | no | Bounded fan-out; dedup by id and title; injection quarantine; PII redaction; failed queries reported |
| Triage | topic + documents | ranked documents | no | IDF relevance floor; MMR-style redundancy penalty; explainable scores |
| Librarian | ranked docs + questions | `EvidenceSet` per question | no | Hybrid BM25 + dense with RRF; per-document cap |
| Analyst | evidence (+ critiques) | `Claim[]` | yes | Every claim has a verbatim quote that exists in the cited chunk |
| Critic | claims + chunks | judged claims | yes | Misquotes rejected without a model call; missing judgments default to partial |
| Editor | supported claims | headline, summary, open questions | yes | Sees only verified claims |

## Budgets and failure handling

- **Run budget** (`core/budget.py`): tokens, cost and wall clock, bound to the
  run via a `ContextVar`. `LLMClient` checks it *before* each call using an
  estimate, then charges actual usage. Tools charge tool calls.
- **Transient errors** (`TransientProviderError`, 408/429/5xx, transport) are
  retried with jittered exponential backoff, then the next provider in the
  fallback chain is tried.
- **Structured output** failures trigger up to two repair turns that show the
  model its own validation error.
- **Tool failures** come back as data (`ToolResult.ok=False`) so a partial
  search still produces a brief; failed queries are reported.
- **DAG execution** cancels in-flight siblings on the first fatal error.
- **Jobs** are retried only for retryable errors; others are recorded as a
  failed run with a reason. Execution is idempotent for redelivery.

## Observability

- **Tracing**: OpenTelemetry-shaped spans (`pipeline.run`, `agent.*`,
  `llm.complete`, `tool.invoke`, `retrieval.*`) with token, latency and retry
  attributes. Context propagates across asyncio tasks. Exporters: memory
  (served at `GET /v1/runs/{id}/trace`) and JSONL files.
- **Metrics**: Prometheus exposition at `/metrics`: LLM calls, tokens, cost,
  latency histograms, fallbacks, repairs, tool calls, claim verdicts,
  revisions, quarantines, queue depth, HTTP latency.
- **Logs**: JSON lines with `trace_id` and `span_id` injected, so a log line
  always joins to its trace.

## Data model

All inter-agent messages are frozen pydantic models (`core/models.py`):
`Document`, `Chunk`, `Evidence`, `Claim` (with `Verdict`), `SignalScore`,
`RankedDocument`, `Brief`, `Run`. Model-facing wire formats are separate
(`agents/schemas.py`): flat, forgiving, and translated into domain objects
only after validation and grounding checks.

## Scaling path

| Limit today | Next step | Change surface |
|---|---|---|
| Single process queue | Redis Streams / SQS `TaskQueue` | `queue/`, `api/app.py` |
| SQLite | Postgres `Repository` | `storage/` |
| In-memory event bus | Redis pub/sub | `service/events.py` |
| Exact in-memory vectors per run | pgvector / Qdrant, persistent cross-run index | `retrieval/vector_store.py`, `runtime.py` |
| Hashing embedder | Hosted embedding model | config only |
| JSONL traces | OTLP exporter | `observability/tracing.py` |
