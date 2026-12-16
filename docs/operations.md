# Operations

## Configuration

Precedence, highest first: `ARGUS__SECTION__KEY` environment variables, the
YAML file named by `ARGUS_CONFIG`, built-in defaults. Run `argus config` to
print the effective configuration (secrets masked).

Production guards: `environment: prod` refuses to start with the mock model
or without at least one API key.

## Running

```bash
argus serve                     # API on :8080
docker compose up --build       # API + persistent volume
docker compose --profile observability up   # adds Prometheus on :9090
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/healthz` | liveness |
| GET | `/readyz` | readiness and queue depth |
| GET | `/metrics` | Prometheus metrics |
| POST | `/v1/runs` | submit a topic, returns 202 and the run |
| GET | `/v1/runs` | list runs (`?status=`) |
| GET | `/v1/runs/{id}` | run status, usage, brief id |
| POST | `/v1/runs/{id}/cancel` | cancel a queued or running run |
| GET | `/v1/runs/{id}/events` | server-sent events for live progress |
| GET | `/v1/runs/{id}/trace` | spans for the run |
| GET | `/v1/briefs/{id}` | brief as JSON |
| GET | `/v1/briefs/{id}/markdown` | brief as Markdown |

`/v1/*` requires `X-API-Key` when `api.api_keys` is set.

## Signals to alert on

| Metric | Meaning | Suggested alert |
|---|---|---|
| `argus_llm_errors_total` | provider errors by task | rate spike vs. baseline |
| `argus_llm_fallbacks_total` | primary provider unavailable | any sustained rate |
| `argus_llm_repairs_total` | model output failing schema | rising share of calls (prompt or model drift) |
| `argus_claim_verdicts_total{verdict="unsupported"}` | hallucination pressure | share above 20% |
| `argus_documents_quarantined_total` | injection attempts | sudden increase |
| `argus_jobs_total{outcome="dead"}` | runs failing permanently | any |
| `argus_queue_depth` | backlog | above worker capacity for 5 minutes |

## Runbook

- **Runs stuck in `queued`**: check `/readyz` queue depth and worker logs; the
  in-process queue does not survive restarts, so resubmit after a crash.
- **Briefs with few claims**: inspect `GET /v1/runs/{id}/trace` for
  `agent.critic` spans and verdict counts; check `triage.filtered` events for
  an over-aggressive relevance floor.
- **Cost spikes**: `argus_llm_tokens_total` by `task` shows which agent;
  lower `agents.max_revisions` or `retrieval.top_k`, or tighten `budget.*`.
