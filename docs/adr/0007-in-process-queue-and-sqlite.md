# 0007: In-process queue and SQLite, behind protocols

**Status:** Accepted

## Context

Runs take seconds to minutes, so the API must accept work asynchronously.
The obvious production stack (Redis/SQS + Postgres + separate workers) adds
three moving parts before the first user.

## Decision

- `TaskQueue` and `Repository` are protocols. The defaults are an asyncio
  worker pool (bounded concurrency, retries with backoff, dead letters,
  graceful drain) and SQLite in WAL mode via `asyncio.to_thread`.
- Execution is idempotent: a redelivered job for a terminal run is a no-op,
  which is what makes at-least-once queues safe to plug in later.

## Consequences

- One container runs the whole system; `docker compose up` is the full stack.
- A single process is the scaling limit. Horizontal scale means a Redis
  Streams queue and a Postgres repository, both behind the existing
  protocols, plus moving the event bus to Redis pub/sub.
