# 0008: Offline-first development with a deterministic mock model

**Status:** Accepted

## Context

Agent systems are usually tested against live models, which makes tests slow,
flaky, costly and impossible to run in CI without secrets.

## Decision

- Ship a rule-based `MockProvider` that understands each agent task's input
  and produces realistic, schema-valid output. It deliberately overstates one
  claim on the first analyst pass so the critic-revision loop is exercised.
- Ship a synthetic fixture corpus (clearly marked, `example.org` URLs) and a
  `FixtureConnector`, enabled by `sources.offline: true`.
- The evaluation harness runs the real pipeline over golden cases with this
  setup in CI and gates merges on the score.

## Consequences

- `pytest` covers the full pipeline in about two seconds with no network.
- The eval score in CI measures pipeline mechanics (retrieval, ranking,
  grounding, safety), not model quality. Pointing the same suite at a real
  provider turns it into a prompt and model regression suite.
