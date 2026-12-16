# 0002: Provider-agnostic LLM boundary

**Status:** Accepted

## Context

Model quality, price and availability change monthly. Hard-wiring a vendor
SDK into agents makes every change a refactor and makes outages fatal.

## Decision

- `LLMProvider` is a two-method protocol (`complete`, `aclose`). Providers are
  thin HTTP transports: Anthropic Messages, OpenAI-compatible Chat Completions
  (which also covers vLLM, Ollama and most hosted open-weight endpoints), and a
  deterministic mock.
- `LLMClient` is the only thing agents see. It owns:
  - budget pre-checks before spending,
  - retries with capped exponential backoff and full jitter for transient
    errors (408/429/5xx/transport),
  - an ordered fallback chain across providers,
  - usage and cost accounting into the run budget, metrics and spans,
  - structured output with schema validation and a bounded repair loop.
- We call HTTP APIs with `httpx` rather than vendor SDKs to keep the surface
  small and the failure classification under our control.

## Consequences

- A provider is ~60 lines and trivially mockable with `respx`.
- Fallback is configuration (`llm.fallbacks: [openai:gpt-4.1-mini]`).
- Provider-specific features (native tool calling, prompt caching) need an
  explicit extension of the request type rather than leaking through.
