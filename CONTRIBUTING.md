# Contributing

## Setup

```bash
make install
pre-commit install
```

## Workflow

1. Branch from `main`.
2. Keep changes small and focused; one behavioural change per commit.
3. `make check` must pass (ruff, `mypy --strict`, tests with coverage, eval gate).
4. Behaviour changes to an agent or prompt need an eval run in the PR
   description. Prompt edits must bump the template `version`.
5. Architectural changes need an ADR in `docs/adr/`.

## Conventions

- Agents are typed `Agent[In, Out]` and never call each other.
- Concrete implementations are only referenced from `runtime.py`.
- Cross-module data is a pydantic model, never a raw dict.
- Errors crossing a module boundary subclass `ArgusError`; set `retryable`
  when a retry can succeed.
- New metrics are prefixed `argus_` and documented in `docs/operations.md`.
