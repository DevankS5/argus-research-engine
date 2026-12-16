# 0001: Narrow typed agents, composed by an explicit orchestrator

**Status:** Accepted

## Context

The engine has to turn a topic into a cited brief: plan searches, pull
sources, rank them, retrieve evidence, extract claims, verify them and write
the summary. Two common shapes exist for this:

1. One general agent in a ReAct loop with every tool available.
2. Several narrow agents with fixed contracts, wired together by code.

Option 1 is quick to prototype but hard to test, hard to bound in cost, and
fails in ways that are difficult to attribute. Per-step reliability compounds:
a 20-step loop at 95% per step succeeds about a third of the time.

## Decision

Each agent is a typed function `In -> Out` (`Agent[InT, OutT]`) with one job.
Agents never call each other. The orchestrator (`orchestration/pipeline.py`)
owns the control flow as a small DAG plus one bounded loop.

Seven agents: planner, scout, triage, librarian, analyst, critic, editor.
Only four call a model. Triage and librarian are deterministic on purpose.

## Consequences

- Every agent is unit-testable with a fake context; tests pin contracts
  (for example "the planner never emits a source the request did not allow").
- Traces read like the architecture diagram, one span per agent.
- Swapping a single agent (a better critic, a different ranker) is local.
- Less emergent flexibility than a free-form agent. New behaviours need a new
  node, which is an explicit design step rather than a prompt tweak. We accept
  that in exchange for predictable cost and failure modes.
