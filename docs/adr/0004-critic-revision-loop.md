# 0004: Bounded critic-revision loop for verification

**Status:** Accepted

## Context

The failure that destroys trust in a research tool is a confident claim with
a citation that does not support it. Single-pass generation with "please cite
sources" in the prompt does not prevent it.

## Decision

Verification is layered, cheapest first:

1. **Quote fidelity (deterministic).** Every claim must carry a verbatim
   quote that appears in the cited chunk. The analyst drops claims that fail;
   the critic marks them unsupported without spending a model call.
2. **Adversarial critic (model).** A separate prompt, rewarded for precision,
   labels each claim supported / partial / unsupported with a critique.
3. **Revision.** While groundedness (share of supported claims) is below
   `agents.min_groundedness`, the analyst revises with the critiques. The loop
   is capped at `agents.max_revisions`.

The brief keeps non-supported claims with their verdict and reviewer note,
but only supported claims reach the editor's summary.

## Consequences

- Each extra round costs roughly one analyst and one critic call per
  question. The cap converts a stubborn question into fewer claims, never an
  unbounded bill.
- Groundedness is measurable per run and per eval case.
- A critic sharing the analyst's base model has correlated blind spots. A
  cheaper, different model family for the critic is a config change, and is
  the recommended production setting.
