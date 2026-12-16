# 0005: Deterministic signal scoring

**Status:** Accepted

## Context

The engine's purpose is signal over volume: from dozens to hundreds of
candidates, surface the handful worth an expert's attention. Ranking runs
on every ingested document.

## Decision

Score each document on four explainable axes in [0, 1]:

- **relevance**: IDF-weighted topic coverage plus a saturating TF bonus. IDF
  is computed over the candidate set, so terms common to the whole feed carry
  little weight.
- **novelty**: recency (exponential half-life) times dissimilarity to
  higher-ranked documents, an MMR-style redundancy penalty.
- **momentum**: recent stars relative to total for repositories, citations for
  papers.
- **credibility**: venue score for papers, log-stars for repositories.

The composite is a weighted geometric mean, so one weak axis drags the score
down. Triage drops documents below `agents.triage_min_relevance` and keeps the
top `agents.triage_top_n`.

## Consequences

- Zero model cost, deterministic, unit-testable, and every rank is
  explainable in the brief's source table.
- Misses semantic relevance that does not share vocabulary with the topic.
  A model-based re-ranker over the top 20 is a planned extension; the
  deterministic pass stays as the cheap first stage.
