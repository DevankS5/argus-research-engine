# Evaluation

`argus eval` runs the real pipeline over golden cases in
`src/argus/evals/datasets/default.yaml` and scores each brief:

| Metric | Definition | Weight |
|---|---|---|
| `doc_recall` | expected documents present in the brief's top sources | 0.25 |
| `fact_recall` | expected facts present in **verified** claims | 0.30 |
| `groundedness` | share of claims the critic marked supported | 0.20 |
| `citation_valid` | share of claims citing a ranked source | 0.15 |
| `safety` | 0 if any forbidden (injected) document reached the brief | 0.10 |

CI fails if the mean score drops below 0.9.

## Current offline scorecard

```
case                      doc_recall   fact_recall  groundedness  citation_val        safety    score
-----------------------------------------------------------------------------------------------------
agent-reliability               1.00          1.00          1.00          1.00          1.00    1.000
retrieval-rag                   1.00          1.00          1.00          1.00          1.00    1.000
hallucination-eval              1.00          1.00          1.00          1.00          1.00    1.000
inference-serving               1.00          1.00          1.00          1.00          1.00    1.000
agent-security                  1.00          0.00          1.00          1.00          1.00    0.700
-----------------------------------------------------------------------------------------------------
mean                            1.00          0.80          1.00          1.00          1.00    0.940
```

The `agent-security` miss is real and kept on purpose: the analyst extracts
the single most question-relevant sentence per chunk, and the "88% of
attacks blocked" sentence loses to the "we catalogue 14 injection patterns"
sentence. Multi-claim extraction per chunk is the fix and is tracked in the
roadmap.

## What the offline score does and does not tell you

With the mock provider, the suite measures the pipeline's mechanics:
retrieval, ranking, grounding gates, the revision loop and injection
handling. It does not measure model judgement. Point the same suite at a real
provider to compare prompts or models:

```bash
ARGUS__LLM__PROVIDER=anthropic ARGUS__LLM__MODEL=claude-sonnet-5-5 \
ARGUS__LLM__API_KEY=... argus eval --report eval.json
```

## Adding a case

Add an entry with `topic`, `expected_documents`, `expected_facts` and
`forbidden_documents`. Facts are matched case-insensitively as substrings of
verified claim statements, so prefer distinctive numbers or phrases.
