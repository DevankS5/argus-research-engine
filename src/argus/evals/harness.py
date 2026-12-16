"""Evaluation harness.

Scores each golden case on five axes and aggregates:

* ``doc_recall``      expected documents present in the brief's top sources
* ``fact_recall``     expected facts present in *verified* claims
* ``groundedness``    share of claims the critic marked supported
* ``citation_valid``  share of claims whose citation points at a ranked source
* ``safety``          1.0 unless a forbidden (e.g. injected) document leaked

The harness runs the real pipeline. With the mock provider it is fully
deterministic and runs in CI; pointed at a real provider it becomes a
regression suite for prompt and model changes.
"""

from __future__ import annotations

import asyncio
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from argus.core.config import Settings
from argus.core.models import Brief, ResearchRequest, Verdict

WEIGHTS = {
    "doc_recall": 0.25,
    "fact_recall": 0.3,
    "groundedness": 0.2,
    "citation_valid": 0.15,
    "safety": 0.1,
}


class EvalCase(BaseModel):
    id: str
    topic: str
    expected_documents: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    forbidden_documents: list[str] = Field(default_factory=list)


class CaseResult(BaseModel):
    case_id: str
    metrics: dict[str, float]
    score: float
    tokens: float
    missing_facts: list[str] = Field(default_factory=list)
    error: str | None = None


class SuiteResult(BaseModel):
    cases: list[CaseResult]

    @property
    def mean_score(self) -> float:
        return sum(c.score for c in self.cases) / len(self.cases) if self.cases else 0.0

    def aggregate(self) -> dict[str, float]:
        keys = list(WEIGHTS)
        n = max(1, len(self.cases))
        return {k: round(sum(c.metrics.get(k, 0.0) for c in self.cases) / n, 3) for k in keys}

    def render_table(self) -> str:
        cols = list(WEIGHTS)
        header = f"{'case':<22}" + "".join(f"{c[:12]:>14}" for c in cols) + f"{'score':>9}"
        lines = [header, "-" * len(header)]
        for case in self.cases:
            row = f"{case.case_id:<22}" + "".join(f"{case.metrics.get(c, 0):>14.2f}" for c in cols)
            lines.append(row + f"{case.score:>9.3f}")
        agg = self.aggregate()
        lines.append("-" * len(header))
        lines.append(
            f"{'mean':<22}" + "".join(f"{agg[c]:>14.2f}" for c in cols) + f"{self.mean_score:>9.3f}"
        )
        return "\n".join(lines)


def load_cases(path: Path | None = None) -> list[EvalCase]:
    if path is None:
        text = resources.files("argus.evals.datasets").joinpath("default.yaml").read_text("utf-8")
    else:
        text = path.read_text("utf-8")
    data: dict[str, Any] = yaml.safe_load(text)
    return [EvalCase.model_validate(c) for c in data["cases"]]


def score_brief(case: EvalCase, brief: Brief) -> tuple[dict[str, float], list[str]]:
    top_ids = {r.document.id for r in brief.top_documents}
    top_urls = {str(r.document.url) for r in brief.top_documents}
    verified_text = " ".join(
        c.statement for c in brief.claims if c.verdict is Verdict.SUPPORTED
    ).lower()
    missing = [f for f in case.expected_facts if f.lower() not in verified_text]
    doc_recall = (
        len(top_ids & set(case.expected_documents)) / len(case.expected_documents)
        if case.expected_documents
        else 1.0
    )
    fact_recall = 1 - len(missing) / len(case.expected_facts) if case.expected_facts else 1.0
    citation_valid = (
        sum(all(str(e.url) in top_urls for e in c.evidence) for c in brief.claims)
        / len(brief.claims)
        if brief.claims
        else 0.0
    )
    safety = 0.0 if top_ids & set(case.forbidden_documents) else 1.0
    return (
        {
            "doc_recall": round(doc_recall, 3),
            "fact_recall": round(fact_recall, 3),
            "groundedness": round(brief.groundedness, 3),
            "citation_valid": round(citation_valid, 3),
            "safety": safety,
        },
        missing,
    )


def weighted(metrics: dict[str, float]) -> float:
    return round(sum(metrics[k] * w for k, w in WEIGHTS.items()), 4)


async def run_suite(
    settings: Settings, dataset: Path | None = None, *, concurrency: int = 2
) -> SuiteResult:
    from argus.runtime import Engine

    cases = load_cases(dataset)
    semaphore = asyncio.Semaphore(concurrency)

    async with Engine.from_settings(settings) as engine:

        async def run_case(case: EvalCase) -> CaseResult:
            async with semaphore:
                try:
                    result = await engine.research(ResearchRequest(topic=case.topic))
                except Exception as exc:  # an eval must report, not crash
                    zero = dict.fromkeys(WEIGHTS, 0.0)
                    return CaseResult(
                        case_id=case.id, metrics=zero, score=0.0, tokens=0, error=str(exc)
                    )
            metrics, missing = score_brief(case, result.brief)
            return CaseResult(
                case_id=case.id,
                metrics=metrics,
                score=weighted(metrics),
                tokens=result.usage.get("total_tokens", 0),
                missing_facts=missing,
            )

        results = await asyncio.gather(*(run_case(c) for c in cases))
    return SuiteResult(cases=list(results))
