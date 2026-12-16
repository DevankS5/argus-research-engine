"""Triage: rank documents by signal and keep only the top of the funnel.

Deliberately model-free. Ranking runs on every document and must be cheap,
deterministic and explainable.
"""

from __future__ import annotations

from argus.agents.base import Agent, AgentContext
from argus.core.models import Document, RankedDocument
from argus.scoring import SignalScorer


class TriageAgent(Agent[tuple[str, list[Document]], list[RankedDocument]]):
    name = "triage"

    def __init__(self, scorer: SignalScorer | None = None) -> None:
        super().__init__()
        self._scorer = scorer or SignalScorer()

    async def run(
        self, payload: tuple[str, list[Document]], ctx: AgentContext
    ) -> list[RankedDocument]:
        topic, documents = payload
        ranked = self._scorer.rank(topic, documents)
        floor = ctx.settings.agents.triage_min_relevance
        kept = [r for r in ranked if r.score.relevance >= floor]
        await ctx.emit(
            "triage.filtered",
            {"candidates": len(ranked), "kept": min(len(kept), ctx.settings.agents.triage_top_n)},
        )
        return kept[: ctx.settings.agents.triage_top_n]
