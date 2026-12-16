"""Planner: topic -> search plan + focus questions."""

from __future__ import annotations

from argus.agents.base import Agent, AgentContext
from argus.agents.prompts import PLANNER
from argus.agents.schemas import ResearchPlan, SubQuery
from argus.core.models import ResearchRequest


class PlannerAgent(Agent[ResearchRequest, ResearchPlan]):
    name = "planner"

    async def run(self, payload: ResearchRequest, ctx: AgentContext) -> ResearchPlan:
        plan = await self.ask(
            ctx,
            PLANNER,
            {
                "topic": payload.topic,
                "available_sources": [s.value for s in payload.sources],
                "lookback_days": payload.lookback_days,
            },
            ResearchPlan,
        )
        return self._enforce(plan, payload)

    @staticmethod
    def _enforce(plan: ResearchPlan, request: ResearchRequest) -> ResearchPlan:
        """Models drift; the plan we execute must respect the request regardless."""
        allowed = set(request.sources)
        seen: set[tuple[str, str]] = set()
        queries: list[SubQuery] = []
        for q in plan.queries:
            key = (q.source.value, q.text.strip().lower())
            if q.source in allowed and key not in seen:
                seen.add(key)
                queries.append(q)
        for source in request.sources:
            if not any(q.source is source for q in queries):
                queries.append(SubQuery(source=source, text=request.topic))
        questions = list(dict.fromkeys(q.strip() for q in plan.focus_questions if q.strip()))
        return ResearchPlan(
            queries=queries,
            focus_questions=questions
            or [f"What are the key recent developments in {request.topic}?"],
            rationale=plan.rationale,
        )
