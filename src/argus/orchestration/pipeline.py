"""The research pipeline: how the agents are composed.

    plan ──► scout ──► triage ──► librarian ──► verify* ──► edit
                                                  ▲   │
                                                  └───┘  analyst ⇄ critic,
                                                         per question, in parallel

``verify`` is a bounded reflexion loop: the analyst drafts claims, the critic
judges them, and while groundedness is below the configured threshold the
analyst revises with the critic's feedback. Revisions are capped, so a
stubborn question degrades to "fewer claims", never to an unbounded bill.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from argus.agents import (
    AgentContext,
    AnalystAgent,
    AnalystTask,
    CriticAgent,
    EditorAgent,
    EditorTask,
    LibrarianAgent,
    PlannerAgent,
    ScoutAgent,
    TriageAgent,
)
from argus.agents.schemas import EditorOutput, EvidenceSet, IngestResult, ResearchPlan
from argus.core.budget import Budget, bind_budget, reset_budget
from argus.core.models import Brief, Chunk, Claim, RankedDocument, ResearchRequest, Verdict
from argus.observability import get_tracer, metrics
from argus.orchestration.graph import Graph, execute


@dataclass
class QuestionOutcome:
    question: str
    claims: list[Claim]
    revisions: int
    groundedness: float


@dataclass
class PipelineResult:
    brief: Brief
    plan: ResearchPlan
    ingest: IngestResult
    outcomes: list[QuestionOutcome]
    usage: dict[str, float]
    trace_id: str | None
    events: list[dict[str, Any]] = field(default_factory=list)


def _groundedness(claims: list[Claim]) -> float:
    if not claims:
        return 1.0  # nothing asserted, nothing wrong
    return sum(c.verdict is Verdict.SUPPORTED for c in claims) / len(claims)


class ResearchPipeline:
    def __init__(
        self,
        *,
        planner: PlannerAgent | None = None,
        scout: ScoutAgent | None = None,
        triage: TriageAgent | None = None,
        librarian: LibrarianAgent | None = None,
        analyst: AnalystAgent | None = None,
        critic: CriticAgent | None = None,
        editor: EditorAgent | None = None,
    ) -> None:
        self.planner = planner or PlannerAgent()
        self.scout = scout or ScoutAgent()
        self.triage = triage or TriageAgent()
        self.librarian = librarian or LibrarianAgent()
        self.analyst = analyst or AnalystAgent()
        self.critic = critic or CriticAgent()
        self.editor = editor or EditorAgent()

    async def verify_question(self, evidence: EvidenceSet, ctx: AgentContext) -> QuestionOutcome:
        settings = ctx.settings.agents
        chunks: dict[str, Chunk] = {c.id: c for c in evidence.chunks}
        critiques: list[dict[str, str]] = []
        claims: list[Claim] = []
        revisions = 0
        while True:
            drafts = await self.analyst(AnalystTask(evidence, critiques), ctx)
            claims = await self.critic((drafts, chunks), ctx)
            score = _groundedness(claims)
            await ctx.emit(
                "verify.round",
                {"question": evidence.question, "revision": revisions, "groundedness": score},
            )
            if score >= settings.min_groundedness or revisions >= settings.max_revisions:
                break
            critiques = [
                {
                    "chunk_id": c.evidence[0].chunk_id,
                    "statement": c.statement,
                    "verdict": str(c.verdict),
                    "critique": c.critique or "",
                }
                for c in claims
                if c.verdict is not Verdict.SUPPORTED
            ]
            revisions += 1
            metrics.inc("argus_revisions_total")
        return QuestionOutcome(evidence.question, claims, revisions, _groundedness(claims))

    def build_graph(self, request: ResearchRequest, ctx: AgentContext) -> Graph:
        async def plan(_: Mapping[str, Any]) -> ResearchPlan:
            return await self.planner(request, ctx)

        async def scout(r: Mapping[str, Any]) -> IngestResult:
            return await self.scout((request, r["plan"]), ctx)

        async def triage(r: Mapping[str, Any]) -> list[RankedDocument]:
            return await self.triage((request.topic, r["scout"].documents), ctx)

        async def librarian(r: Mapping[str, Any]) -> list[EvidenceSet]:
            return await self.librarian(
                (request.topic, r["triage"], r["plan"].focus_questions), ctx
            )

        async def verify(r: Mapping[str, Any]) -> list[QuestionOutcome]:
            return list(
                await asyncio.gather(*(self.verify_question(ev, ctx) for ev in r["librarian"]))
            )

        async def edit(r: Mapping[str, Any]) -> EditorOutput:
            supported = _dedupe(
                [c for o in r["verify"] for c in o.claims if c.verdict is Verdict.SUPPORTED]
            )
            return await self.editor(EditorTask(request.topic, supported, r["triage"]), ctx)

        return (
            Graph()
            .add("plan", plan, retries=1)
            .add("scout", scout, deps=("plan",))
            .add("triage", triage, deps=("scout",))
            .add("librarian", librarian, deps=("triage", "plan"))
            .add("verify", verify, deps=("librarian",))
            .add("edit", edit, deps=("verify", "triage"), retries=1)
        )

    async def run(
        self, request: ResearchRequest, ctx: AgentContext, *, budget: Budget | None = None
    ) -> PipelineResult:
        budget = budget or Budget(
            max_tokens=ctx.settings.budget.max_tokens,
            max_cost_usd=ctx.settings.budget.max_cost_usd,
            max_seconds=ctx.settings.budget.max_seconds,
        )
        events: list[dict[str, Any]] = []
        upstream = ctx.emit

        async def record(kind: str, data: dict[str, Any]) -> None:
            events.append({"type": kind, **data})
            await upstream(kind, data)

        ctx.emit = record
        token = bind_budget(budget)
        try:
            with get_tracer().span("pipeline.run", run_id=ctx.run_id, topic=request.topic) as span:
                results = await asyncio.wait_for(
                    execute(
                        self.build_graph(request, ctx),
                        max_concurrency=ctx.settings.agents.max_parallel_steps,
                    ),
                    timeout=budget.max_seconds,
                )
                span.set(**budget.usage.as_dict())
                trace_id = span.trace_id
        finally:
            reset_budget(token)
            ctx.emit = upstream

        outcomes: list[QuestionOutcome] = results["verify"]
        editorial: EditorOutput = results["edit"]
        all_claims = _dedupe([c for o in outcomes for c in o.claims])
        brief = Brief(
            run_id=ctx.run_id,
            topic=request.topic,
            headline=editorial.headline,
            summary=editorial.summary,
            claims=tuple(all_claims),
            top_documents=tuple(results["triage"]),
            open_questions=tuple(editorial.open_questions),
        )
        metrics.observe("argus_brief_groundedness", brief.groundedness)
        return PipelineResult(
            brief=brief,
            plan=results["plan"],
            ingest=results["scout"],
            outcomes=outcomes,
            usage=budget.usage.as_dict(),
            trace_id=trace_id,
            events=events,
        )


def _dedupe(claims: list[Claim]) -> list[Claim]:
    """Same quote cited for two questions -> keep the higher-confidence claim."""
    best: dict[str, Claim] = {}
    for claim in claims:
        key = claim.evidence[0].quote.strip().lower()
        if key not in best or claim.confidence > best[key].confidence:
            best[key] = claim
    return sorted(best.values(), key=lambda c: -c.confidence)
