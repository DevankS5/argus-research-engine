from __future__ import annotations

from typing import Any

import pytest

from argus.agents import AnalystAgent, AnalystTask, CriticAgent, PlannerAgent, ScoutAgent
from argus.agents.schemas import EvidenceSet, ResearchPlan, SubQuery
from argus.core.models import Chunk, Claim, Evidence, ResearchRequest, SourceKind, Verdict
from argus.llm.providers.mock import MockProvider
from argus.runtime import Engine


def ctx_with(engine: Engine, handlers: dict[str, Any] | None = None):  # type: ignore[no-untyped-def]
    ctx = engine.context("run_test")
    if handlers:
        ctx.llm._providers[0] = MockProvider(handlers=handlers)
    return ctx


async def test_planner_enforces_requested_sources(engine: Engine) -> None:
    def rogue_plan(_: dict[str, Any]) -> dict[str, Any]:
        return {
            "queries": [
                {"source": "news", "text": "should be dropped"},
                {"source": "paper", "text": "agents"},
                {"source": "paper", "text": "AGENTS "},
            ],
            "focus_questions": ["Q1?", "Q1?", "  "],
        }

    request = ResearchRequest(topic="agents", sources=(SourceKind.PAPER, SourceKind.REPOSITORY))
    plan = await PlannerAgent()(request, ctx_with(engine, {"planner": rogue_plan}))
    assert [(q.source, q.text) for q in plan.queries] == [
        (SourceKind.PAPER, "agents"),
        (SourceKind.REPOSITORY, "agents"),
    ]
    assert plan.focus_questions == ["Q1?"]


async def test_scout_dedups_and_quarantines_injected_documents(engine: Engine) -> None:
    plan = ResearchPlan(
        queries=[
            SubQuery(source=SourceKind.REPOSITORY, text="prompt injection agents"),
            SubQuery(source=SourceKind.REPOSITORY, text="agents security"),
        ],
        focus_questions=["q"],
    )
    request = ResearchRequest(topic="agent security")
    result = await ScoutAgent()((request, plan), ctx_with(engine))
    ids = [d.id for d in result.documents]
    assert len(ids) == len(set(ids))
    assert "fixture:repo-05" in result.quarantined
    assert "fixture:repo-05" not in ids


async def test_scout_reports_failed_queries(engine: Engine) -> None:
    plan = ResearchPlan(
        queries=[SubQuery(source=SourceKind.NEWS, text="x y")], focus_questions=["q"]
    )
    result = await ScoutAgent()((ResearchRequest(topic="anything"), plan), ctx_with(engine))
    assert result.failed_queries == ["x y"]
    assert result.documents == []


def _chunk() -> Chunk:
    return Chunk(
        id="c1",
        document_id="d1",
        text="Median latency falls by 2.1x at unchanged output quality. Code is slower.",
        ordinal=0,
        metadata={"url": "https://example.org/d1", "title": "T"},
    )


async def test_analyst_drops_claims_with_fabricated_quotes(engine: Engine) -> None:
    def analyst(_: dict[str, Any]) -> dict[str, Any]:
        return {
            "claims": [
                {
                    "statement": "Latency halves.",
                    "chunk_id": "c1",
                    "quote": "Median latency falls by 2.1x at unchanged output quality.",
                    "confidence": 0.9,
                },
                {
                    "statement": "Made up.",
                    "chunk_id": "c1",
                    "quote": "Latency falls by 10x for everyone.",
                    "confidence": 0.9,
                },
                {
                    "statement": "Wrong chunk.",
                    "chunk_id": "nope",
                    "quote": "Median latency falls by 2.1x.",
                    "confidence": 0.9,
                },
            ]
        }

    task = AnalystTask(EvidenceSet(question="q", chunks=[_chunk()]))
    claims = await AnalystAgent()(task, ctx_with(engine, {"analyst": analyst}))
    assert [c.statement for c in claims] == ["Latency halves."]
    assert str(claims[0].evidence[0].url) == "https://example.org/d1"


async def test_analyst_skips_model_when_no_evidence(engine: Engine) -> None:
    ctx = ctx_with(engine)
    assert await AnalystAgent()(AnalystTask(EvidenceSet(question="q", chunks=[])), ctx) == []
    assert ctx.llm.primary.calls == []  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("judgment", "expected"),
    [
        ({"verdict": "supported", "critique": ""}, Verdict.SUPPORTED),
        ({"verdict": "partial", "critique": "overstated"}, Verdict.PARTIAL),
        (None, Verdict.PARTIAL),  # critic forgot the claim -> conservative default
    ],
)
async def test_critic_applies_judgments(
    engine: Engine, judgment: dict[str, str] | None, expected: Verdict
) -> None:
    chunk = _chunk()
    claim = Claim(
        statement="Median latency falls by 2.1x.",
        confidence=0.8,
        evidence=(
            Evidence(
                document_id="d1",
                chunk_id="c1",
                quote="Median latency falls by 2.1x at unchanged output quality.",
                url="https://example.org/d1",
            ),
        ),
    )

    def critic(data: dict[str, Any]) -> dict[str, Any]:
        if judgment is None:
            return {"judgments": []}
        return {"judgments": [{"claim_id": data["claims"][0]["claim_id"], **judgment}]}

    [reviewed] = await CriticAgent()(([claim], {"c1": chunk}), ctx_with(engine, {"critic": critic}))
    assert reviewed.verdict is expected


async def test_critic_rejects_misquotes_without_calling_model(engine: Engine) -> None:
    claim = Claim(
        statement="x" * 10,
        confidence=0.5,
        evidence=(
            Evidence(
                document_id="d1",
                chunk_id="c1",
                quote="This sentence is not in the chunk.",
                url="https://example.org/d1",
            ),
        ),
    )
    ctx = ctx_with(engine)
    [reviewed] = await CriticAgent()(([claim], {"c1": _chunk()}), ctx)
    assert reviewed.verdict is Verdict.UNSUPPORTED
    assert ctx.llm.primary.calls == []  # type: ignore[attr-defined]
