from __future__ import annotations

from typing import Any

import pytest

from argus.core.budget import Budget
from argus.core.errors import BudgetExceededError
from argus.core.models import ResearchRequest, Verdict
from argus.observability.tracing import InMemoryExporter
from argus.runtime import Engine

pytestmark = pytest.mark.integration


async def test_end_to_end_produces_grounded_cited_brief(
    engine: Engine, fresh_observability: InMemoryExporter
) -> None:
    events: list[tuple[str, dict[str, Any]]] = []

    async def sink(kind: str, data: dict[str, Any]) -> None:
        events.append((kind, data))

    result = await engine.research(
        ResearchRequest(topic="reliability of tool-using LLM agents"), emit=sink
    )
    brief = result.brief

    assert brief.claims, "expected at least one claim"
    assert brief.groundedness >= engine.settings.agents.min_groundedness
    ranked_urls = {str(r.document.url) for r in brief.top_documents}
    for claim in brief.claims:
        assert claim.verdict is not None
        assert all(str(e.url) in ranked_urls for e in claim.evidence)
    assert "fixture:repo-05" in result.ingest.quarantined

    # the mock overstates once per question; the critic must force a revision
    assert all(o.revisions == 1 for o in result.outcomes)
    assert not any(c.statement.startswith("It is now firmly established") for c in brief.claims)

    agents = [d["agent"] for k, d in events if k == "agent.finished"]
    for name in ("planner", "scout", "triage", "librarian", "analyst", "critic", "editor"):
        assert name in agents

    spans = fresh_observability.spans(result.trace_id)
    names = {s.name for s in spans}
    assert {"pipeline.run", "agent.planner", "llm.complete", "tool.invoke"} <= names
    assert result.usage["llm_calls"] > 0 and result.usage["tool_calls"] > 0


async def test_revision_loop_is_bounded(engine: Engine) -> None:
    engine.settings.agents.min_groundedness = 1.01  # unattainable
    engine.settings.agents.max_revisions = 2
    result = await engine.research(ResearchRequest(topic="hybrid retrieval rag"))
    assert all(o.revisions == 2 for o in result.outcomes)


async def test_budget_exhaustion_aborts_the_run(engine: Engine) -> None:
    ctx = engine.context()
    tiny = Budget(max_tokens=500, max_cost_usd=1.0, max_seconds=60)
    with pytest.raises(BudgetExceededError):
        await engine.pipeline.run(ResearchRequest(topic="agents"), ctx, budget=tiny)


async def test_irrelevant_topic_yields_honest_empty_brief(engine: Engine) -> None:
    result = await engine.research(ResearchRequest(topic="medieval tapestry weaving"))
    assert result.brief.claims == ()
    assert result.brief.headline.startswith("No verified findings")
    assert all(c.verdict is not Verdict.UNSUPPORTED for c in result.brief.claims)
