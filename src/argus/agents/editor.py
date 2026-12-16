"""Editor: verified claims -> executive brief."""

from __future__ import annotations

from dataclasses import dataclass

from argus.agents.base import Agent, AgentContext
from argus.agents.prompts import EDITOR
from argus.agents.schemas import EditorOutput
from argus.core.models import Claim, RankedDocument


@dataclass
class EditorTask:
    topic: str
    claims: list[Claim]
    documents: list[RankedDocument]


class EditorAgent(Agent[EditorTask, EditorOutput]):
    name = "editor"

    async def run(self, payload: EditorTask, ctx: AgentContext) -> EditorOutput:
        if not payload.claims:
            return EditorOutput(
                headline=f"No verified findings on {payload.topic[:120]}",
                summary=(
                    "The engine did not find claims that survived verification in the "
                    "selected time window. Widen the lookback or broaden the topic."
                ),
                open_questions=[],
            )
        return await self.ask(
            ctx,
            EDITOR,
            {
                "topic": payload.topic,
                "claims": [
                    {"statement": c.statement, "confidence": c.confidence} for c in payload.claims
                ],
                "top_sources": [r.document.title for r in payload.documents[:5]],
            },
            EditorOutput,
        )
