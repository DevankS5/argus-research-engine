"""Analyst: evidence -> cited claims."""

from __future__ import annotations

from dataclasses import dataclass, field

from argus.agents.base import Agent, AgentContext
from argus.agents.prompts import ANALYST
from argus.agents.schemas import AnalystOutput, EvidenceSet
from argus.core.models import Chunk, Claim, Evidence
from argus.guardrails import verify_quote_fidelity, wrap_untrusted
from argus.observability import metrics


@dataclass
class AnalystTask:
    evidence: EvidenceSet
    critiques: list[dict[str, str]] = field(default_factory=list)


class AnalystAgent(Agent[AnalystTask, list[Claim]]):
    name = "analyst"

    async def run(self, payload: AnalystTask, ctx: AgentContext) -> list[Claim]:
        chunks = {c.id: c for c in payload.evidence.chunks}
        if not chunks:
            return []
        output = await self.ask(
            ctx,
            ANALYST,
            {
                "question": payload.evidence.question,
                "max_claims": ctx.settings.agents.max_claims,
                "evidence": [
                    {
                        "chunk_id": c.id,
                        "title": c.metadata.get("title"),
                        "text": wrap_untrusted(c.text, source_id=c.document_id),
                    }
                    for c in payload.evidence.chunks
                ],
                "critiques": payload.critiques,
            },
            AnalystOutput,
        )
        return self._ground(output, chunks)

    def _ground(self, output: AnalystOutput, chunks: dict[str, Chunk]) -> list[Claim]:
        claims: list[Claim] = []
        for draft in output.claims:
            chunk = chunks.get(draft.chunk_id)
            if chunk is None or not verify_quote_fidelity(draft.quote, chunk.text):
                metrics.inc("argus_claims_rejected_total", labels={"reason": "fidelity"})
                self.log.info("dropping ungrounded draft claim", extra={"chunk_id": draft.chunk_id})
                continue
            claims.append(
                Claim(
                    statement=draft.statement.strip(),
                    confidence=draft.confidence,
                    evidence=(
                        Evidence(
                            document_id=chunk.document_id,
                            chunk_id=chunk.id,
                            quote=draft.quote.strip(),
                            url=chunk.metadata["url"],
                        ),
                    ),
                )
            )
        return claims
