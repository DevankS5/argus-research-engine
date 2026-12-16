"""Critic: adversarial verification of claims against their evidence."""

from __future__ import annotations

from argus.agents.base import Agent, AgentContext
from argus.agents.prompts import CRITIC
from argus.agents.schemas import CriticOutput
from argus.core.models import Chunk, Claim, Verdict
from argus.guardrails import verify_quote_fidelity
from argus.observability import metrics


class CriticAgent(Agent[tuple[list[Claim], dict[str, Chunk]], list[Claim]]):
    name = "critic"

    async def run(
        self, payload: tuple[list[Claim], dict[str, Chunk]], ctx: AgentContext
    ) -> list[Claim]:
        claims, chunks = payload
        if not claims:
            return []
        # Cheap deterministic gate first: a misquote never reaches the model.
        reviewed: dict[str, Claim] = {}
        to_review: list[Claim] = []
        for claim in claims:
            ev = claim.evidence[0]
            chunk = chunks.get(ev.chunk_id)
            if chunk is None or not verify_quote_fidelity(ev.quote, chunk.text):
                reviewed[claim.id] = claim.model_copy(
                    update={"verdict": Verdict.UNSUPPORTED, "critique": "quote not found in source"}
                )
            else:
                to_review.append(claim)

        if to_review:
            output = await self.ask(
                ctx,
                CRITIC,
                {
                    "claims": [
                        {
                            "claim_id": c.id,
                            "statement": c.statement,
                            "evidence": chunks[c.evidence[0].chunk_id].text,
                        }
                        for c in to_review
                    ]
                },
                CriticOutput,
                temperature=0.0,
            )
            judgments = {j.claim_id: j for j in output.judgments}
            for claim in to_review:
                judgment = judgments.get(claim.id)
                if judgment is None:
                    reviewed[claim.id] = claim.model_copy(
                        update={"verdict": Verdict.PARTIAL, "critique": "not reviewed by critic"}
                    )
                else:
                    reviewed[claim.id] = claim.model_copy(
                        update={"verdict": judgment.verdict, "critique": judgment.critique or None}
                    )

        result = [reviewed[c.id] for c in claims]
        for claim in result:
            metrics.inc("argus_claim_verdicts_total", labels={"verdict": str(claim.verdict)})
        return result
