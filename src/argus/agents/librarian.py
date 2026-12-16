"""Librarian: indexes triaged documents and gathers evidence per question."""

from __future__ import annotations

import asyncio

from argus.agents.base import Agent, AgentContext
from argus.agents.schemas import EvidenceSet
from argus.core.models import RankedDocument


class LibrarianAgent(Agent[tuple[str, list[RankedDocument], list[str]], list[EvidenceSet]]):
    name = "librarian"

    async def run(
        self, payload: tuple[str, list[RankedDocument], list[str]], ctx: AgentContext
    ) -> list[EvidenceSet]:
        topic, ranked, questions = payload
        await ctx.retriever.index([r.document for r in ranked])
        k = ctx.settings.retrieval.top_k

        async def gather(question: str) -> EvidenceSet:
            hits = await ctx.retriever.retrieve(f"{question} {topic}", k=k)
            return EvidenceSet(question=question, chunks=[h.chunk for h in hits])

        return list(await asyncio.gather(*(gather(q) for q in questions)))
