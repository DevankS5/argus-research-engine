"""Scout: executes the search plan through tools, dedups and screens content."""

from __future__ import annotations

import asyncio
import re

from argus.agents.base import Agent, AgentContext
from argus.agents.schemas import IngestResult, ResearchPlan
from argus.core.models import Document, ResearchRequest
from argus.guardrails import InjectionDetector, redact_pii
from argus.observability import metrics

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _title_key(title: str) -> str:
    return _NON_ALNUM.sub(" ", title.lower()).strip()


class ScoutAgent(Agent[tuple[ResearchRequest, ResearchPlan], IngestResult]):
    name = "scout"

    async def run(
        self, payload: tuple[ResearchRequest, ResearchPlan], ctx: AgentContext
    ) -> IngestResult:
        request, plan = payload
        semaphore = asyncio.Semaphore(ctx.settings.agents.max_parallel_steps)
        per_query = max(5, request.max_documents // max(1, len(plan.queries)) + 5)

        available = set(ctx.tools.names())

        async def search(source: str, text: str) -> tuple[str, list[Document] | None]:
            if f"search_{source}" not in available:
                # A plan can name a source this deployment has no connector for.
                return text, None
            async with semaphore:
                result = await ctx.tools.invoke(
                    f"search_{source}",
                    {"query": text, "limit": per_query, "lookback_days": request.lookback_days},
                )
            return text, (result.output if result.ok else None)

        results = await asyncio.gather(*(search(q.source.value, q.text) for q in plan.queries))

        detector = InjectionDetector(ctx.settings.agents.injection_threshold)
        documents: list[Document] = []
        quarantined: list[str] = []
        failed: list[str] = []
        seen_ids: set[str] = set()
        seen_titles: set[str] = set()
        for query_text, docs in results:
            if docs is None:
                failed.append(query_text)
                continue
            for doc in docs:
                key = _title_key(doc.title)
                if doc.id in seen_ids or key in seen_titles:
                    continue
                seen_ids.add(doc.id)
                seen_titles.add(key)
                finding = detector.scan(doc.text)
                if finding.score >= detector.threshold:
                    quarantined.append(doc.id)
                    metrics.inc("argus_documents_quarantined_total")
                    self.log.info(
                        "quarantined document",
                        extra={"document_id": doc.id, "rules": finding.rules},
                    )
                    continue
                documents.append(
                    doc.model_copy(
                        update={"summary": redact_pii(doc.summary), "body": redact_pii(doc.body)}
                    )
                )
        metrics.inc("argus_documents_ingested_total", len(documents))
        await ctx.emit(
            "scout.summary",
            {"documents": len(documents), "quarantined": len(quarantined), "failed": len(failed)},
        )
        return IngestResult(
            documents=documents[: request.max_documents],
            quarantined=quarantined,
            failed_queries=failed,
        )
