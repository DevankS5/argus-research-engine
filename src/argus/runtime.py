"""Composition root.

The only module that knows about concrete implementations. Everything else
depends on protocols. Swapping the vector store, an LLM provider or a source
connector is a change here (or in config), not in agent code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from argus.agents.base import AgentContext, EventSink, _discard
from argus.core.config import Settings
from argus.core.ids import new_id
from argus.core.models import ResearchRequest, SourceKind
from argus.llm import LLMClient, build_llm_client
from argus.observability import Tracer, configure_logging
from argus.observability.tracing import InMemoryExporter, JsonlExporter, SpanExporter, set_tracer
from argus.orchestration import PipelineResult, ResearchPipeline
from argus.retrieval import HashingEmbedder, HybridRetriever, InMemoryVectorStore
from argus.retrieval.embeddings import Embedder, OpenAIEmbedder
from argus.sources.arxiv import ArxivConnector
from argus.sources.base import SourceConnector
from argus.sources.fixture import FixtureConnector
from argus.sources.github import GitHubConnector
from argus.tools import ToolRegistry
from argus.tools.rate_limit import TokenBucket
from argus.tools.search import SourceSearchTool


def build_connectors(settings: Settings) -> list[SourceConnector]:
    src = settings.sources
    if src.offline:
        return [FixtureConnector(SourceKind.PAPER), FixtureConnector(SourceKind.REPOSITORY)]
    token = src.github_token.get_secret_value() if src.github_token else None
    return [
        ArxivConnector(src.arxiv_base_url, timeout_s=src.http_timeout_s),
        GitHubConnector(
            src.github_base_url,
            token=token,
            timeout_s=src.http_timeout_s,
            bucket=TokenBucket(src.requests_per_second, burst=2),
        ),
    ]


def build_embedder(settings: Settings) -> Embedder:
    emb = settings.embeddings
    if emb.provider == "openai":
        key = settings.llm.api_key.get_secret_value() if settings.llm.api_key else ""
        return OpenAIEmbedder(model=emb.model, dimensions=emb.dimensions, api_key=key)
    return HashingEmbedder(emb.dimensions)


def build_exporter(settings: Settings) -> SpanExporter:
    obs = settings.observability
    if obs.trace_exporter == "jsonl":
        return JsonlExporter(obs.trace_dir)
    return InMemoryExporter()


@dataclass
class Engine:
    settings: Settings
    llm: LLMClient
    tools: ToolRegistry
    embedder: Embedder
    pipeline: ResearchPipeline = field(default_factory=ResearchPipeline)
    connectors: list[SourceConnector] = field(default_factory=list)

    @classmethod
    def from_settings(cls, settings: Settings, *, configure: bool = True) -> Engine:
        if configure:
            configure_logging(
                settings.observability.log_level, json_output=settings.observability.log_json
            )
            set_tracer(Tracer(build_exporter(settings)))
        connectors = build_connectors(settings)
        registry = ToolRegistry()
        for connector in connectors:
            registry.register(SourceSearchTool(connector))
        return cls(
            settings=settings,
            llm=build_llm_client(settings.llm),
            tools=registry,
            embedder=build_embedder(settings),
            connectors=connectors,
        )

    def new_retriever(self) -> HybridRetriever:
        r = self.settings.retrieval
        return HybridRetriever(
            self.embedder,
            InMemoryVectorStore(self.embedder.dimensions),
            chunk_tokens=r.chunk_tokens,
            chunk_overlap=r.chunk_overlap,
            rrf_k=r.rrf_k,
            vector_weight=r.vector_weight,
            lexical_weight=r.lexical_weight,
        )

    def context(self, run_id: str | None = None, emit: EventSink = _discard) -> AgentContext:
        return AgentContext(
            run_id=run_id or new_id("run"),
            settings=self.settings,
            llm=self.llm,
            tools=self.tools,
            retriever=self.new_retriever(),
            emit=emit,
        )

    async def research(
        self, request: ResearchRequest, *, run_id: str | None = None, emit: EventSink = _discard
    ) -> PipelineResult:
        return await self.pipeline.run(request, self.context(run_id, emit))

    async def aclose(self) -> None:
        await self.llm.aclose()
        for connector in self.connectors:
            await connector.aclose()

    async def __aenter__(self) -> Engine:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()
