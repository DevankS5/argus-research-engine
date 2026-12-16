"""Domain model.

These types are the contract between agents. Agents never pass raw strings
to each other: every hop is a validated, versionable pydantic model, which is
what makes the pipeline testable piece by piece and replayable from traces.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from argus.core.ids import new_id, utcnow


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceKind(StrEnum):
    PAPER = "paper"
    REPOSITORY = "repository"
    FUNDING = "funding"
    NEWS = "news"


class Document(_Frozen):
    """A single item pulled from an upstream source."""

    id: str
    kind: SourceKind
    title: str
    url: HttpUrl
    summary: str
    body: str = ""
    authors: tuple[str, ...] = ()
    published_at: datetime | None = None
    source: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return f"{self.title}\n\n{self.summary}\n\n{self.body}".strip()


class Chunk(_Frozen):
    id: str
    document_id: str
    text: str
    ordinal: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredChunk(_Frozen):
    chunk: Chunk
    score: float
    retriever: str


class Evidence(_Frozen):
    """A quotable span that backs a claim."""

    document_id: str
    chunk_id: str
    quote: str
    url: HttpUrl


class Verdict(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"


class Claim(_Frozen):
    id: str = Field(default_factory=lambda: new_id("clm"))
    statement: str
    evidence: tuple[Evidence, ...]
    confidence: float = Field(ge=0.0, le=1.0)
    verdict: Verdict | None = None
    critique: str | None = None


class SignalScore(_Frozen):
    """Why a document deserves attention. Each axis is in [0, 1]."""

    relevance: float = Field(ge=0.0, le=1.0)
    novelty: float = Field(ge=0.0, le=1.0)
    momentum: float = Field(ge=0.0, le=1.0)
    credibility: float = Field(ge=0.0, le=1.0)

    @property
    def composite(self) -> float:
        # Geometric-flavoured blend: one weak axis drags the score down, which
        # is the behaviour we want for "signal over volume".
        weights = {"relevance": 0.4, "novelty": 0.25, "momentum": 0.2, "credibility": 0.15}
        total = 1.0
        for name, weight in weights.items():
            total *= max(getattr(self, name), 1e-3) ** weight
        return round(total, 4)


class RankedDocument(_Frozen):
    document: Document
    score: SignalScore


class Brief(_Frozen):
    id: str = Field(default_factory=lambda: new_id("brf"))
    run_id: str
    topic: str
    headline: str
    summary: str
    claims: tuple[Claim, ...]
    top_documents: tuple[RankedDocument, ...]
    open_questions: tuple[str, ...] = ()
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def groundedness(self) -> float:
        if not self.claims:
            return 0.0
        supported = sum(1 for c in self.claims if c.verdict is Verdict.SUPPORTED)
        return supported / len(self.claims)


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}


class ResearchRequest(_Frozen):
    topic: str = Field(min_length=3, max_length=500)
    sources: tuple[SourceKind, ...] = (SourceKind.PAPER, SourceKind.REPOSITORY)
    max_documents: int = Field(default=25, ge=1, le=200)
    lookback_days: int = Field(default=14, ge=1, le=365)


class Run(BaseModel):
    """Mutable run record owned by the run store."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("run"))
    request: ResearchRequest
    status: RunStatus = RunStatus.QUEUED
    brief_id: str | None = None
    error: str | None = None
    trace_id: str | None = None
    usage: dict[str, float] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
