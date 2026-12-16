"""Wire formats that agents exchange with models.

Kept separate from the domain model: these are what we *ask a model to
produce*, so they are flat, forgiving and small. Agents translate them into
domain objects after validation.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from argus.core.models import Chunk, Document, SourceKind, Verdict


class SubQuery(BaseModel):
    source: SourceKind
    text: str = Field(min_length=2, max_length=200)


class ResearchPlan(BaseModel):
    queries: list[SubQuery] = Field(min_length=1, max_length=12)
    focus_questions: list[str] = Field(min_length=1, max_length=6)
    rationale: str = ""


class DraftClaim(BaseModel):
    statement: str = Field(min_length=8)
    chunk_id: str
    quote: str = Field(min_length=8)
    confidence: float = Field(ge=0, le=1)


class AnalystOutput(BaseModel):
    claims: list[DraftClaim] = Field(default_factory=list)


class Judgment(BaseModel):
    claim_id: str
    verdict: Verdict
    critique: str = ""


class CriticOutput(BaseModel):
    judgments: list[Judgment]


class EditorOutput(BaseModel):
    headline: str = Field(min_length=4, max_length=160)
    summary: str = Field(min_length=10)
    open_questions: list[str] = Field(default_factory=list, max_length=5)


class IngestResult(BaseModel):
    documents: list[Document]
    quarantined: list[str] = Field(default_factory=list)
    failed_queries: list[str] = Field(default_factory=list)


class EvidenceSet(BaseModel):
    question: str
    chunks: list[Chunk]
