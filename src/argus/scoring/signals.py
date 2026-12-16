"""Deterministic, explainable signal scoring.

Ranking is done without a model on purpose: it runs on every ingested
document, must be cheap, and must be explainable ("why is this in my
brief?"). Each axis is normalised to [0, 1]:

* relevance    - BM25-style term overlap with the topic, squashed
* novelty      - recency decay times dissimilarity to higher-ranked items
* momentum     - recent stars / citations relative to the total
* credibility  - venue score for papers, log-stars for repositories
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

import numpy as np

from argus.core.ids import utcnow
from argus.core.models import Document, RankedDocument, SignalScore, SourceKind
from argus.retrieval.embeddings import HashingEmbedder
from argus.retrieval.text import tokenize


def _squash(x: float, scale: float) -> float:
    return 1.0 - math.exp(-max(x, 0.0) / scale)


class SignalScorer:
    def __init__(
        self,
        *,
        half_life_days: float = 10.0,
        redundancy_penalty: float = 0.6,
        now: datetime | None = None,
    ) -> None:
        self._half_life = half_life_days
        self._penalty = redundancy_penalty
        self._now = now
        self._embedder = HashingEmbedder(256)

    def relevance(self, topic: str, doc: Document) -> float:
        wanted = set(tokenize(topic))
        if not wanted:
            return 0.0
        topics = " ".join(doc.metadata.get("topics", []))
        have = tokenize(f"{doc.title} {doc.title} {topics} {doc.summary}")
        hits = sum(1 for t in have if t in wanted)
        coverage = len(wanted & set(have)) / len(wanted)
        return round(0.6 * coverage + 0.4 * _squash(hits, 4.0), 4)

    def recency(self, doc: Document) -> float:
        if doc.published_at is None:
            return 0.5
        age_days = max(0.0, ((self._now or utcnow()) - doc.published_at).total_seconds() / 86400)
        return float(0.5 ** (age_days / self._half_life))

    @staticmethod
    def momentum(doc: Document) -> float:
        meta = doc.metadata
        if doc.kind is SourceKind.REPOSITORY:
            stars = float(meta.get("stars", 0))
            recent = float(meta.get("stars_last_30d", 0))
            return round(0.5 * _squash(recent, 300) + 0.5 * (recent / stars if stars else 0), 4)
        return round(_squash(float(meta.get("citations", 0)), 60), 4)

    @staticmethod
    def credibility(doc: Document) -> float:
        meta = doc.metadata
        if doc.kind is SourceKind.REPOSITORY:
            return round(min(1.0, math.log10(1 + float(meta.get("stars", 0))) / 4.5), 4)
        return float(meta.get("venue_score", 0.5))

    def rank(self, topic: str, documents: Sequence[Document]) -> list[RankedDocument]:
        if not documents:
            return []
        base = [
            (doc, self.relevance(topic, doc), self.momentum(doc), self.credibility(doc))
            for doc in documents
        ]
        # Greedy MMR-style pass: novelty is penalised by similarity to what
        # we already ranked above, so near-duplicates sink.
        vectors = {d.id: self._embedder.embed_one(d.text) for d, *_ in base}
        remaining = sorted(base, key=lambda row: -(row[1] + 0.3 * row[2] + 0.2 * row[3]))
        chosen: list[np.ndarray] = []
        ranked: list[RankedDocument] = []
        for doc, rel, mom, cred in remaining:
            vec = vectors[doc.id]
            max_sim = max((float(vec @ c) for c in chosen), default=0.0)
            novelty = self.recency(doc) * (1.0 - self._penalty * max(0.0, max_sim))
            chosen.append(vec)
            score = SignalScore(
                relevance=min(rel, 1.0),
                novelty=round(min(max(novelty, 0.0), 1.0), 4),
                momentum=min(mom, 1.0),
                credibility=min(max(cred, 0.0), 1.0),
            )
            ranked.append(RankedDocument(document=doc, score=score))
        ranked.sort(key=lambda r: r.score.composite, reverse=True)
        return ranked
