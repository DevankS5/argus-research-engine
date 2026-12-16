"""Offline connector backed by a bundled synthetic corpus.

Lets the whole engine run end to end with no network and no API keys:
the default for local development, CI and the evaluation harness. Fixture
documents carry ``age_days`` instead of absolute dates so they never age
out of the lookback window.
"""

from __future__ import annotations

import json
import re
from datetime import timedelta
from importlib import resources
from pathlib import Path
from typing import Any

from argus.core.ids import utcnow
from argus.core.models import Document, SourceKind
from argus.sources.base import SourceQuery

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and the of for in on to with by is are at from as or vs".split())


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1}


def load_corpus(path: Path | None = None) -> list[dict[str, Any]]:
    if path is None:
        raw = resources.files("argus.sources.fixtures").joinpath("corpus.json").read_text("utf-8")
    else:
        raw = path.read_text("utf-8")
    data: dict[str, Any] = json.loads(raw)
    docs: list[dict[str, Any]] = data["documents"]
    return docs


class FixtureConnector:
    def __init__(self, kind: SourceKind, *, corpus_path: Path | None = None) -> None:
        self.kind = kind
        self.name = f"fixture-{kind.value}"
        self._records = [r for r in load_corpus(corpus_path) if r["kind"] == kind.value]

    def _to_document(self, record: dict[str, Any]) -> Document:
        return Document(
            id=record["id"],
            kind=SourceKind(record["kind"]),
            title=record["title"],
            url=record["url"],
            summary=record["summary"],
            authors=tuple(record.get("authors", [])),
            published_at=utcnow() - timedelta(days=int(record.get("age_days", 0))),
            source=record["source"],
            metadata=record.get("metadata", {}),
        )

    async def search(self, query: SourceQuery) -> list[Document]:
        wanted = _terms(query.text)
        scored: list[tuple[int, dict[str, Any]]] = []
        for record in self._records:
            if int(record.get("age_days", 0)) > query.lookback_days:
                continue
            haystack = " ".join(
                [record["title"], record["summary"], " ".join(record["metadata"].get("topics", []))]
            )
            overlap = len(wanted & _terms(haystack))
            if overlap:
                scored.append((overlap, record))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        return [self._to_document(r) for _, r in scored[: query.limit]]

    async def aclose(self) -> None:
        return None
