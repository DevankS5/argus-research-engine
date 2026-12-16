"""arXiv connector (Atom API).

arXiv asks clients to stay at or under one request every three seconds; the
shared token bucket enforces that regardless of how many agents fan out.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime

import httpx

from argus.core.errors import ToolError
from argus.core.ids import content_hash
from argus.core.models import Document, SourceKind
from argus.sources.base import SourceQuery
from argus.tools.rate_limit import TokenBucket

_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _text(node: ET.Element | None) -> str:
    return " ".join((node.text or "").split()) if node is not None else ""


def parse_atom(xml_text: str) -> list[Document]:
    try:
        root = ET.fromstring(xml_text)  # trusted upstream; Atom feeds carry no DTDs
    except ET.ParseError as exc:
        raise ToolError(f"arxiv: malformed Atom feed: {exc}") from exc
    docs: list[Document] = []
    for entry in root.findall("a:entry", _NS):
        url = _text(entry.find("a:id", _NS))
        if not url:
            continue
        published_raw = _text(entry.find("a:published", _NS))
        published = (
            datetime.fromisoformat(published_raw.replace("Z", "+00:00")) if published_raw else None
        )
        categories = [c.attrib.get("term", "") for c in entry.findall("a:category", _NS)]
        docs.append(
            Document(
                id=f"arxiv:{content_hash(url)}",
                kind=SourceKind.PAPER,
                title=_text(entry.find("a:title", _NS)),
                url=url,
                summary=_text(entry.find("a:summary", _NS)),
                authors=tuple(_text(a.find("a:name", _NS)) for a in entry.findall("a:author", _NS)),
                published_at=published,
                source="arxiv",
                metadata={"categories": categories},
            )
        )
    return docs


class ArxivConnector:
    name = "arxiv"
    kind = SourceKind.PAPER

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 20.0,
        bucket: TokenBucket | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._bucket = bucket or TokenBucket(rate_per_s=1 / 3, burst=1)

    async def search(self, query: SourceQuery) -> list[Document]:
        await self._bucket.acquire()
        terms = " AND ".join(f"all:{word}" for word in query.text.split()[:6])
        params: dict[str, str | int] = {
            "search_query": terms,
            "start": 0,
            "max_results": query.limit,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        try:
            response = await self._client.get(self._base_url, params=params)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ToolError(f"arxiv: request failed: {exc}") from exc
        since = query.since
        return [
            d
            for d in parse_atom(response.text)
            if d.published_at is None or d.published_at >= since
        ]

    async def aclose(self) -> None:
        await self._client.aclose()
