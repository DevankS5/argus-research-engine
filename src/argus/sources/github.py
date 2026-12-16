"""GitHub repository search connector."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx

from argus.core.errors import ToolError
from argus.core.models import Document, SourceKind
from argus.sources.base import SourceQuery
from argus.tools.rate_limit import TokenBucket


def repo_to_document(item: dict[str, Any]) -> Document:
    pushed = item.get("pushed_at")
    return Document(
        id=f"github:{item['full_name']}",
        kind=SourceKind.REPOSITORY,
        title=item["full_name"],
        url=item["html_url"],
        summary=item.get("description") or "",
        authors=(item.get("owner", {}).get("login", ""),),
        published_at=datetime.fromisoformat(pushed.replace("Z", "+00:00")) if pushed else None,
        source="github",
        metadata={
            "stars": item.get("stargazers_count", 0),
            "forks": item.get("forks_count", 0),
            "language": item.get("language"),
            "topics": item.get("topics", []),
            "created_at": item.get("created_at"),
        },
    )


class GitHubConnector:
    name = "github"
    kind = SourceKind.REPOSITORY

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout_s: float = 20.0,
        bucket: TokenBucket | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        headers = {"accept": "application/vnd.github+json", "x-github-api-version": "2022-11-28"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        self._client = client or httpx.AsyncClient(
            base_url=base_url, headers=headers, timeout=timeout_s
        )
        self._bucket = bucket or TokenBucket(rate_per_s=0.5, burst=2)

    async def search(self, query: SourceQuery) -> list[Document]:
        await self._bucket.acquire()
        q = f"{query.text} pushed:>={query.since.date().isoformat()}"
        params: dict[str, str | int] = {
            "q": q,
            "sort": "stars",
            "order": "desc",
            "per_page": query.limit,
        }
        try:
            response = await self._client.get("/search/repositories", params=params)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ToolError(f"github: request failed: {exc}") from exc
        return [repo_to_document(item) for item in response.json().get("items", [])]

    async def aclose(self) -> None:
        await self._client.aclose()
