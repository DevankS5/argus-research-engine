"""Search tools that expose source connectors to agents."""

from __future__ import annotations

from pydantic import BaseModel, Field

from argus.core.models import Document
from argus.sources.base import SourceConnector, SourceQuery
from argus.tools.base import Tool


class SearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=200)
    limit: int = Field(default=20, ge=1, le=100)
    lookback_days: int = Field(default=14, ge=1, le=365)


class SourceSearchTool(Tool[SearchArgs]):
    args_model = SearchArgs

    def __init__(self, connector: SourceConnector, *, timeout_s: float = 30.0) -> None:
        self.connector = connector
        self.name = f"search_{connector.kind.value}"
        self.description = (
            f"Search {connector.name} for recent {connector.kind.value} items matching a query."
        )
        self.timeout_s = timeout_s

    async def run(self, args: SearchArgs) -> list[Document]:
        return await self.connector.search(
            SourceQuery(text=args.query, limit=args.limit, lookback_days=args.lookback_days)
        )
