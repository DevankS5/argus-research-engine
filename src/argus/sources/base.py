"""Connector contract."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from argus.core.ids import utcnow
from argus.core.models import Document, SourceKind


class SourceQuery(BaseModel):
    text: str = Field(min_length=1)
    limit: int = Field(default=20, ge=1, le=100)
    lookback_days: int = Field(default=14, ge=1, le=365)

    @property
    def since(self) -> datetime:
        return utcnow() - timedelta(days=self.lookback_days)


@runtime_checkable
class SourceConnector(Protocol):
    name: str
    kind: SourceKind

    async def search(self, query: SourceQuery) -> list[Document]: ...

    async def aclose(self) -> None: ...
