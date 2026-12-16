"""FastAPI dependencies: container access and authentication."""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from argus.core.config import Settings
from argus.queue import InMemoryTaskQueue
from argus.service import RunService


@dataclass
class Container:
    settings: Settings
    runs: RunService
    queue: InMemoryTaskQueue


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


def get_runs(container: Annotated[Container, Depends(get_container)]) -> RunService:
    return container.runs


async def require_api_key(
    container: Annotated[Container, Depends(get_container)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    keys = [k.get_secret_value() for k in container.settings.api.api_keys]
    if not keys:
        return  # auth disabled (dev); prod settings refuse to start without keys
    if x_api_key is None or not any(hmac.compare_digest(x_api_key, k) for k in keys):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")


RunsDep = Annotated[RunService, Depends(get_runs)]
