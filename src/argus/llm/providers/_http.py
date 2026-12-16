"""Shared HTTP plumbing for remote providers."""

from __future__ import annotations

import time
from typing import Any

import httpx

from argus.core.errors import ProviderError, TransientProviderError

_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class HttpProvider:
    name = "http"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        headers: dict[str, str],
        timeout_s: float,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self._client = client or httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout_s, connect=10.0),
        )

    async def _post(self, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        try:
            response = await self._client.post(path, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise TransientProviderError(f"{self.name}: transport error: {exc}", cause=exc) from exc
        latency_ms = (time.perf_counter() - started) * 1000
        if response.status_code in _TRANSIENT_STATUS:
            raise TransientProviderError(
                f"{self.name}: HTTP {response.status_code}: {response.text[:300]}"
            )
        if response.status_code >= 400:
            raise ProviderError(f"{self.name}: HTTP {response.status_code}: {response.text[:300]}")
        try:
            body: dict[str, Any] = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.name}: response is not JSON", cause=exc) from exc
        return body, latency_ms

    async def aclose(self) -> None:
        await self._client.aclose()
