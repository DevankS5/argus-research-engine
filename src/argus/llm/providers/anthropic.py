"""Anthropic Messages API transport."""

from __future__ import annotations

from typing import Any

import httpx

from argus.core.errors import ProviderError
from argus.llm.providers._http import HttpProvider
from argus.llm.types import Completion, CompletionRequest, TokenUsage

_API_VERSION = "2023-06-01"


class AnthropicProvider(HttpProvider):
    name = "anthropic"

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout_s: float = 60.0,
        default_max_tokens: int = 1500,
        default_temperature: float = 0.1,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            model=model,
            base_url=base_url or "https://api.anthropic.com",
            headers={
                "x-api-key": api_key,
                "anthropic-version": _API_VERSION,
                "content-type": "application/json",
            },
            timeout_s=timeout_s,
            client=client,
        )
        self._max_tokens = default_max_tokens
        self._temperature = default_temperature

    async def complete(self, request: CompletionRequest) -> Completion:
        system = request.system or ""
        if request.json_mode:
            system = (system + "\n\nRespond with a single JSON object and nothing else.").strip()
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_output_tokens or self._max_tokens,
            "temperature": (
                request.temperature if request.temperature is not None else self._temperature
            ),
            "messages": [{"role": m.role.value, "content": m.content} for m in request.messages],
        }
        if system:
            payload["system"] = system
        body, latency_ms = await self._post("/v1/messages", payload)
        try:
            text = "".join(
                block.get("text", "") for block in body["content"] if block.get("type") == "text"
            )
            usage = body.get("usage", {})
        except (KeyError, TypeError) as exc:
            raise ProviderError("anthropic: unexpected response shape", cause=exc) from exc
        return Completion(
            text=text,
            model=body.get("model", self.model),
            provider=self.name,
            usage=TokenUsage(
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
            ),
            finish_reason=body.get("stop_reason"),
            latency_ms=latency_ms,
        )
