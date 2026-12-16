"""OpenAI-compatible Chat Completions transport.

Works against OpenAI and any server that speaks the same protocol (vLLM,
Ollama, LM Studio, Together, Groq...) by pointing ``base_url`` elsewhere.
"""

from __future__ import annotations

from typing import Any

import httpx

from argus.core.errors import ProviderError
from argus.llm.providers._http import HttpProvider
from argus.llm.types import Completion, CompletionRequest, TokenUsage


class OpenAICompatibleProvider(HttpProvider):
    name = "openai"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        base_url: str | None = None,
        timeout_s: float = 60.0,
        default_max_tokens: int = 1500,
        default_temperature: float = 0.1,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        headers = {"content-type": "application/json"}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        super().__init__(
            model=model,
            base_url=base_url or "https://api.openai.com/v1",
            headers=headers,
            timeout_s=timeout_s,
            client=client,
        )
        self._max_tokens = default_max_tokens
        self._temperature = default_temperature

    async def complete(self, request: CompletionRequest) -> Completion:
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages += [{"role": m.role.value, "content": m.content} for m in request.messages]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": request.max_output_tokens or self._max_tokens,
            "temperature": (
                request.temperature if request.temperature is not None else self._temperature
            ),
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        body, latency_ms = await self._post("/chat/completions", payload)
        try:
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
            usage = body.get("usage", {})
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("openai: unexpected response shape", cause=exc) from exc
        return Completion(
            text=text,
            model=body.get("model", self.model),
            provider=self.name,
            usage=TokenUsage(
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
            ),
            finish_reason=choice.get("finish_reason"),
            latency_ms=latency_ms,
        )
