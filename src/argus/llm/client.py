"""The one door every agent uses to talk to a model.

Responsibilities, in call order:

1. Budget pre-check (estimated tokens) so we fail before spending.
2. Retry transient errors with capped exponential backoff and full jitter.
3. Walk the fallback chain when a provider stays down.
4. Record usage, cost, latency into the budget, metrics and the active span.
5. For structured calls, validate against a schema and run a bounded
   self-repair loop that shows the model its own validation error.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel

from argus.core.budget import current_budget
from argus.core.errors import ProviderError, StructuredOutputError
from argus.llm.base import LLMProvider
from argus.llm.structured import parse_model, schema_hint
from argus.llm.types import Completion, CompletionRequest, Message, Role, estimate_tokens
from argus.observability import get_logger, get_tracer, metrics

T = TypeVar("T", bound=BaseModel)

log = get_logger(__name__)


@dataclass(frozen=True)
class Pricing:
    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1e6


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0

    def delay(self, attempt: int) -> float:
        ceiling = min(self.max_delay_s, self.base_delay_s * (2**attempt))
        return random.uniform(0, ceiling)  # noqa: S311 - jitter, not crypto


class LLMClient:
    def __init__(
        self,
        providers: Sequence[LLMProvider],
        *,
        retry: RetryPolicy | None = None,
        pricing: dict[str, Pricing] | None = None,
        max_repair_attempts: int = 2,
    ) -> None:
        if not providers:
            raise ValueError("LLMClient needs at least one provider")
        self._providers = list(providers)
        self._retry = retry or RetryPolicy()
        self._pricing = pricing or {}
        self._max_repairs = max_repair_attempts

    @property
    def primary(self) -> LLMProvider:
        return self._providers[0]

    async def complete(self, request: CompletionRequest) -> Completion:
        budget = current_budget()
        if budget is not None:
            projected = estimate_tokens(" " * request.prompt_chars) + (
                request.max_output_tokens or 0
            )
            budget.check(projected_tokens=projected)

        last_error: ProviderError | None = None
        for provider in self._providers:
            try:
                return await self._complete_with_retries(provider, request)
            except ProviderError as exc:
                last_error = exc
                metrics.inc("argus_llm_fallbacks_total", labels={"from": provider.name})
                log.warning(
                    "provider failed, trying next",
                    extra={"provider": provider.name, "error": str(exc)},
                )
        assert last_error is not None
        raise last_error

    async def _complete_with_retries(
        self, provider: LLMProvider, request: CompletionRequest
    ) -> Completion:
        tracer = get_tracer()
        attempt = 0
        while True:
            with tracer.span(
                "llm.complete", provider=provider.name, model=provider.model, task=request.task
            ) as span:
                try:
                    completion = await provider.complete(request)
                except ProviderError as exc:
                    labels = {"provider": provider.name, "task": request.task}
                    metrics.inc("argus_llm_errors_total", labels=labels)
                    if not exc.retryable or attempt >= self._retry.max_retries:
                        raise
                    span.set(retry_after_error=str(exc))
                    delay = self._retry.delay(attempt)
                    attempt += 1
                else:
                    await self._account(provider, request, completion)
                    span.set(
                        input_tokens=completion.usage.input_tokens,
                        output_tokens=completion.usage.output_tokens,
                        latency_ms=round(completion.latency_ms, 2),
                        attempts=attempt + 1,
                    )
                    return completion
            await asyncio.sleep(delay)

    async def _account(
        self, provider: LLMProvider, request: CompletionRequest, completion: Completion
    ) -> None:
        usage = completion.usage
        pricing = self._pricing.get(provider.name, Pricing())
        cost = pricing.cost(usage.input_tokens, usage.output_tokens)
        labels = {"provider": provider.name, "task": request.task}
        metrics.inc("argus_llm_calls_total", labels=labels)
        metrics.inc("argus_llm_tokens_total", usage.input_tokens, {**labels, "kind": "input"})
        metrics.inc("argus_llm_tokens_total", usage.output_tokens, {**labels, "kind": "output"})
        metrics.inc("argus_llm_cost_usd_total", cost, labels)
        metrics.observe("argus_llm_latency_seconds", completion.latency_ms / 1000, labels)
        budget = current_budget()
        if budget is not None:
            await budget.record_llm(usage.input_tokens, usage.output_tokens, cost)

    async def complete_structured(self, request: CompletionRequest, schema: type[T]) -> T:
        """Complete and parse into ``schema``, repairing invalid output a bounded number of times."""
        system = (request.system or "").strip()
        system += (
            "\n\nReturn only JSON that validates against this JSON Schema:\n" + schema_hint(schema)
        )
        current = request.model_copy(update={"system": system.strip(), "json_mode": True})
        for attempt in range(self._max_repairs + 1):
            completion = await self.complete(current)
            try:
                return parse_model(completion.text, schema)
            except StructuredOutputError as exc:
                metrics.inc("argus_llm_repairs_total", labels={"task": request.task})
                if attempt == self._max_repairs:
                    raise
                repair = (
                    "Your previous reply could not be used: "
                    f"{exc.message}. Reply again with corrected JSON only."
                )
                current = current.model_copy(
                    update={
                        "messages": (
                            *current.messages,
                            Message(role=Role.ASSISTANT, content=completion.text),
                            Message(role=Role.USER, content=repair),
                        )
                    }
                )
        raise AssertionError("unreachable")  # pragma: no cover

    async def aclose(self) -> None:
        await asyncio.gather(*(p.aclose() for p in self._providers), return_exceptions=True)
