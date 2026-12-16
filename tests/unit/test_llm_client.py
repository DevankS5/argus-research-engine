from __future__ import annotations

import pytest
from pydantic import BaseModel

from argus.core.budget import Budget, bind_budget, reset_budget
from argus.core.errors import (
    BudgetExceededError,
    ProviderError,
    StructuredOutputError,
    TransientProviderError,
)
from argus.llm import CompletionRequest, LLMClient, Pricing, RetryPolicy
from argus.llm.types import Completion, TokenUsage
from argus.observability import metrics

FAST = RetryPolicy(max_retries=2, base_delay_s=0.0, max_delay_s=0.0)


class ScriptedProvider:
    """Replays a fixed script of responses or exceptions."""

    def __init__(self, name: str, script: list[str | Exception]) -> None:
        self.name = name
        self.model = f"{name}-model"
        self.script = list(script)
        self.requests: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> Completion:
        self.requests.append(request)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return Completion(
            text=step,
            model=self.model,
            provider=self.name,
            usage=TokenUsage(input_tokens=100, output_tokens=50),
        )

    async def aclose(self) -> None:
        return None


class Answer(BaseModel):
    value: int


async def test_retries_transient_errors_then_succeeds() -> None:
    provider = ScriptedProvider("p", [TransientProviderError("429"), "ok"])
    client = LLMClient([provider], retry=FAST)
    result = await client.complete(CompletionRequest.single("hi"))
    assert result.text == "ok"
    assert len(provider.requests) == 2


async def test_does_not_retry_permanent_errors() -> None:
    provider = ScriptedProvider("p", [ProviderError("400 bad request"), "never"])
    client = LLMClient([provider], retry=FAST)
    with pytest.raises(ProviderError):
        await client.complete(CompletionRequest.single("hi"))
    assert len(provider.requests) == 1


async def test_falls_back_to_next_provider() -> None:
    primary = ScriptedProvider("primary", [TransientProviderError("503")] * 3)
    backup = ScriptedProvider("backup", ["from backup"])
    client = LLMClient([primary, backup], retry=FAST)
    result = await client.complete(CompletionRequest.single("hi"))
    assert result.provider == "backup"
    assert metrics.counter("argus_llm_fallbacks_total", {"from": "primary"}) == 1


async def test_structured_output_repairs_invalid_json() -> None:
    provider = ScriptedProvider("p", ["not json at all", '{"value": 42}'])
    client = LLMClient([provider], retry=FAST)
    answer = await client.complete_structured(CompletionRequest.single("q"), Answer)
    assert answer.value == 42
    repair_turn = provider.requests[1].messages[-1].content
    assert "could not be used" in repair_turn
    assert provider.requests[0].json_mode is True
    assert "JSON Schema" in (provider.requests[0].system or "")


async def test_structured_output_gives_up_after_max_repairs() -> None:
    provider = ScriptedProvider("p", ["bad"] * 3)
    client = LLMClient([provider], retry=FAST, max_repair_attempts=2)
    with pytest.raises(StructuredOutputError):
        await client.complete_structured(CompletionRequest.single("q"), Answer)


async def test_usage_and_cost_are_charged_to_the_bound_budget() -> None:
    provider = ScriptedProvider("p", ["a", "b"])
    client = LLMClient([provider], pricing={"p": Pricing(input_per_mtok=3.0, output_per_mtok=15.0)})
    budget = Budget(max_tokens=10_000, max_cost_usd=1.0, max_seconds=60)
    token = bind_budget(budget)
    try:
        await client.complete(CompletionRequest.single("x"))
        await client.complete(CompletionRequest.single("y"))
    finally:
        reset_budget(token)
    assert budget.usage.llm_calls == 2
    assert budget.usage.total_tokens == 300
    assert budget.usage.cost_usd == pytest.approx(2 * (100 * 3 + 50 * 15) / 1e6)


async def test_budget_blocks_calls_before_spending() -> None:
    provider = ScriptedProvider("p", ["a"])
    client = LLMClient([provider])
    budget = Budget(max_tokens=10, max_cost_usd=1.0, max_seconds=60)
    token = bind_budget(budget)
    try:
        with pytest.raises(BudgetExceededError):
            await client.complete(CompletionRequest.single("x" * 400, max_output_tokens=100))
    finally:
        reset_budget(token)
    assert provider.requests == []
