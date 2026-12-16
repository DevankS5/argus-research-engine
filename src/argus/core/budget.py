"""Per-run resource budget.

A research run can fan out into dozens of model calls. The budget is the
single place that answers "may I spend more?" and it is enforced *before*
each call, so a runaway plan fails fast instead of billing quietly.
"""

from __future__ import annotations

import asyncio
import time
from contextvars import ContextVar
from dataclasses import dataclass, field

from argus.core.errors import BudgetExceededError


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    tool_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def as_dict(self) -> dict[str, float]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
        }


@dataclass
class Budget:
    max_tokens: int
    max_cost_usd: float
    max_seconds: float
    usage: Usage = field(default_factory=Usage)
    started_at: float = field(default_factory=time.monotonic)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def remaining_s(self) -> float:
        return max(0.0, self.max_seconds - self.elapsed_s)

    def check(self, *, projected_tokens: int = 0) -> None:
        if self.elapsed_s > self.max_seconds:
            raise BudgetExceededError(f"wall clock budget of {self.max_seconds}s exhausted")
        if self.usage.total_tokens + projected_tokens > self.max_tokens:
            raise BudgetExceededError(
                f"token budget exhausted ({self.usage.total_tokens}/{self.max_tokens})"
            )
        if self.usage.cost_usd > self.max_cost_usd:
            raise BudgetExceededError(
                f"cost budget exhausted (${self.usage.cost_usd:.4f}/${self.max_cost_usd})"
            )

    async def record_llm(self, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        async with self._lock:
            self.usage.input_tokens += input_tokens
            self.usage.output_tokens += output_tokens
            self.usage.cost_usd += cost_usd
            self.usage.llm_calls += 1

    async def record_tool(self) -> None:
        async with self._lock:
            self.usage.tool_calls += 1


_current_budget: ContextVar[Budget | None] = ContextVar("argus_budget", default=None)


def current_budget() -> Budget | None:
    return _current_budget.get()


def bind_budget(budget: Budget | None) -> object:
    """Bind ``budget`` to the current context; returns a token for ``reset_budget``."""
    return _current_budget.set(budget)


def reset_budget(token: object) -> None:
    _current_budget.reset(token)  # type: ignore[arg-type]
