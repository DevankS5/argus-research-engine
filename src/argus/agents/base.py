"""Agent base class and shared context.

An agent is a narrow, typed function ``In -> Out`` with a name. That is the
whole abstraction. Agents do not call each other; the orchestrator wires
them together. This keeps each agent independently testable with a fake
context and makes the control flow visible in one place.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel

from argus.agents.prompts import PromptTemplate
from argus.core.config import Settings
from argus.llm.client import LLMClient
from argus.llm.types import CompletionRequest
from argus.observability import get_logger, get_tracer, metrics
from argus.retrieval.hybrid import HybridRetriever
from argus.tools.base import ToolRegistry

InT = TypeVar("InT")
OutT = TypeVar("OutT")
SchemaT = TypeVar("SchemaT", bound=BaseModel)

EventSink = Callable[[str, dict[str, Any]], Awaitable[None]]


async def _discard(_: str, __: dict[str, Any]) -> None:
    return None


@dataclass
class AgentContext:
    run_id: str
    settings: Settings
    llm: LLMClient
    tools: ToolRegistry
    retriever: HybridRetriever
    emit: EventSink = _discard
    scratch: dict[str, Any] = field(default_factory=dict)


class Agent(ABC, Generic[InT, OutT]):
    name: ClassVar[str]

    def __init__(self) -> None:
        self.log = get_logger(f"argus.agents.{self.name}")

    async def __call__(self, payload: InT, ctx: AgentContext) -> OutT:
        started = time.perf_counter()
        with get_tracer().span(f"agent.{self.name}", agent=self.name, run_id=ctx.run_id) as span:
            await ctx.emit("agent.started", {"agent": self.name})
            try:
                result = await self.run(payload, ctx)
            except Exception:
                metrics.inc("argus_agent_runs_total", labels={"agent": self.name, "ok": "false"})
                await ctx.emit("agent.failed", {"agent": self.name})
                raise
            elapsed = time.perf_counter() - started
            span.set(elapsed_s=round(elapsed, 4))
            metrics.inc("argus_agent_runs_total", labels={"agent": self.name, "ok": "true"})
            metrics.observe("argus_agent_latency_seconds", elapsed, {"agent": self.name})
            await ctx.emit("agent.finished", {"agent": self.name, "elapsed_s": round(elapsed, 3)})
            return result

    @abstractmethod
    async def run(self, payload: InT, ctx: AgentContext) -> OutT: ...

    @staticmethod
    async def ask(
        ctx: AgentContext,
        prompt: PromptTemplate,
        payload: dict[str, Any],
        schema: type[SchemaT],
        *,
        temperature: float | None = None,
    ) -> SchemaT:
        request = CompletionRequest.single(
            prompt.render(payload),
            system=prompt.system,
            task=prompt.name,
            temperature=temperature,
            metadata={"prompt_version": prompt.version, "run_id": ctx.run_id},
        )
        return await ctx.llm.complete_structured(request, schema)
