"""Tool contract and registry.

Tools are the only way agents touch the outside world. Every invocation goes
through ``ToolRegistry.invoke`` which validates arguments against the tool's
schema, applies a timeout, records a span and metrics, and charges the run
budget. Tool failures are returned as data (``ToolResult.ok=False``) rather
than raised, so a planner can decide to continue with partial evidence.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from argus.core.budget import current_budget
from argus.core.errors import ArgusError, ToolError, ToolNotFoundError
from argus.observability import current_span, get_logger, get_tracer, metrics

ArgsT = TypeVar("ArgsT", bound=BaseModel)

log = get_logger(__name__)


class ToolResult(BaseModel):
    tool: str
    ok: bool
    output: Any = None
    error: str | None = None
    latency_ms: float = 0.0


class Tool(ABC, Generic[ArgsT]):
    name: ClassVar[str]
    description: ClassVar[str]
    args_model: ClassVar[type[BaseModel]]
    timeout_s: ClassVar[float] = 30.0

    @abstractmethod
    async def run(self, args: ArgsT) -> Any: ...

    def spec(self) -> dict[str, Any]:
        """Function-calling style spec, usable by any provider that supports tools."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_model.model_json_schema(),
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any]:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFoundError(f"unknown tool {name!r}") from exc

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        return [self._tools[n].spec() for n in self.names()]

    async def invoke(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        tool = self.get(name)
        started = time.perf_counter()
        with get_tracer().span("tool.invoke", tool=name) as span:
            budget = current_budget()
            if budget is not None:
                budget.check()
                await budget.record_tool()
            try:
                args = tool.args_model.model_validate(arguments)
                output = await asyncio.wait_for(tool.run(args), timeout=tool.timeout_s)
            except ValidationError as exc:
                return self._failure(name, f"invalid arguments: {exc.error_count()} errors", started)
            except TimeoutError:
                return self._failure(name, f"timed out after {tool.timeout_s}s", started)
            except (ToolError, ArgusError) as exc:
                return self._failure(name, exc.message, started)
            latency = (time.perf_counter() - started) * 1000
            span.set(latency_ms=round(latency, 2))
            metrics.inc("argus_tool_calls_total", labels={"tool": name, "ok": "true"})
            metrics.observe("argus_tool_latency_seconds", latency / 1000, {"tool": name})
            return ToolResult(tool=name, ok=True, output=output, latency_ms=latency)

    @staticmethod
    def _failure(name: str, error: str, started: float) -> ToolResult:
        metrics.inc("argus_tool_calls_total", labels={"tool": name, "ok": "false"})
        log.warning("tool failed", extra={"tool": name, "error": error})
        span = current_span()
        if span is not None:
            span.set(tool_error=error)
        return ToolResult(
            tool=name, ok=False, error=error, latency_ms=(time.perf_counter() - started) * 1000
        )
