import asyncio
from collections.abc import Mapping
from typing import Any

import pytest

from argus.core.errors import PlanValidationError, TransientProviderError
from argus.orchestration import Graph, execute


async def test_executes_in_dependency_order_and_passes_results() -> None:
    async def a(_: Mapping[str, Any]) -> int:
        return 1

    async def b(r: Mapping[str, Any]) -> int:
        return r["a"] + 1

    async def c(r: Mapping[str, Any]) -> int:
        return r["a"] + r["b"]

    out = await execute(Graph().add("a", a).add("b", b, deps=("a",)).add("c", c, deps=("a", "b")))
    assert out == {"a": 1, "b": 2, "c": 3}


async def test_independent_nodes_run_concurrently() -> None:
    running = 0
    peak = 0

    async def work(_: Mapping[str, Any]) -> None:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.02)
        running -= 1

    graph = Graph()
    for i in range(4):
        graph.add(f"n{i}", work)
    await execute(graph, max_concurrency=3)
    assert peak == 3


def test_validation_rejects_cycles_and_unknown_deps() -> None:
    async def noop(_: Mapping[str, Any]) -> None:
        return None

    with pytest.raises(PlanValidationError, match="cycle"):
        Graph().add("a", noop, deps=("b",)).add("b", noop, deps=("a",)).validate()
    with pytest.raises(PlanValidationError, match="unknown"):
        Graph().add("a", noop, deps=("ghost",)).validate()
    with pytest.raises(PlanValidationError, match="duplicate"):
        Graph().add("a", noop).add("a", noop)


async def test_retryable_errors_are_retried() -> None:
    attempts = 0

    async def flaky(_: Mapping[str, Any]) -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise TransientProviderError("blip")
        return "ok"

    assert (await execute(Graph().add("f", flaky, retries=2)))["f"] == "ok"
    assert attempts == 2


async def test_failure_cancels_running_siblings() -> None:
    cancelled = asyncio.Event()

    async def boom(_: Mapping[str, Any]) -> None:
        await asyncio.sleep(0.01)
        raise RuntimeError("boom")

    async def slow(_: Mapping[str, Any]) -> None:
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with pytest.raises(RuntimeError, match="boom"):
        await execute(Graph().add("boom", boom).add("slow", slow))
    assert cancelled.is_set()
