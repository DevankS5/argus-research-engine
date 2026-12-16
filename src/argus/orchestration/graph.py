"""A small async DAG executor.

Why not LangGraph or a workflow engine? The pipeline has six nodes and one
loop; a 100-line executor that we fully understand, can trace, and can test
deterministically beats a framework dependency here. The executor:

* validates the graph (unknown deps, cycles) before running anything,
* runs every node whose dependencies are satisfied concurrently,
* bounds concurrency with a semaphore,
* retries nodes whose failures are marked retryable,
* stops scheduling new work on the first fatal error and cancels siblings.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from argus.core.errors import ArgusError, PlanValidationError

NodeFn = Callable[[Mapping[str, Any]], Awaitable[Any]]


@dataclass(frozen=True)
class Node:
    name: str
    fn: NodeFn
    deps: tuple[str, ...] = ()
    retries: int = 0


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)

    def add(self, name: str, fn: NodeFn, *, deps: tuple[str, ...] = (), retries: int = 0) -> Graph:
        if name in self.nodes:
            raise PlanValidationError(f"duplicate node {name!r}")
        self.nodes[name] = Node(name, fn, deps, retries)
        return self

    def validate(self) -> list[str]:
        """Return a topological order or raise on unknown deps / cycles (Kahn)."""
        for node in self.nodes.values():
            missing = [d for d in node.deps if d not in self.nodes]
            if missing:
                raise PlanValidationError(f"node {node.name!r} depends on unknown {missing}")
        indegree = {n: len(node.deps) for n, node in self.nodes.items()}
        ready = sorted(n for n, d in indegree.items() if d == 0)
        order: list[str] = []
        while ready:
            current = ready.pop(0)
            order.append(current)
            for node in self.nodes.values():
                if current in node.deps:
                    indegree[node.name] -= 1
                    if indegree[node.name] == 0:
                        ready.append(node.name)
        if len(order) != len(self.nodes):
            raise PlanValidationError("graph contains a cycle")
        return order


async def execute(graph: Graph, *, max_concurrency: int = 4) -> dict[str, Any]:
    graph.validate()
    results: dict[str, Any] = {}
    done: set[str] = set()
    running: dict[asyncio.Task[Any], str] = {}
    semaphore = asyncio.Semaphore(max_concurrency)

    async def run_node(node: Node) -> Any:
        attempt = 0
        while True:
            async with semaphore:
                try:
                    return await node.fn(results)
                except ArgusError as exc:
                    if not exc.retryable or attempt >= node.retries:
                        raise
            attempt += 1
            await asyncio.sleep(min(2.0, 0.1 * 2**attempt))

    def schedule() -> None:
        for name, node in graph.nodes.items():
            if name in done or name in running.values():
                continue
            if all(d in done for d in node.deps):
                running[asyncio.create_task(run_node(node), name=f"node:{name}")] = name

    schedule()
    try:
        while running:
            finished, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                name = running.pop(task)
                results[name] = task.result()  # re-raises node failures
                done.add(name)
            schedule()
    finally:
        for task in running:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)
    return results
