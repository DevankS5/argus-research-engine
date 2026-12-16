"""Per-run event fan-out for live progress (SSE)."""

from __future__ import annotations

import asyncio
import contextlib
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Any

_SENTINEL: dict[str, Any] = {"type": "__end__"}


class EventBus:
    """Late subscribers receive the run's history first, then live events."""

    def __init__(self, history_limit: int = 500) -> None:
        self._history: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)
        self._closed: set[str] = set()
        self._limit = history_limit

    async def publish(self, run_id: str, event: dict[str, Any]) -> None:
        history = self._history[run_id]
        history.append(event)
        if len(history) > self._limit:
            del history[0]
        for queue in self._subscribers[run_id]:
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(event)

    async def close(self, run_id: str) -> None:
        self._closed.add(run_id)
        for queue in self._subscribers[run_id]:
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(_SENTINEL)

    async def subscribe(self, run_id: str) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1000)
        for event in list(self._history.get(run_id, [])):
            yield event
        if run_id in self._closed:
            return
        self._subscribers[run_id].add(queue)
        try:
            while True:
                event = await queue.get()
                if event is _SENTINEL:
                    return
                yield event
        finally:
            self._subscribers[run_id].discard(queue)
