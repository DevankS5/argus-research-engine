"""Async task queue.

Research runs take tens of seconds to minutes, so the API enqueues and
returns ``202 Accepted`` immediately. The in-process queue gives us:

* a fixed worker pool (back-pressure instead of unbounded task spawning),
* retries with exponential backoff for retryable failures,
* a dead-letter list for jobs that exhausted their attempts,
* graceful drain on shutdown.

The ``TaskQueue`` protocol is what the service layer depends on. A Redis
Streams or SQS implementation slots in for multi-process deployments.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from argus.core.errors import ArgusError
from argus.core.ids import new_id
from argus.observability import get_logger, metrics

log = get_logger(__name__)


@dataclass
class Job:
    kind: str
    payload: dict[str, Any]
    id: str = field(default_factory=lambda: new_id("job"))
    attempts: int = 0
    last_error: str | None = None


JobHandler = Callable[[Job], Awaitable[None]]


class TaskQueue(Protocol):
    async def enqueue(self, kind: str, payload: dict[str, Any]) -> Job: ...

    async def start(self) -> None: ...

    async def stop(self, *, drain: bool = True) -> None: ...


class InMemoryTaskQueue:
    def __init__(
        self,
        handlers: dict[str, JobHandler],
        *,
        workers: int = 2,
        max_attempts: int = 3,
        backoff_base_s: float = 0.5,
        maxsize: int = 1000,
    ) -> None:
        self._handlers = handlers
        self._queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=maxsize)
        self._n_workers = workers
        self._max_attempts = max_attempts
        self._backoff = backoff_base_s
        self._workers: list[asyncio.Task[None]] = []
        self._pending_retries: set[asyncio.Task[None]] = set()
        self.dead_letters: list[Job] = []

    @property
    def depth(self) -> int:
        return self._queue.qsize()

    async def enqueue(self, kind: str, payload: dict[str, Any]) -> Job:
        if kind not in self._handlers:
            raise ValueError(f"no handler registered for job kind {kind!r}")
        job = Job(kind=kind, payload=payload)
        await self._queue.put(job)
        metrics.set_gauge("argus_queue_depth", self.depth)
        return job

    async def start(self) -> None:
        if self._workers:
            return
        self._workers = [
            asyncio.create_task(self._worker(i), name=f"argus-worker-{i}")
            for i in range(self._n_workers)
        ]

    async def stop(self, *, drain: bool = True) -> None:
        if drain:
            await self._queue.join()
        for task in [*self._workers, *self._pending_retries]:
            task.cancel()
        for task in [*self._workers, *self._pending_retries]:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._workers.clear()

    async def join(self) -> None:
        await self._queue.join()

    async def _worker(self, index: int) -> None:
        while True:
            job = await self._queue.get()
            metrics.set_gauge("argus_queue_depth", self.depth)
            try:
                await self._process(job)
            finally:
                self._queue.task_done()

    async def _process(self, job: Job) -> None:
        job.attempts += 1
        try:
            await self._handlers[job.kind](job)
            metrics.inc("argus_jobs_total", labels={"kind": job.kind, "outcome": "ok"})
        except Exception as exc:
            job.last_error = f"{type(exc).__name__}: {exc}"
            retryable = isinstance(exc, ArgusError) and exc.retryable
            if retryable and job.attempts < self._max_attempts:
                metrics.inc("argus_jobs_total", labels={"kind": job.kind, "outcome": "retry"})
                delay = self._backoff * 2 ** (job.attempts - 1)
                log.warning("job failed, retrying", extra={"job_id": job.id, "delay_s": delay})
                task = asyncio.create_task(self._requeue_later(job, delay))
                self._pending_retries.add(task)
                task.add_done_callback(self._pending_retries.discard)
            else:
                metrics.inc("argus_jobs_total", labels={"kind": job.kind, "outcome": "dead"})
                log.exception("job dead-lettered", extra={"job_id": job.id})
                self.dead_letters.append(job)

    async def _requeue_later(self, job: Job, delay: float) -> None:
        await asyncio.sleep(delay)
        await self._queue.put(job)
