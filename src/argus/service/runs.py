"""Run lifecycle use cases: submit, execute, query."""

from __future__ import annotations

from typing import Any

from argus.core.errors import ArgusError, BudgetExceededError
from argus.core.ids import utcnow
from argus.core.models import Brief, ResearchRequest, Run, RunStatus
from argus.observability import get_logger
from argus.queue import Job, TaskQueue
from argus.runtime import Engine
from argus.service.events import EventBus
from argus.storage import Repository

log = get_logger(__name__)

JOB_KIND = "research.run"


class RunService:
    def __init__(
        self, engine: Engine, repo: Repository, queue: TaskQueue, events: EventBus
    ) -> None:
        self.engine = engine
        self.repo = repo
        self.queue = queue
        self.events = events

    async def submit(self, request: ResearchRequest) -> Run:
        run = Run(request=request)
        await self.repo.save_run(run)
        await self.events.publish(run.id, {"type": "run.queued", "run_id": run.id})
        await self.queue.enqueue(JOB_KIND, {"run_id": run.id})
        return run

    async def handle_job(self, job: Job) -> None:
        await self.execute(job.payload["run_id"])

    async def execute(self, run_id: str) -> Run:
        run = await self.repo.get_run(run_id)
        if run.status.terminal:
            return run  # idempotent: a redelivered job must not re-run a finished run
        run.status = RunStatus.RUNNING
        await self.repo.save_run(run)
        await self.events.publish(run_id, {"type": "run.started", "run_id": run_id})

        async def emit(kind: str, data: dict[str, Any]) -> None:
            await self.events.publish(run_id, {"type": kind, "run_id": run_id, **data})

        try:
            result = await self.engine.research(run.request, run_id=run_id, emit=emit)
        except BudgetExceededError as exc:
            return await self._fail(run, f"budget exceeded: {exc.message}")
        except ArgusError as exc:
            if exc.retryable:
                run.status = RunStatus.QUEUED
                await self.repo.save_run(run)
                raise
            return await self._fail(run, exc.message)
        except Exception as exc:
            log.exception("run crashed", extra={"run_id": run_id})
            return await self._fail(run, f"internal error: {type(exc).__name__}")

        await self.repo.save_brief(result.brief)
        run.status = RunStatus.SUCCEEDED
        run.brief_id = result.brief.id
        run.trace_id = result.trace_id
        run.usage = result.usage
        await self.repo.save_run(run)
        await self.events.publish(
            run_id,
            {
                "type": "run.succeeded",
                "run_id": run_id,
                "brief_id": result.brief.id,
                "groundedness": result.brief.groundedness,
            },
        )
        await self.events.close(run_id)
        return run

    async def _fail(self, run: Run, error: str) -> Run:
        run.status = RunStatus.FAILED
        run.error = error
        await self.repo.save_run(run)
        await self.events.publish(run.id, {"type": "run.failed", "run_id": run.id, "error": error})
        await self.events.close(run.id)
        return run

    async def cancel(self, run_id: str) -> Run:
        run = await self.repo.get_run(run_id)
        if not run.status.terminal:
            run.status = RunStatus.CANCELLED
            run.updated_at = utcnow()
            await self.repo.save_run(run)
            await self.events.close(run_id)
        return run

    async def get_run(self, run_id: str) -> Run:
        return await self.repo.get_run(run_id)

    async def list_runs(self, limit: int = 50, status: RunStatus | None = None) -> list[Run]:
        return await self.repo.list_runs(limit=limit, status=status)

    async def get_brief(self, brief_id: str) -> Brief:
        return await self.repo.get_brief(brief_id)
