"""Versioned API routes."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Response, status
from fastapi.responses import PlainTextResponse, StreamingResponse

from argus.api.deps import Container, RunsDep, get_container, require_api_key
from argus.core.models import Brief, ResearchRequest, Run, RunStatus
from argus.observability import get_tracer, metrics
from argus.observability.tracing import InMemoryExporter
from argus.reporting import render_markdown

ops = APIRouter(tags=["ops"])
v1 = APIRouter(prefix="/v1", tags=["runs"], dependencies=[Depends(require_api_key)])


@ops.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@ops.get("/readyz")
async def readyz(container: Annotated[Container, Depends(get_container)]) -> dict[str, Any]:
    return {"status": "ready", "queue_depth": container.queue.depth}


@ops.get("/metrics", response_class=PlainTextResponse)
async def prometheus() -> str:
    return metrics.render_prometheus()


@v1.post("/runs", status_code=status.HTTP_202_ACCEPTED)
async def create_run(body: ResearchRequest, runs: RunsDep, response: Response) -> Run:
    run = await runs.submit(body)
    response.headers["Location"] = f"/v1/runs/{run.id}"
    return run


@v1.get("/runs")
async def list_runs(
    runs: RunsDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    status_filter: Annotated[RunStatus | None, Query(alias="status")] = None,
) -> list[Run]:
    return await runs.list_runs(limit=limit, status=status_filter)


@v1.get("/runs/{run_id}")
async def get_run(run_id: str, runs: RunsDep) -> Run:
    return await runs.get_run(run_id)


@v1.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str, runs: RunsDep) -> Run:
    return await runs.cancel(run_id)


@v1.get("/runs/{run_id}/events")
async def stream_events(run_id: str, runs: RunsDep) -> StreamingResponse:
    await runs.get_run(run_id)  # 404 early for unknown runs

    async def sse() -> AsyncIterator[bytes]:
        async for event in runs.events.subscribe(run_id):
            yield f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n".encode()

    return StreamingResponse(sse(), media_type="text/event-stream")


@v1.get("/runs/{run_id}/trace")
async def get_trace(run_id: str, runs: RunsDep) -> list[dict[str, Any]]:
    run = await runs.get_run(run_id)
    exporter = get_tracer().exporter
    if run.trace_id is None or not isinstance(exporter, InMemoryExporter):
        return []
    return [s.to_dict() for s in exporter.spans(run.trace_id)]


@v1.get("/briefs/{brief_id}")
async def get_brief(brief_id: str, runs: RunsDep) -> Brief:
    return await runs.get_brief(brief_id)


@v1.get("/briefs/{brief_id}/markdown", response_class=PlainTextResponse)
async def get_brief_markdown(brief_id: str, runs: RunsDep) -> str:
    return render_markdown(await runs.get_brief(brief_id))
