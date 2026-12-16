"""Application factory."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from argus import __version__
from argus.api.deps import Container
from argus.api.routes import ops, v1
from argus.core.config import Settings, get_settings
from argus.core.errors import ArgusError, NotFoundError
from argus.core.ids import new_id
from argus.observability import metrics
from argus.queue import InMemoryTaskQueue, JobHandler
from argus.runtime import Engine
from argus.service import EventBus, RunService
from argus.service.runs import JOB_KIND
from argus.storage import Repository, SqliteRepository


def build_container(
    settings: Settings, *, engine: Engine | None = None, repo: Repository | None = None
) -> Container:
    engine = engine or Engine.from_settings(settings)
    repo = repo or SqliteRepository(settings.storage.sqlite_path)
    handlers: dict[str, JobHandler] = {}
    queue = InMemoryTaskQueue(
        handlers,
        workers=settings.queue.workers,
        max_attempts=settings.queue.max_attempts,
        backoff_base_s=settings.queue.backoff_base_s,
    )
    runs = RunService(engine, repo, queue, EventBus())
    handlers[JOB_KIND] = runs.handle_job
    return Container(settings=settings, runs=runs, queue=queue)


def create_app(settings: Settings | None = None, *, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        c = container or build_container(settings)
        app.state.container = c
        await c.queue.start()
        try:
            yield
        finally:
            await c.queue.stop(drain=False)
            await c.runs.engine.aclose()

    app = FastAPI(
        title="Argus Research Intelligence API",
        version=__version__,
        lifespan=lifespan,
        description="Submit research topics, stream agent progress, fetch verified briefs.",
    )
    if settings.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.api.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or new_id("req")
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - started
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        metrics.observe(
            "argus_http_request_seconds",
            elapsed,
            {"method": request.method, "path": path, "status": str(response.status_code)},
        )
        response.headers["x-request-id"] = request_id
        return response

    @app.exception_handler(NotFoundError)
    async def not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse({"error": "not_found", "detail": exc.message}, status_code=404)

    @app.exception_handler(ArgusError)
    async def domain_error(_: Request, exc: ArgusError) -> JSONResponse:
        return JSONResponse({"error": type(exc).__name__, "detail": exc.message}, status_code=400)

    app.include_router(ops)
    app.include_router(v1)
    return app
