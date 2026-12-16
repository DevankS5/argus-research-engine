"""Run and brief repositories.

SQLite is the default because it is zero-ops and transactional, and the
write volume (one run row, a few updates, one brief) is tiny. Rows store the
pydantic JSON so the schema evolves with the model; the few columns we query
on are promoted to real columns. Calls go through ``asyncio.to_thread`` so
the event loop never blocks on disk. Postgres is a drop-in implementation of
the same protocol when multiple API replicas need to share state.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path
from typing import Protocol, runtime_checkable

from argus.core.errors import NotFoundError
from argus.core.ids import utcnow
from argus.core.models import Brief, Run, RunStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          TEXT PRIMARY KEY,
    status      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    body        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_status_created ON runs(status, created_at DESC);
CREATE TABLE IF NOT EXISTS briefs (
    id          TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL REFERENCES runs(id),
    created_at  TEXT NOT NULL,
    body        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS briefs_run ON briefs(run_id);
"""


@runtime_checkable
class Repository(Protocol):
    async def save_run(self, run: Run) -> None: ...

    async def get_run(self, run_id: str) -> Run: ...

    async def list_runs(self, *, limit: int = 50, status: RunStatus | None = None) -> list[Run]: ...

    async def save_brief(self, brief: Brief) -> None: ...

    async def get_brief(self, brief_id: str) -> Brief: ...


class InMemoryRepository:
    def __init__(self) -> None:
        self._runs: dict[str, Run] = {}
        self._briefs: dict[str, Brief] = {}

    async def save_run(self, run: Run) -> None:
        run.updated_at = utcnow()
        self._runs[run.id] = run.model_copy(deep=True)

    async def get_run(self, run_id: str) -> Run:
        try:
            return self._runs[run_id].model_copy(deep=True)
        except KeyError as exc:
            raise NotFoundError(f"run {run_id} not found") from exc

    async def list_runs(self, *, limit: int = 50, status: RunStatus | None = None) -> list[Run]:
        runs = [r for r in self._runs.values() if status is None or r.status is status]
        runs.sort(key=lambda r: r.created_at, reverse=True)
        return [r.model_copy(deep=True) for r in runs[:limit]]

    async def save_brief(self, brief: Brief) -> None:
        self._briefs[brief.id] = brief

    async def get_brief(self, brief_id: str) -> Brief:
        try:
            return self._briefs[brief_id]
        except KeyError as exc:
            raise NotFoundError(f"brief {brief_id} not found") from exc


class SqliteRepository:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._lock = threading.Lock()

    def _exec(self, sql: str, params: tuple[object, ...] = ()) -> list[tuple[str, ...]]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    async def save_run(self, run: Run) -> None:
        run.updated_at = utcnow()
        await asyncio.to_thread(
            self._exec,
            "INSERT INTO runs (id, status, created_at, updated_at, body) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET status=excluded.status, "
            "updated_at=excluded.updated_at, body=excluded.body",
            (
                run.id,
                run.status.value,
                run.created_at.isoformat(),
                run.updated_at.isoformat(),
                run.model_dump_json(),
            ),
        )

    async def get_run(self, run_id: str) -> Run:
        rows = await asyncio.to_thread(self._exec, "SELECT body FROM runs WHERE id = ?", (run_id,))
        if not rows:
            raise NotFoundError(f"run {run_id} not found")
        return Run.model_validate_json(rows[0][0])

    async def list_runs(self, *, limit: int = 50, status: RunStatus | None = None) -> list[Run]:
        if status is None:
            sql, params = "SELECT body FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
        else:
            sql = "SELECT body FROM runs WHERE status = ? ORDER BY created_at DESC LIMIT ?"
            params = (status.value, limit)  # type: ignore[assignment]
        rows = await asyncio.to_thread(self._exec, sql, params)
        return [Run.model_validate_json(r[0]) for r in rows]

    async def save_brief(self, brief: Brief) -> None:
        await asyncio.to_thread(
            self._exec,
            "INSERT OR REPLACE INTO briefs (id, run_id, created_at, body) VALUES (?, ?, ?, ?)",
            (brief.id, brief.run_id, brief.created_at.isoformat(), brief.model_dump_json()),
        )

    async def get_brief(self, brief_id: str) -> Brief:
        rows = await asyncio.to_thread(
            self._exec, "SELECT body FROM briefs WHERE id = ?", (brief_id,)
        )
        if not rows:
            raise NotFoundError(f"brief {brief_id} not found")
        return Brief.model_validate_json(rows[0][0])

    def close(self) -> None:
        self._conn.close()
