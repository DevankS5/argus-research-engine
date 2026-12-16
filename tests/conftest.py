from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import pytest

from argus.core.config import Settings
from argus.observability import Tracer, metrics
from argus.observability.tracing import InMemoryExporter, set_tracer
from argus.runtime import Engine


@pytest.fixture
def settings(tmp_path) -> Settings:  # type: ignore[no-untyped-def]
    return Settings(
        environment="test",
        observability={"trace_exporter": "memory", "log_json": False, "log_level": "WARNING"},
        storage={"sqlite_path": tmp_path / "argus.sqlite3"},
        queue={"workers": 1, "backoff_base_s": 0.01},
    )


@pytest.fixture(autouse=True)
def fresh_observability() -> Iterator[InMemoryExporter]:
    exporter = InMemoryExporter()
    set_tracer(Tracer(exporter))
    metrics.reset()
    yield exporter


@pytest.fixture
async def engine(settings: Settings) -> AsyncIterator[Engine]:
    async with Engine.from_settings(settings, configure=False) as eng:
        yield eng
