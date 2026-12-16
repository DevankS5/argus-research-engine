"""Minimal, dependency-free tracing.

The shape deliberately mirrors OpenTelemetry (trace id, span id, parent,
attributes, events, status) so an OTLP exporter can be dropped in later
without touching call sites. Context propagates through ``contextvars``, which
means spans nest correctly across ``asyncio`` tasks spawned with
``asyncio.create_task`` or ``TaskGroup``.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

_current: ContextVar[Span | None] = ContextVar("argus_current_span", default=None)


def _hex(nbytes: int) -> str:
    return os.urandom(nbytes).hex()


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    start_ns: int = field(default_factory=time.time_ns)
    end_ns: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    error: str | None = None

    def set(self, **attributes: Any) -> None:
        self.attributes.update(attributes)

    def add_event(self, name: str, **attributes: Any) -> None:
        self.events.append({"name": name, "ts_ns": time.time_ns(), **attributes})

    def incr(self, key: str, amount: float = 1) -> None:
        self.attributes[key] = self.attributes.get(key, 0) + amount

    @property
    def duration_ms(self) -> float | None:
        if self.end_ns is None:
            return None
        return (self.end_ns - self.start_ns) / 1e6

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["duration_ms"] = self.duration_ms
        return data


class SpanExporter(Protocol):
    def export(self, span: Span) -> None: ...


class NullExporter:
    def export(self, span: Span) -> None:
        return None


class InMemoryExporter:
    """Keeps finished spans in memory; used by tests and the ``/runs/{id}/trace`` API."""

    def __init__(self, max_spans: int = 50_000) -> None:
        self._spans: list[Span] = []
        self._max = max_spans

    def export(self, span: Span) -> None:
        self._spans.append(span)
        if len(self._spans) > self._max:
            del self._spans[: len(self._spans) - self._max]

    def spans(self, trace_id: str | None = None) -> list[Span]:
        if trace_id is None:
            return list(self._spans)
        return [s for s in self._spans if s.trace_id == trace_id]

    def clear(self) -> None:
        self._spans.clear()


class JsonlExporter(InMemoryExporter):
    """Appends one JSON object per span to ``<dir>/<trace_id>.jsonl``."""

    def __init__(self, directory: Path) -> None:
        super().__init__()
        self._dir = directory
        self._dir.mkdir(parents=True, exist_ok=True)

    def export(self, span: Span) -> None:
        super().export(span)
        path = self._dir / f"{span.trace_id}.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(span.to_dict(), default=str) + "\n")


class Tracer:
    def __init__(self, exporter: SpanExporter | None = None) -> None:
        self.exporter: SpanExporter = exporter or NullExporter()

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        parent = _current.get()
        span = Span(
            name=name,
            trace_id=parent.trace_id if parent else _hex(16),
            span_id=_hex(8),
            parent_id=parent.span_id if parent else None,
            attributes=dict(attributes),
        )
        token = _current.set(span)
        try:
            yield span
        except BaseException as exc:
            span.status = "error"
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.end_ns = time.time_ns()
            _current.reset(token)
            self.exporter.export(span)


def current_span() -> Span | None:
    return _current.get()


_tracer = Tracer(InMemoryExporter())


def get_tracer() -> Tracer:
    return _tracer


def set_tracer(tracer: Tracer) -> None:
    global _tracer  # noqa: PLW0603 - process-wide singleton by design
    _tracer = tracer
