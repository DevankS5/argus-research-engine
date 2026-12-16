import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from argus.core.config import Settings
from argus.core.errors import ConfigurationError, NotFoundError, TransientProviderError
from argus.core.ids import content_hash, new_id
from argus.core.models import Brief, ResearchRequest, Run, RunStatus
from argus.observability import Tracer, metrics
from argus.observability.tracing import InMemoryExporter, JsonlExporter
from argus.queue import InMemoryTaskQueue, Job
from argus.storage import InMemoryRepository, SqliteRepository


def test_ids_are_prefixed_unique_and_sortable() -> None:
    ids = [new_id("run") for _ in range(50)]
    assert len(set(ids)) == 50
    assert all(i.startswith("run_") and len(i) == 30 for i in ids)
    assert content_hash("a", "b") == content_hash("a", "b") != content_hash("ab")


def test_settings_env_override_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARGUS__LLM__TEMPERATURE", "0.7")
    monkeypatch.setenv("ARGUS__AGENTS__MAX_REVISIONS", "3")
    s = Settings()
    assert s.llm.temperature == 0.7
    assert s.agents.max_revisions == 3
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(retrieval={"chunk_tokens": 32, "chunk_overlap": 32})
    with pytest.raises(ValidationError, match="mock LLM"):
        Settings(environment="prod")


def test_settings_yaml_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("llm:\n  model: from-yaml\nagents:\n  max_claims: 3\n")
    monkeypatch.setenv("ARGUS_CONFIG", str(cfg))
    monkeypatch.setenv("ARGUS__AGENTS__MAX_CLAIMS", "5")  # env beats file
    s = Settings()
    assert s.llm.model == "from-yaml"
    assert s.agents.max_claims == 5
    monkeypatch.setenv("ARGUS_CONFIG", str(tmp_path / "missing.yaml"))
    with pytest.raises(ConfigurationError):
        Settings()


def test_tracer_nests_spans_and_records_errors(tmp_path: Path) -> None:
    exporter = JsonlExporter(tmp_path)
    tracer = Tracer(exporter)
    with tracer.span("root") as root, tracer.span("child", k=1) as child:
        child.add_event("hello")
    with pytest.raises(RuntimeError), tracer.span("bad"):
        raise RuntimeError("x")
    spans = {s.name: s for s in exporter.spans()}
    assert spans["child"].parent_id == root.span_id
    assert spans["child"].trace_id == root.trace_id
    assert spans["bad"].status == "error"
    lines = (tmp_path / f"{root.trace_id}.jsonl").read_text().splitlines()
    assert {json.loads(line)["name"] for line in lines} == {"root", "child"}


async def test_spans_propagate_across_tasks() -> None:
    exporter = InMemoryExporter()
    tracer = Tracer(exporter)

    async def child(i: int) -> None:
        with tracer.span(f"c{i}"):
            await asyncio.sleep(0)

    with tracer.span("parent") as parent:
        await asyncio.gather(*(child(i) for i in range(3)))
    assert all(s.parent_id == parent.span_id for s in exporter.spans() if s.name != "parent")


def test_metrics_prometheus_rendering() -> None:
    metrics.inc("x_total", labels={"a": "1"})
    metrics.inc("x_total", 2, labels={"a": "1"})
    metrics.observe("lat_seconds", 0.2)
    text = metrics.render_prometheus()
    assert 'x_total{a="1"} 3.0' in text
    assert 'lat_seconds_bucket{le="0.25"} 1.0' in text
    assert "lat_seconds_count 1.0" in text


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_repository_roundtrip(backend: str, tmp_path: Path) -> None:
    repo = (
        InMemoryRepository() if backend == "memory" else SqliteRepository(tmp_path / "db.sqlite3")
    )
    run = Run(request=ResearchRequest(topic="agent evals"))
    await repo.save_run(run)
    run.status = RunStatus.SUCCEEDED
    await repo.save_run(run)
    assert (await repo.get_run(run.id)).status is RunStatus.SUCCEEDED
    assert [r.id for r in await repo.list_runs(status=RunStatus.SUCCEEDED)] == [run.id]
    assert await repo.list_runs(status=RunStatus.FAILED) == []
    brief = Brief(
        run_id=run.id, topic="t", headline="h1 h2", summary="s" * 20, claims=(), top_documents=()
    )
    await repo.save_brief(brief)
    assert (await repo.get_brief(brief.id)).headline == "h1 h2"
    with pytest.raises(NotFoundError):
        await repo.get_run("run_missing")
    with pytest.raises(NotFoundError):
        await repo.get_brief("brf_missing")


async def test_queue_retries_retryable_jobs_and_dead_letters_others() -> None:
    seen: list[str] = []

    async def flaky(job: Job) -> None:
        seen.append(job.payload["name"])
        if job.payload["name"] == "transient" and job.attempts < 2:
            raise TransientProviderError("blip")
        if job.payload["name"] == "fatal":
            raise ValueError("bad")

    queue = InMemoryTaskQueue({"j": flaky}, workers=2, max_attempts=3, backoff_base_s=0.01)
    await queue.start()
    await queue.enqueue("j", {"name": "ok"})
    await queue.enqueue("j", {"name": "transient"})
    await queue.enqueue("j", {"name": "fatal"})
    for _ in range(100):
        if seen.count("transient") == 2 and queue.dead_letters:
            break
        await asyncio.sleep(0.01)
    await queue.stop()
    assert seen.count("transient") == 2
    assert [j.payload["name"] for j in queue.dead_letters] == ["fatal"]
    with pytest.raises(ValueError):
        await queue.enqueue("unknown", {})
