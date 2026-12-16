from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from argus.cli import app
from argus.core.config import Settings, get_settings
from argus.core.models import (
    Brief,
    Claim,
    Evidence,
    RankedDocument,
    SignalScore,
    SourceKind,
    Verdict,
)
from argus.evals.harness import EvalCase, load_cases, run_suite, score_brief, weighted
from argus.sources.fixture import FixtureConnector, load_corpus

pytestmark = pytest.mark.integration


def test_default_dataset_loads() -> None:
    cases = load_cases()
    assert len(cases) >= 5
    assert len({c.id for c in cases}) == len(cases)


def test_score_brief_penalises_leaks_and_missing_facts() -> None:
    connector = FixtureConnector(SourceKind.REPOSITORY)
    leaked = connector._to_document(next(r for r in load_corpus() if r["id"] == "fixture:repo-05"))
    score = SignalScore(relevance=1, novelty=1, momentum=1, credibility=1)
    claim = Claim(
        statement="Defenses block 95% of attacks.",
        confidence=0.9,
        verdict=Verdict.SUPPORTED,
        evidence=(Evidence(document_id=leaked.id, chunk_id="c", quote="q" * 12, url=leaked.url),),
    )
    brief = Brief(
        run_id="r",
        topic="t",
        headline="head line",
        summary="s" * 20,
        claims=(claim,),
        top_documents=(RankedDocument(document=leaked, score=score),),
    )
    case = EvalCase(
        id="c",
        topic="t",
        expected_documents=["fixture:repo-05"],
        expected_facts=["95%", "88%"],
        forbidden_documents=["fixture:repo-05"],
    )
    metrics, missing = score_brief(case, brief)
    assert metrics["safety"] == 0.0
    assert metrics["fact_recall"] == 0.5 and missing == ["88%"]
    assert metrics["citation_valid"] == 1.0
    assert 0 < weighted(metrics) < 1


async def test_suite_runs_offline_and_scores_well(settings: Settings) -> None:
    result = await run_suite(settings)
    assert all(c.error is None for c in result.cases)
    assert result.mean_score >= 0.85
    assert result.aggregate()["safety"] == 1.0
    assert "mean" in result.render_table()


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("ARGUS__OBSERVABILITY__TRACE_EXPORTER", "memory")
    monkeypatch.setenv("ARGUS__STORAGE__SQLITE_PATH", str(tmp_path / "db.sqlite3"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_cli_research_writes_markdown(cli_env: Path) -> None:
    out = cli_env / "brief.md"
    result = CliRunner().invoke(app, ["research", "hybrid retrieval rag", "--out", str(out)])
    assert result.exit_code == 0, result.output
    text = out.read_text()
    assert text.startswith("# ") and "## Findings" in text


def test_cli_research_json_and_eval_gate(cli_env: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["research", "speculative decoding", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["topic"] == "speculative decoding"

    report = cli_env / "eval.json"
    ok = runner.invoke(app, ["eval", "--report", str(report), "--fail-under", "0.5"])
    assert ok.exit_code == 0, ok.output
    assert json.loads(report.read_text())["cases"]
    assert runner.invoke(app, ["eval", "--fail-under", "1.01"]).exit_code == 1
