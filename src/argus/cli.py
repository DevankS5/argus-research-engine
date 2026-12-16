"""Command-line interface.

argus research "agent reliability" --out brief.md
argus serve --port 8080
argus eval
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

import typer

from argus.core.config import Settings, get_settings
from argus.core.models import ResearchRequest, SourceKind
from argus.reporting import render_markdown

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Argus research engine")


def _settings(verbose: bool) -> Settings:
    settings = get_settings()
    obs = settings.observability.model_copy(
        update={"log_level": "INFO" if verbose else "WARNING", "log_json": False}
    )
    return settings.model_copy(update={"observability": obs})


@app.command()
def research(
    topic: Annotated[str, typer.Argument(help="What to research")],
    out: Annotated[Path | None, typer.Option(help="Write the markdown brief here")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the brief as JSON")] = False,
    lookback_days: Annotated[int, typer.Option(min=1, max=365)] = 14,
    max_documents: Annotated[int, typer.Option(min=1, max=200)] = 25,
    source: Annotated[list[SourceKind] | None, typer.Option(help="Repeatable")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run the full agent pipeline once and print the brief."""
    from argus.runtime import Engine

    request = ResearchRequest(
        topic=topic,
        lookback_days=lookback_days,
        max_documents=max_documents,
        sources=tuple(source) if source else (SourceKind.PAPER, SourceKind.REPOSITORY),
    )

    async def go() -> dict[str, Any]:
        async def progress(kind: str, data: dict[str, Any]) -> None:
            if kind == "agent.finished":
                typer.secho(
                    f"  ✓ {data['agent']:<10} {data['elapsed_s']:.2f}s", fg="green", err=True
                )
            elif kind == "scout.summary" and data["quarantined"]:
                typer.secho(
                    f"    ⚠ {data['quarantined']} document(s) quarantined (prompt injection)",
                    fg="red",
                    err=True,
                )
            elif kind == "verify.round":
                typer.secho(
                    f"    ↻ revision {data['revision']} groundedness {data['groundedness']:.0%}",
                    fg="yellow",
                    err=True,
                )

        async with Engine.from_settings(_settings(verbose)) as engine:
            result = await engine.research(request, emit=progress)
        return {"brief": result.brief, "usage": result.usage, "trace_id": result.trace_id}

    output = asyncio.run(go())
    brief = output["brief"]
    if as_json:
        typer.echo(brief.model_dump_json(indent=2))
    else:
        markdown = render_markdown(brief)
        if out:
            out.write_text(markdown, encoding="utf-8")
            typer.secho(f"brief written to {out}", fg="cyan", err=True)
        else:
            typer.echo(markdown)
    typer.secho(
        f"usage: {json.dumps(output['usage'])} trace={output['trace_id']}",
        fg="bright_black",
        err=True,
    )


@app.command()
def serve(
    host: Annotated[str | None, typer.Option()] = None,
    port: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Start the HTTP API."""
    import uvicorn

    from argus.api import create_app

    settings = get_settings()
    uvicorn.run(
        create_app(settings),
        host=host or settings.api.host,
        port=port or settings.api.port,
        log_config=None,
    )


@app.command(name="eval")
def run_eval(
    dataset: Annotated[Path | None, typer.Option(help="Eval cases (YAML)")] = None,
    report: Annotated[Path | None, typer.Option(help="Write JSON report here")] = None,
    fail_under: Annotated[float, typer.Option(help="Exit 1 if mean score is lower")] = 0.0,
) -> None:
    """Run the evaluation suite and print a scorecard."""
    from argus.evals.harness import run_suite

    result = asyncio.run(run_suite(_settings(False), dataset))
    typer.echo(result.render_table())
    if report:
        report.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    if result.mean_score < fail_under:
        raise typer.Exit(code=1)


@app.command()
def config() -> None:
    """Print the effective configuration with secrets masked."""
    typer.echo(get_settings().model_dump_json(indent=2))


if __name__ == "__main__":  # pragma: no cover
    app()
