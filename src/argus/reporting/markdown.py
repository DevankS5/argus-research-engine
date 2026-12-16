"""Markdown rendering of a brief, with numbered citations."""

from __future__ import annotations

from argus.core.models import Brief, Verdict

_BADGE = {
    Verdict.SUPPORTED: "verified",
    Verdict.PARTIAL: "partially supported",
    Verdict.UNSUPPORTED: "unsupported",
}


def render_markdown(brief: Brief) -> str:
    sources: dict[str, int] = {}

    def cite(url: str) -> int:
        return sources.setdefault(url, len(sources) + 1)

    lines = [
        f"# {brief.headline}",
        "",
        f"_Topic: {brief.topic} · groundedness {brief.groundedness:.0%} · "
        f"{brief.created_at:%Y-%m-%d %H:%M} UTC_",
        "",
        brief.summary,
        "",
        "## Findings",
        "",
    ]
    for claim in brief.claims:
        refs = ", ".join(f"[{cite(str(e.url))}]" for e in claim.evidence)
        badge = _BADGE.get(claim.verdict, "unreviewed") if claim.verdict else "unreviewed"
        lines.append(f"- {claim.statement} {refs} — *{badge}, confidence {claim.confidence:.2f}*")
        if claim.critique and claim.verdict is not Verdict.SUPPORTED:
            lines.append(f"  - Reviewer: {claim.critique}")
    if brief.top_documents:
        lines += [
            "",
            "## Highest-signal sources",
            "",
            "| Source | Kind | Signal | Relevance | Novelty | Momentum |",
            "|---|---|---|---|---|---|",
        ]
        for ranked in brief.top_documents[:10]:
            d, s = ranked.document, ranked.score
            lines.append(
                f"| [{d.title}]({d.url}) | {d.kind.value} | {s.composite:.2f} | "
                f"{s.relevance:.2f} | {s.novelty:.2f} | {s.momentum:.2f} |"
            )
    if brief.open_questions:
        lines += ["", "## Open questions", ""]
        lines += [f"- {q}" for q in brief.open_questions]
    if sources:
        lines += ["", "## References", ""]
        lines += [f"{n}. <{url}>" for url, n in sources.items()]
    return "\n".join(lines) + "\n"
