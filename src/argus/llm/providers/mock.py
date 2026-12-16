"""Deterministic offline provider.

The mock is a small rule-based "model" that understands the four agent
tasks well enough to produce realistic, schema-valid output from the
``<input>`` payload. It exists so that the full pipeline (including the
critic-revision loop) runs in CI and on a laptop with zero keys and zero
cost, and so tests can assert on exact outputs.

It deliberately overstates one claim on the first analyst pass. The critic
catches it and the revision drops the overstatement, which exercises the
feedback loop end to end.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from argus.llm.types import Completion, CompletionRequest, TokenUsage, estimate_tokens
from argus.retrieval.text import split_sentences, tokenize

Handler = Callable[[dict[str, Any]], dict[str, Any]]

_INPUT = re.compile(r"<input>\n(\{.*\})\n</input>", re.DOTALL)
_UNTRUSTED = re.compile(r"<untrusted[^>]*>\s*(.*?)\s*</untrusted>", re.DOTALL)
_NUMBER = re.compile(r"\d")
_OVERSTATEMENT = "It is now firmly established that "
_FINDING_CUES = (
    "we find",
    "improves",
    "reduces",
    "raises",
    "falls",
    "outperform",
    "underperform",
    "matches",
    "blocks",
    "correlates",
    "preserves",
    "degrades",
)


def _payload(request: CompletionRequest) -> dict[str, Any]:
    for message in request.messages:
        match = _INPUT.search(message.content)
        if match:
            data: dict[str, Any] = json.loads(match.group(1))
            return data
    return {}


def _plan(data: dict[str, Any]) -> dict[str, Any]:
    topic: str = data.get("topic", "")
    keywords = [t for t in tokenize(topic) if len(t) > 2][:4]
    queries = []
    for source in data.get("available_sources", []):
        queries.append({"source": source, "text": topic})
        if len(keywords) >= 2:
            queries.append({"source": source, "text": " ".join(keywords[:2])})
    return {
        "queries": queries,
        "focus_questions": [
            f"What measurable results have recently been reported on {topic}?",
            f"Which methods or systems for {topic} are gaining traction, and why?",
            f"What limitations, costs or risks are reported for {topic}?",
        ],
        "rationale": (
            f"Pair a direct query with a keyword query per source to balance recall on {topic}."
        ),
    }


def _sentence_score(sentence: str, question_terms: set[str]) -> float:
    terms = set(tokenize(sentence))
    overlap = len(terms & question_terms)
    cue = any(c in sentence.lower() for c in _FINDING_CUES)
    return overlap + (1.5 if _NUMBER.search(sentence) else 0) + (1.0 if cue else 0)


def _analyze(data: dict[str, Any]) -> dict[str, Any]:
    question_terms = set(tokenize(data.get("question", "")))
    criticised = {
        c.get("chunk_id") for c in data.get("critiques", []) if c.get("verdict") == "unsupported"
    }
    revising = bool(data.get("critiques"))
    claims: list[dict[str, Any]] = []
    for item in data.get("evidence", []):
        chunk_id = item["chunk_id"]
        if chunk_id in criticised:
            continue
        match = _UNTRUSTED.search(item["text"])
        text = match.group(1) if match else item["text"]
        sentences = [s for s in split_sentences(text) if len(s) > 30 and s[-1] in ".!?"]
        if not sentences:
            continue
        best = max(sentences, key=lambda s: _sentence_score(s, question_terms))
        score = _sentence_score(best, question_terms)
        if score < 2.0:
            continue
        statement = best.rstrip(".")
        if not revising and not claims:
            statement = _OVERSTATEMENT + statement[0].lower() + statement[1:]
        claims.append(
            {
                "statement": statement + ".",
                "chunk_id": chunk_id,
                "quote": best,
                "confidence": round(min(0.95, 0.5 + 0.08 * score), 2),
            }
        )
    claims.sort(key=lambda c: -c["confidence"])
    return {"claims": claims[: int(data.get("max_claims", 8))]}


def _critique(data: dict[str, Any]) -> dict[str, Any]:
    judgments = []
    for claim in data.get("claims", []):
        statement: str = claim["statement"]
        evidence = claim["evidence"].lower()
        s_terms = set(tokenize(statement))
        e_terms = set(tokenize(evidence))
        coverage = len(s_terms & e_terms) / max(1, len(s_terms))
        numbers_ok = all(n in evidence for n in re.findall(r"\d+(?:\.\d+)?%?", statement))
        if statement.startswith(_OVERSTATEMENT):
            verdict, note = (
                "partial",
                "Overstates certainty; the source reports a single study result.",
            )
        elif coverage >= 0.7 and numbers_ok:
            verdict, note = "supported", ""
        elif coverage >= 0.4:
            verdict, note = "partial", "Only partly reflected in the evidence."
        else:
            verdict, note = "unsupported", "The evidence does not state this."
        judgments.append({"claim_id": claim["claim_id"], "verdict": verdict, "critique": note})
    return {"judgments": judgments}


def _edit(data: dict[str, Any]) -> dict[str, Any]:
    claims = sorted(data.get("claims", []), key=lambda c: -c.get("confidence", 0))
    topic = data.get("topic", "the topic")
    summary = " ".join(c["statement"] for c in claims[:4]) or f"No verified findings on {topic}."
    headline = f"{len(claims)} verified findings on {topic}"[:150]
    return {
        "headline": headline,
        "summary": summary,
        "open_questions": [
            f"Do the reported gains on {topic} hold outside the benchmark settings used?",
            "Which results have been independently reproduced?",
        ],
    }


HANDLERS: dict[str, Handler] = {
    "planner": _plan,
    "analyst": _analyze,
    "critic": _critique,
    "editor": _edit,
}


class MockProvider:
    name = "mock"

    def __init__(self, model: str = "mock-1", handlers: dict[str, Handler] | None = None) -> None:
        self.model = model
        self._handlers = {**HANDLERS, **(handlers or {})}
        self.calls: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> Completion:
        self.calls.append(request)
        handler = self._handlers.get(request.task)
        text = "OK" if handler is None else json.dumps(handler(_payload(request)))
        prompt_text = (request.system or "") + "".join(m.content for m in request.messages)
        return Completion(
            text=text,
            model=self.model,
            provider=self.name,
            usage=TokenUsage(
                input_tokens=estimate_tokens(prompt_text), output_tokens=estimate_tokens(text)
            ),
            finish_reason="end_turn",
            latency_ms=1.0,
        )

    async def aclose(self) -> None:
        return None
