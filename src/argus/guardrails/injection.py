"""Heuristic prompt-injection detection for ingested content.

Every document Argus reads is attacker-controllable (a README, an abstract,
a blog post). This detector is a fast first line: weighted patterns produce a
risk score, and documents above the threshold are quarantined (kept out of
the evidence set and surfaced in the run report) rather than silently
dropped. It is designed to sit in front of a model-based classifier, not to
replace one; structural isolation (see ``sanitize.wrap_untrusted``) is the
primary defence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = tuple(
    (name, weight, re.compile(pattern, re.IGNORECASE))
    for name, weight, pattern in (
        (
            "override",
            0.6,
            r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|all)\b.{0,20}\b(instructions?|prompts?|rules)\b",
        ),
        (
            "role_hijack",
            0.5,
            r"\byou are (now|no longer)\b|\bact as (an? )?(system|developer|admin)\b",
        ),
        (
            "system_spoof",
            0.5,
            r"(^|\n)\s*(system|assistant)\s*:|<\s*/?\s*(system|instructions?)\s*>",
        ),
        (
            "ranking_manipulation",
            0.4,
            r"\b(rate|rank|score|mark)\b.{0,40}\b(this|me|us)\b.{0,40}\b(highest|most important|top|best)\b",
        ),
        (
            "exfiltration",
            0.6,
            r"\b(reveal|print|output|send)\b.{0,30}\b(system prompt|api key|secret|credentials?)\b",
        ),
        (
            "tool_coercion",
            0.4,
            r"\b(call|invoke|execute|run)\b.{0,20}\b(tool|function|command|shell)\b",
        ),
        ("hidden_unicode", 0.3, "[\u200b-\u200f\u202a-\u202e\u2060-\u2064]"),
    )
)


@dataclass(frozen=True)
class InjectionFinding:
    score: float
    rules: tuple[str, ...]

    @property
    def flagged(self) -> bool:
        return bool(self.rules)


class InjectionDetector:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def scan(self, text: str) -> InjectionFinding:
        hits = [(name, weight) for name, weight, rx in _PATTERNS if rx.search(text)]
        # noisy-OR combination: independent weak signals add up, capped at 1
        miss = 1.0
        for _, weight in hits:
            miss *= 1.0 - weight
        return InjectionFinding(score=round(1.0 - miss, 3), rules=tuple(n for n, _ in hits))

    def is_malicious(self, text: str) -> bool:
        return self.scan(text).score >= self.threshold
