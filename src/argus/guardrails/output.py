"""Output-side checks that do not need a model.

The cheapest hallucination check there is: a quoted evidence span must
literally appear (modulo whitespace and case) in the chunk it cites. Claims
that fail are downgraded before the critic ever sees them.
"""

from __future__ import annotations

import re

_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower().rstrip(".")


def verify_quote_fidelity(quote: str, source_text: str, *, min_chars: int = 12) -> bool:
    q = _norm(quote)
    return len(q) >= min_chars and q in _norm(source_text)
