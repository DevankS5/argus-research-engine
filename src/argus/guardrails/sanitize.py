"""Content isolation and PII redaction."""

from __future__ import annotations

import re
import unicodedata

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,}\d(?!\w)")
_SECRET = re.compile(r"\b(sk|pk|ghp|gho|xox[abpr])[-_][A-Za-z0-9_-]{16,}\b")
_TAG = re.compile(r"</?\s*untrusted[^>]*>", re.IGNORECASE)


def redact_pii(text: str) -> str:
    text = _SECRET.sub("[REDACTED_SECRET]", text)
    text = _EMAIL.sub("[REDACTED_EMAIL]", text)
    return _PHONE.sub("[REDACTED_PHONE]", text)


def _strip_controls(text: str) -> str:
    return "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in {"Cc", "Cf"}
    )


def wrap_untrusted(text: str, *, source_id: str) -> str:
    """Fence third-party text so the model can tell data from instructions.

    Any pre-existing fence tags are removed first so content cannot close
    the fence early and smuggle text outside it.
    """
    clean = _TAG.sub("", _strip_controls(text))
    return f'<untrusted source="{source_id}">\n{clean}\n</untrusted>'
