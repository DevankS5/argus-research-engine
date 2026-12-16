"""Identifier and clock helpers.

IDs are prefixed, sortable and URL safe (``run_01J...``). Sortability makes
log scanning and pagination trivial without a separate ``created_at`` index.
"""

from __future__ import annotations

import hashlib
import os
import time
from datetime import UTC, datetime

_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford base32


def _encode(value: int, length: int) -> str:
    chars = []
    for _ in range(length):
        value, rem = divmod(value, 32)
        chars.append(_ALPHABET[rem])
    return "".join(reversed(chars))


def new_id(prefix: str) -> str:
    """Return a ULID-style identifier: 48-bit ms timestamp + 80 random bits."""
    millis = int(time.time() * 1000)
    rand = int.from_bytes(os.urandom(10), "big")
    return f"{prefix}_{_encode(millis, 10)}{_encode(rand, 16)}"


def content_hash(*parts: str, length: int = 16) -> str:
    """Stable digest used for dedup keys and cache keys."""
    digest = hashlib.blake2b(digest_size=32)
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\x1f")
    return digest.hexdigest()[:length]


def utcnow() -> datetime:
    return datetime.now(UTC)
