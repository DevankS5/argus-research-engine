"""Turning free-form model output into validated objects.

Models wrap JSON in prose, code fences or trailing commentary. ``extract_json``
finds the first balanced JSON object or array without using regex
backtracking, then ``parse_model`` validates it against a pydantic schema.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from argus.core.errors import StructuredOutputError

T = TypeVar("T", bound=BaseModel)

_PAIRS = {"{": "}", "[": "]"}


def extract_json(text: str) -> Any:
    start = next((i for i, ch in enumerate(text) if ch in _PAIRS), None)
    if start is None:
        raise StructuredOutputError("no JSON object found in model output")
    stack: list[str] = []
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in _PAIRS:
            stack.append(_PAIRS[ch])
        elif stack and ch == stack[-1]:
            stack.pop()
            if not stack:
                candidate = text[start : idx + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError as exc:
                    raise StructuredOutputError(f"invalid JSON: {exc}") from exc
    raise StructuredOutputError("unterminated JSON in model output")


def parse_model(text: str, schema: type[T]) -> T:
    data = extract_json(text)
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        raise StructuredOutputError(
            f"output does not match {schema.__name__}: {exc.error_count()} errors",
            cause=exc,
        ) from exc


def schema_hint(schema: type[BaseModel]) -> str:
    """Compact JSON schema to paste into prompts."""
    return json.dumps(schema.model_json_schema(), separators=(",", ":"))
