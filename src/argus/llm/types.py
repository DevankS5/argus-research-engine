"""Provider-neutral request/response types for language models."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


class CompletionRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    messages: tuple[Message, ...]
    system: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    json_mode: bool = False
    # A stable label for the kind of call ("plan", "extract_claims", ...). It
    # drives metrics, prompt caching keys and the deterministic mock provider.
    task: str = "generic"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def single(cls, prompt: str, **kwargs: Any) -> CompletionRequest:
        return cls(messages=(Message(role=Role.USER, content=prompt),), **kwargs)

    @property
    def prompt_chars(self) -> int:
        return sum(len(m.content) for m in self.messages) + len(self.system or "")


class TokenUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0


class Completion(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    model: str
    provider: str
    usage: TokenUsage = TokenUsage()
    finish_reason: str | None = None
    latency_ms: float = 0.0


def estimate_tokens(text: str) -> int:
    """Cheap, provider-agnostic estimate (~4 chars/token for English prose)."""
    return max(1, len(text) // 4)
