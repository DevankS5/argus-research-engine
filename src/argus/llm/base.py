"""The provider contract.

Anything that can turn a ``CompletionRequest`` into a ``Completion`` is a
provider. Retries, fallbacks, budgets, tracing and JSON repair live one level
up in ``LLMClient`` so that each provider stays a thin, honest transport.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from argus.llm.types import Completion, CompletionRequest


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    model: str

    async def complete(self, request: CompletionRequest) -> Completion: ...

    async def aclose(self) -> None: ...
