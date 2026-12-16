"""Error hierarchy.

Every failure that crosses a module boundary is an ``ArgusError``. Callers can
catch the base class at the edges (API, CLI, worker) and the specific subclass
where they intend to recover.
"""

from __future__ import annotations


class ArgusError(Exception):
    """Base class for all domain errors."""

    retryable: bool = False

    def __init__(self, message: str, *, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.message = message
        if cause is not None:
            self.__cause__ = cause


class ConfigurationError(ArgusError):
    """Settings are missing, malformed or mutually inconsistent."""


class ProviderError(ArgusError):
    """An LLM or embedding provider failed."""


class TransientProviderError(ProviderError):
    """A provider failure that is worth retrying (timeouts, 429, 5xx)."""

    retryable = True


class StructuredOutputError(ProviderError):
    """A model response could not be parsed into the requested schema."""

    retryable = True


class ToolError(ArgusError):
    """A tool call failed."""


class ToolNotFoundError(ToolError):
    """The planner referenced a tool that is not registered."""


class BudgetExceededError(ArgusError):
    """A run exhausted its token, cost or wall-clock budget."""


class GuardrailViolationError(ArgusError):
    """Content was rejected by a guardrail."""

    def __init__(self, rule: str, message: str) -> None:
        super().__init__(f"[{rule}] {message}")
        self.rule = rule


class PlanValidationError(ArgusError):
    """A plan produced by the planner is not a valid DAG over known agents."""


class NotFoundError(ArgusError):
    """A requested entity does not exist."""
