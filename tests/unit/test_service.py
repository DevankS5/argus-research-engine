from __future__ import annotations

import asyncio
from typing import Any

import pytest

from argus.core.config import LLMSettings, Settings
from argus.core.errors import ArgusError, BudgetExceededError, ConfigurationError
from argus.core.models import ResearchRequest, Run, RunStatus
from argus.llm.factory import build_llm_client
from argus.llm.providers.anthropic import AnthropicProvider
from argus.llm.providers.openai import OpenAICompatibleProvider
from argus.queue import InMemoryTaskQueue
from argus.runtime import Engine
from argus.service import EventBus, RunService
from argus.storage import InMemoryRepository


def test_factory_builds_fallback_chain() -> None:
    client = build_llm_client(
        LLMSettings(
            provider="anthropic",
            model="claude-x",
            api_key="k",
            fallbacks=["openai:gpt-x", "mock:m"],
        )
    )
    kinds = [type(p) for p in client._providers]
    assert kinds[:2] == [AnthropicProvider, OpenAICompatibleProvider]
    assert client.primary.model == "claude-x"


@pytest.mark.parametrize(
    "settings",
    [
        LLMSettings(provider="anthropic", model="m"),
        LLMSettings(provider="mock", fallbacks=["openai"]),
    ],
)
def test_factory_rejects_bad_config(settings: LLMSettings) -> None:
    with pytest.raises(ConfigurationError):
        build_llm_client(settings)


async def test_event_bus_replays_history_then_streams() -> None:
    bus = EventBus()
    await bus.publish("r", {"type": "a"})

    async def consume() -> list[str]:
        return [e["type"] async for e in bus.subscribe("r")]

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    await bus.publish("r", {"type": "b"})
    await bus.close("r")
    assert await task == ["a", "b"]
    assert [e["type"] async for e in bus.subscribe("r")] == ["a", "b"]


class ExplodingEngine:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def research(self, *_: Any, **__: Any) -> Any:
        raise self.exc


@pytest.mark.parametrize(
    ("exc", "status", "message"),
    [
        (BudgetExceededError("tokens"), RunStatus.FAILED, "budget exceeded"),
        (ArgusError("bad plan"), RunStatus.FAILED, "bad plan"),
        (RuntimeError("kaboom"), RunStatus.FAILED, "internal error: RuntimeError"),
    ],
)
async def test_run_service_records_failures(
    exc: Exception, status: RunStatus, message: str
) -> None:
    repo = InMemoryRepository()
    service = RunService(ExplodingEngine(exc), repo, InMemoryTaskQueue({}), EventBus())  # type: ignore[arg-type]
    run = Run(request=ResearchRequest(topic="anything"))
    await repo.save_run(run)
    finished = await service.execute(run.id)
    assert finished.status is status
    assert message in (finished.error or "")


async def test_execute_is_idempotent_and_cancel_wins(settings: Settings) -> None:
    repo = InMemoryRepository()
    queue = InMemoryTaskQueue({"research.run": lambda job: asyncio.sleep(0)})
    engine = Engine.from_settings(settings, configure=False)
    service = RunService(engine, repo, queue, EventBus())
    run = await service.submit(ResearchRequest(topic="agent planning"))
    cancelled = await service.cancel(run.id)
    assert cancelled.status is RunStatus.CANCELLED
    again = await service.execute(run.id)
    assert again.status is RunStatus.CANCELLED
    assert again.brief_id is None
