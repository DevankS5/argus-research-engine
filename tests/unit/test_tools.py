import asyncio
import time
from typing import Any

import pytest
from pydantic import BaseModel

from argus.core.budget import Budget, bind_budget, reset_budget
from argus.core.errors import ToolError, ToolNotFoundError
from argus.tools import Tool, ToolRegistry
from argus.tools.rate_limit import TokenBucket


class EchoArgs(BaseModel):
    text: str


class Echo(Tool[EchoArgs]):
    name = "echo"
    description = "Echo text back"
    args_model = EchoArgs

    async def run(self, args: EchoArgs) -> Any:
        if args.text == "fail":
            raise ToolError("asked to fail")
        if args.text == "slow":
            await asyncio.sleep(1)
        return args.text.upper()


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    tool = Echo()
    tool.timeout_s = 0.05
    reg.register(tool)
    return reg


async def test_successful_invocation(registry: ToolRegistry) -> None:
    result = await registry.invoke("echo", {"text": "hi"})
    assert result.ok and result.output == "HI"


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ({"nope": 1}, "invalid arguments"),
        ({"text": "fail"}, "asked to fail"),
        ({"text": "slow"}, "timed out"),
    ],
)
async def test_failures_are_returned_as_data(
    registry: ToolRegistry, args: dict[str, Any], error: str
) -> None:
    result = await registry.invoke("echo", args)
    assert not result.ok
    assert error in (result.error or "")


async def test_unknown_tool_and_duplicate_registration(registry: ToolRegistry) -> None:
    with pytest.raises(ToolNotFoundError):
        await registry.invoke("missing", {})
    with pytest.raises(ValueError, match="already registered"):
        registry.register(Echo())
    assert registry.specs()[0]["parameters"]["properties"]["text"]["type"] == "string"


async def test_tool_calls_are_counted_against_budget(registry: ToolRegistry) -> None:
    budget = Budget(max_tokens=1, max_cost_usd=1, max_seconds=10)
    token = bind_budget(budget)
    try:
        await registry.invoke("echo", {"text": "a"})
        await registry.invoke("echo", {"text": "b"})
    finally:
        reset_budget(token)
    assert budget.usage.tool_calls == 2


async def test_token_bucket_enforces_rate() -> None:
    bucket = TokenBucket(rate_per_s=50, burst=1)
    started = time.monotonic()
    for _ in range(4):
        await bucket.acquire()
    assert time.monotonic() - started >= 3 / 50 * 0.9
    with pytest.raises(ValueError):
        TokenBucket(0)
