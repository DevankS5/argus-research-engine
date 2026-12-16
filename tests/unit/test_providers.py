import json

import httpx
import pytest
import respx

from argus.core.errors import ProviderError, TransientProviderError
from argus.llm import CompletionRequest
from argus.llm.providers.anthropic import AnthropicProvider
from argus.llm.providers.openai import OpenAICompatibleProvider


@respx.mock
async def test_anthropic_maps_request_and_response() -> None:
    route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "claude-test",
                "content": [{"type": "text", "text": "hello"}],
                "usage": {"input_tokens": 12, "output_tokens": 3},
                "stop_reason": "end_turn",
            },
        )
    )
    provider = AnthropicProvider(model="claude-test", api_key="k")
    result = await provider.complete(
        CompletionRequest.single("hi", system="be brief", json_mode=True)
    )
    sent = route.calls.last.request
    body = json.loads(sent.read())
    assert sent.headers["x-api-key"] == "k"
    assert sent.headers["anthropic-version"] == "2023-06-01"
    assert "single JSON object" in body["system"]
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert result.text == "hello"
    assert result.usage.input_tokens == 12
    assert result.finish_reason == "end_turn"
    await provider.aclose()


@respx.mock
async def test_openai_compatible_uses_json_mode_and_custom_base_url() -> None:
    route = respx.post("http://localhost:8000/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "llama",
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
        )
    )
    provider = OpenAICompatibleProvider(
        model="llama", api_key=None, base_url="http://localhost:8000/v1"
    )
    result = await provider.complete(CompletionRequest.single("hi", json_mode=True))
    body = json.loads(route.calls.last.request.read())
    assert body["response_format"] == {"type": "json_object"}
    assert body["model"] == "llama"
    assert "authorization" not in route.calls.last.request.headers
    assert result.usage.output_tokens == 1
    await provider.aclose()


@pytest.mark.parametrize(
    ("status", "error"),
    [(429, TransientProviderError), (503, TransientProviderError), (401, ProviderError)],
)
@respx.mock
async def test_http_status_classification(status: int, error: type[Exception]) -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(status, text="nope")
    )
    provider = OpenAICompatibleProvider(model="m", api_key="k")
    with pytest.raises(error) as info:
        await provider.complete(CompletionRequest.single("hi"))
    assert info.type is error
    await provider.aclose()


@respx.mock
async def test_transport_errors_are_transient() -> None:
    respx.post("https://api.anthropic.com/v1/messages").mock(side_effect=httpx.ConnectTimeout("t"))
    provider = AnthropicProvider(model="m", api_key="k")
    with pytest.raises(TransientProviderError):
        await provider.complete(CompletionRequest.single("hi"))
    await provider.aclose()
