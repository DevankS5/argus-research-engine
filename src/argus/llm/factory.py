"""Build an ``LLMClient`` (primary + fallbacks) from settings."""

from __future__ import annotations

from argus.core.config import LLMSettings
from argus.core.errors import ConfigurationError
from argus.llm.base import LLMProvider
from argus.llm.client import LLMClient, Pricing, RetryPolicy
from argus.llm.providers.anthropic import AnthropicProvider
from argus.llm.providers.mock import MockProvider
from argus.llm.providers.openai import OpenAICompatibleProvider


def build_provider(provider: str, model: str, settings: LLMSettings) -> LLMProvider:
    key = settings.api_key.get_secret_value() if settings.api_key else None
    if provider == "mock":
        return MockProvider(model=model)
    if provider == "anthropic":
        if not key:
            raise ConfigurationError("anthropic provider requires ARGUS__LLM__API_KEY")
        return AnthropicProvider(
            model=model,
            api_key=key,
            base_url=settings.base_url,
            timeout_s=settings.timeout_s,
            default_max_tokens=settings.max_output_tokens,
            default_temperature=settings.temperature,
        )
    if provider == "openai":
        return OpenAICompatibleProvider(
            model=model,
            api_key=key,
            base_url=settings.base_url,
            timeout_s=settings.timeout_s,
            default_max_tokens=settings.max_output_tokens,
            default_temperature=settings.temperature,
        )
    raise ConfigurationError(f"unknown LLM provider {provider!r}")


def build_llm_client(settings: LLMSettings) -> LLMClient:
    providers = [build_provider(settings.provider, settings.model, settings)]
    for spec in settings.fallbacks:
        name, _, model = spec.partition(":")
        if not model:
            raise ConfigurationError(f"fallback {spec!r} must look like provider:model")
        providers.append(build_provider(name, model, settings))
    pricing: dict[str, Pricing] = {
        settings.provider: Pricing(settings.input_cost_per_mtok, settings.output_cost_per_mtok)
    }
    return LLMClient(
        providers, retry=RetryPolicy(max_retries=settings.max_retries), pricing=pricing
    )
