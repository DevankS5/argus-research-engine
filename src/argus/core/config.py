"""Configuration.

Precedence (highest first): environment variables (``ARGUS__SECTION__KEY``),
a YAML file named by ``ARGUS_CONFIG``, then the defaults below. Everything a
deployment might tune lives here; modules receive their own section rather
than reaching into the global object, which keeps them independently testable.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from argus.core.errors import ConfigurationError


class LLMSettings(BaseModel):
    provider: Literal["mock", "openai", "anthropic"] = "mock"
    model: str = "mock-1"
    api_key: SecretStr | None = None
    base_url: str | None = None
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1500, gt=0)
    timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    fallbacks: list[str] = Field(
        default_factory=list,
        description="Ordered provider:model pairs tried when the primary fails.",
    )
    # USD per 1M tokens; used for cost accounting and budget enforcement.
    input_cost_per_mtok: float = 0.0
    output_cost_per_mtok: float = 0.0


class EmbeddingSettings(BaseModel):
    provider: Literal["hashing", "openai"] = "hashing"
    model: str = "hashing-384"
    dimensions: int = Field(default=384, gt=0)


class RetrievalSettings(BaseModel):
    chunk_tokens: int = Field(default=160, gt=16)
    chunk_overlap: int = Field(default=32, ge=0)
    top_k: int = Field(default=8, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    vector_weight: float = Field(default=1.0, ge=0)
    lexical_weight: float = Field(default=1.0, ge=0)

    @model_validator(mode="after")
    def _overlap_lt_chunk(self) -> RetrievalSettings:
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("chunk_overlap must be smaller than chunk_tokens")
        return self


class AgentSettings(BaseModel):
    max_revisions: int = Field(default=2, ge=0, le=5)
    min_groundedness: float = Field(default=0.9, ge=0, le=1)
    max_claims: int = Field(default=8, gt=0)
    max_parallel_steps: int = Field(default=4, gt=0)
    triage_top_n: int = Field(default=10, gt=0)
    triage_min_relevance: float = Field(default=0.3, ge=0, le=1)
    injection_threshold: float = Field(default=0.5, ge=0, le=1)


class BudgetSettings(BaseModel):
    max_tokens: int = Field(default=200_000, gt=0)
    max_cost_usd: float = Field(default=2.0, gt=0)
    max_seconds: float = Field(default=300.0, gt=0)


class SourceSettings(BaseModel):
    offline: bool = Field(
        default=True, description="Serve bundled fixtures instead of the network."
    )
    arxiv_base_url: str = "https://export.arxiv.org/api/query"
    github_base_url: str = "https://api.github.com"
    github_token: SecretStr | None = None
    requests_per_second: float = Field(default=2.0, gt=0)
    http_timeout_s: float = Field(default=20.0, gt=0)


class QueueSettings(BaseModel):
    backend: Literal["memory"] = "memory"
    workers: int = Field(default=2, gt=0)
    max_attempts: int = Field(default=3, gt=0)
    backoff_base_s: float = Field(default=0.5, gt=0)


class StorageSettings(BaseModel):
    sqlite_path: Path = Path("var/argus.sqlite3")


class ObservabilitySettings(BaseModel):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True
    trace_exporter: Literal["none", "memory", "jsonl"] = "memory"
    trace_dir: Path = Path("var/traces")


class APISettings(BaseModel):
    host: str = "0.0.0.0"  # container default; override per deployment
    port: int = 8080
    api_keys: list[SecretStr] = Field(default_factory=list)
    cors_origins: list[str] = Field(default_factory=list)


class _YamlSource(PydanticBaseSettingsSource):
    """Loads the YAML file pointed to by ``ARGUS_CONFIG``, if any."""

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False  # pragma: no cover - unused, __call__ does the work

    def __call__(self) -> dict[str, Any]:
        path = os.environ.get("ARGUS_CONFIG")
        if not path:
            return {}
        file = Path(path)
        if not file.is_file():
            raise ConfigurationError(f"ARGUS_CONFIG points to a missing file: {file}")
        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ConfigurationError("Top level of the config file must be a mapping")
        return data


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ARGUS__",
        env_nested_delimiter="__",
        extra="ignore",
    )

    environment: Literal["dev", "test", "prod"] = "dev"
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    agents: AgentSettings = Field(default_factory=AgentSettings)
    budget: BudgetSettings = Field(default_factory=BudgetSettings)
    sources: SourceSettings = Field(default_factory=SourceSettings)
    queue: QueueSettings = Field(default_factory=QueueSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    api: APISettings = Field(default_factory=APISettings)

    @model_validator(mode="after")
    def _prod_guards(self) -> Settings:
        if self.environment == "prod":
            if self.llm.provider == "mock":
                raise ValueError("The mock LLM provider is not allowed in prod")
            if not self.api.api_keys:
                raise ValueError("prod requires at least one API key")
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, _YamlSource(settings_cls), file_secret_settings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
