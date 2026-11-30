"""Build the right provider adapter for a model from configuration.

New provider types are added by registering a builder; no other code changes.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

from src.config.config_loader import AppConfig, require_api_keys
from src.models.configuration import ModelConfig, ProviderConfig, ProviderType
from src.providers.base import BaseProvider, ProviderNotImplementedError
from src.providers.gemini_provider import GeminiProvider
from src.providers.mock_provider import MockProvider
from src.providers.ollama_provider import OllamaProvider
from src.providers.openai_provider import OpenAICompatibleProvider

ProviderBuilder = Callable[[ModelConfig, ProviderConfig, str | None, dict[str, Any]], BaseProvider]

_REGISTRY: dict[ProviderType, ProviderBuilder] = {
    ProviderType.OPENAI_COMPATIBLE: lambda m, p, key, kw: OpenAICompatibleProvider(m, p, api_key=key, **kw),
    ProviderType.GEMINI: lambda m, p, key, kw: GeminiProvider(m, p, api_key=key, **kw),
    ProviderType.OLLAMA: lambda m, p, key, kw: OllamaProvider(m, p, **kw),
    ProviderType.MOCK: lambda m, p, key, kw: MockProvider(m, p, **kw),
}


def register_provider(provider_type: ProviderType, builder: ProviderBuilder) -> None:
    """Register (or replace) the builder for a provider type."""
    _REGISTRY[provider_type] = builder


def build_provider(
    config: AppConfig,
    model_id: str,
    *,
    env: Mapping[str, str] | None = None,
    **kwargs: Any,
) -> BaseProvider:
    """Create a provider for ``model_id``.

    Raises ``KeyError`` for an unknown or disabled model, ``ConfigError`` if its API
    key variable is not set, and ``ProviderNotImplementedError`` for provider types
    without an adapter yet. Extra keyword arguments go to the adapter (for example
    ``timeout_seconds``, ``max_retries`` or a test ``http_client``).
    """
    environment = os.environ if env is None else env
    model = config.get_model(model_id)
    provider_config = config.provider_for(model)

    builder = _REGISTRY.get(provider_config.type)
    if builder is None:
        raise ProviderNotImplementedError(
            f"provider type '{provider_config.type.value}' has no adapter yet (model '{model_id}')",
            model_id=model_id,
        )

    require_api_keys(config, [model_id], environment)
    api_key = environment.get(model.api_key_env) if model.api_key_env else None
    # A provider's own timeout and retry count (models.json) win over the app-wide defaults
    # in debate_settings.json -> reliability.
    reliability = config.debate_settings.reliability
    kwargs.setdefault(
        "timeout_seconds",
        provider_config.timeout_seconds if provider_config.timeout_seconds is not None
        else reliability.request_timeout_seconds,
    )
    kwargs.setdefault(
        "max_retries",
        provider_config.max_retries if provider_config.max_retries is not None else reliability.max_retries,
    )
    kwargs.setdefault("retry_backoff_seconds", reliability.retry_backoff_seconds)
    return builder(model, provider_config, api_key, kwargs)
