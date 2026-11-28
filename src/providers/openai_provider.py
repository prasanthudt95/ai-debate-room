"""Adapter for OpenAI and any OpenAI-compatible Chat Completions API.

Works with OpenAI itself and with compatible services such as OpenRouter, Groq,
Together, vLLM or LM Studio by changing ``base_url`` in models.json.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import openai
from openai import AsyncOpenAI

from src.models.configuration import Capability, ModelConfig, ProviderConfig
from src.models.schemas import LLMRequest, LLMResponse, Role, StreamChunk, TokenUsage
from src.providers.base import (
    AuthenticationError,
    BadRequestError,
    BaseProvider,
    ContextLengthError,
    EmptyResponseError,
    InvalidModelError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
)

logger = logging.getLogger(__name__)

_CONTEXT_LENGTH_MARKERS = ("context_length", "context length", "maximum context", "too many tokens", "reduce the length")


class OpenAICompatibleProvider(BaseProvider):
    def __init__(
        self,
        model: ModelConfig,
        provider_config: ProviderConfig,
        *,
        api_key: str | None,
        http_client: Any | None = None,
        **kwargs: Any,
    ):
        super().__init__(model, provider_config, **kwargs)
        # Retries are handled by BaseProvider so behaviour is the same for every provider.
        self._client = AsyncOpenAI(
            api_key=api_key or "not-needed",
            base_url=provider_config.base_url,
            timeout=self.timeout_seconds,
            max_retries=0,
            http_client=http_client,
        )

    async def aclose(self) -> None:
        await self._client.close()

    # ---- request building -----------------------------------------------
    def _build_params(self, request: LLMRequest) -> dict[str, Any]:
        messages = [m.to_openai() for m in request.messages]
        if not self.supports(Capability.SYSTEM_PROMPT):
            # Some models reject the system role; fold it into the first user message instead.
            system = "\n\n".join(m.content for m in request.messages if m.role is Role.SYSTEM)
            messages = [m for m in messages if m["role"] != Role.SYSTEM.value]
            if system and messages:
                messages[0] = {**messages[0], "content": f"{system}\n\n{messages[0]['content']}"}

        params: dict[str, Any] = {
            "model": self.model.provider_model_id,
            "messages": messages,
            self.model.output_token_param: request.max_output_tokens,
        }
        if request.temperature is not None and self.supports(Capability.TEMPERATURE):
            params["temperature"] = request.temperature
        if request.json_mode and self.supports(Capability.JSON_MODE):
            params["response_format"] = {"type": "json_object"}
        return params

    # ---- non-streaming ---------------------------------------------------
    async def _generate(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        try:
            completion = await self._client.chat.completions.create(**self._build_params(request))
        except openai.OpenAIError as exc:
            raise self._map_error(exc) from exc

        if not completion.choices:
            raise EmptyResponseError("response contained no choices", model_id=self.model_id)
        choice = completion.choices[0]
        text = choice.message.content or ""
        if not text.strip():
            raise EmptyResponseError(
                f"empty reply (finish_reason={choice.finish_reason})", model_id=self.model_id
            )
        return LLMResponse(
            text=text,
            model_id=self.model_id,
            provider_model_id=self.model.provider_model_id,
            usage=self._usage(completion.usage, request, text),
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason=choice.finish_reason,
        )

    # ---- streaming -------------------------------------------------------
    async def _stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        started = time.perf_counter()
        params = self._build_params(request)
        params["stream"] = True
        if self.supports(Capability.STREAM_USAGE):
            params["stream_options"] = {"include_usage": True}

        parts: list[str] = []
        finish_reason: str | None = None
        usage = None
        try:
            stream = await self._client.chat.completions.create(**params)
            async for event in stream:
                if getattr(event, "usage", None):
                    usage = event.usage
                if not event.choices:
                    continue
                choice = event.choices[0]
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = choice.delta.content if choice.delta else None
                if delta:
                    parts.append(delta)
                    yield StreamChunk(delta=delta)
        except openai.OpenAIError as exc:
            raise self._map_error(exc) from exc

        text = "".join(parts)
        if not text.strip():
            raise EmptyResponseError(f"empty streamed reply (finish_reason={finish_reason})", model_id=self.model_id)
        yield StreamChunk(
            done=True,
            response=LLMResponse(
                text=text,
                model_id=self.model_id,
                provider_model_id=self.model.provider_model_id,
                usage=self._usage(usage, request, text),
                latency_ms=(time.perf_counter() - started) * 1000,
                finish_reason=finish_reason,
            ),
        )

    # ---- helpers ---------------------------------------------------------
    @staticmethod
    def _usage(usage: Any, request: LLMRequest, text: str) -> TokenUsage:
        if usage is not None and getattr(usage, "prompt_tokens", None) is not None:
            return TokenUsage(
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens or 0,
                total_tokens=usage.total_tokens,
                estimated=False,
            )
        return TokenUsage.estimate(request, text)

    def _map_error(self, exc: openai.OpenAIError) -> ProviderError:
        """Translate SDK exceptions into the provider-neutral error types."""
        mid = self.model_id
        message = str(exc)
        # Order matters: APITimeoutError is a subclass of APIConnectionError.
        if isinstance(exc, openai.APITimeoutError):
            return ProviderTimeoutError(message, model_id=mid)
        if isinstance(exc, openai.APIConnectionError):
            return ProviderUnavailableError(message, model_id=mid)
        if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
            return AuthenticationError(message, model_id=mid)
        if isinstance(exc, openai.RateLimitError):
            return RateLimitError(message, model_id=mid, retry_after=_retry_after(exc))
        if isinstance(exc, openai.NotFoundError):
            return InvalidModelError(f"model '{self.model.provider_model_id}' not found: {message}", model_id=mid)
        if isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
            if any(marker in message.lower() for marker in _CONTEXT_LENGTH_MARKERS):
                return ContextLengthError(message, model_id=mid)
            return BadRequestError(message, model_id=mid)
        if isinstance(exc, openai.APIStatusError) and exc.status_code >= 500:
            return ProviderUnavailableError(message, model_id=mid)
        return ProviderError(message, model_id=mid)


def _retry_after(exc: openai.APIStatusError) -> float | None:
    try:
        value = exc.response.headers.get("retry-after")
        return float(value) if value else None
    except (AttributeError, ValueError):
        return None
