"""A scripted provider for tests and offline demos. Makes no network calls."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, Union

from src.models.configuration import ModelConfig, ProviderConfig
from src.models.schemas import LLMRequest, LLMResponse, StreamChunk, TokenUsage
from src.providers.base import BaseProvider, EmptyResponseError

# A script step is a reply string, an exception to raise, or a function of the request.
ScriptStep = Union[str, BaseException, Callable[[LLMRequest], str]]


class MockProvider(BaseProvider):
    """Returns scripted replies in order; repeats ``default_reply`` once the script is used up.

    Every request is recorded in ``self.requests`` so tests can check what a model was sent.
    """

    def __init__(
        self,
        model: ModelConfig,
        provider_config: ProviderConfig,
        *,
        script: list[ScriptStep] | None = None,
        default_reply: str | None = None,
        chunk_size: int = 8,
        chunk_delay: float = 0.0,
        first_token_delay: float = 0.0,
        **kwargs: Any,
    ):
        kwargs.setdefault("retry_backoff_seconds", 0.0)
        super().__init__(model, provider_config, **kwargs)
        self.script: list[ScriptStep] = list(script or [])
        self.default_reply = default_reply if default_reply is not None else f"[{model.display_name}] mock reply"
        self.chunk_size = chunk_size
        self.chunk_delay = chunk_delay  # seconds between streamed chunks (demo realism)
        self.first_token_delay = first_token_delay  # seconds of "thinking" before replying
        self.requests: list[LLMRequest] = []

    def _next_text(self, request: LLMRequest) -> str:
        self.requests.append(request)
        step: ScriptStep = self.script.pop(0) if self.script else self.default_reply
        if isinstance(step, BaseException):
            raise step
        text = step(request) if callable(step) else step
        if not text.strip():
            raise EmptyResponseError("mock returned empty text", model_id=self.model_id)
        # Like a real model, stop at the output limit (about 4 characters per token).
        limit = request.max_output_tokens * 4 if request.max_output_tokens else None
        return text[:limit] if limit and len(text) > limit else text

    def _response(self, request: LLMRequest, text: str, started: float) -> LLMResponse:
        limit = request.max_output_tokens * 4 if request.max_output_tokens else None
        return LLMResponse(
            text=text,
            model_id=self.model_id,
            provider_model_id=self.model.provider_model_id,
            usage=TokenUsage.estimate(request, text),
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason="length" if limit and len(text) >= limit else "stop",
        )

    async def _generate(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        text = self._next_text(request)
        if self.first_token_delay:
            await asyncio.sleep(self.first_token_delay)
        return self._response(request, text, started)

    async def _stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        started = time.perf_counter()
        text = self._next_text(request)
        if self.first_token_delay:
            await asyncio.sleep(self.first_token_delay)
        for i in range(0, len(text), self.chunk_size):
            if self.chunk_delay and i:
                await asyncio.sleep(self.chunk_delay)
            yield StreamChunk(delta=text[i : i + self.chunk_size])
        yield StreamChunk(done=True, response=self._response(request, text, started))
