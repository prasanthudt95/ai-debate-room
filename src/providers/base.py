"""Provider abstraction: one interface for every LLM backend.

Adapters implement :meth:`BaseProvider._generate` (and optionally
:meth:`BaseProvider._stream`). The base class adds the behaviour every provider
needs: request timeouts, retries with exponential backoff on retryable errors,
latency measurement and logging.
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable

from src.models.configuration import Capability, ModelConfig, ProviderConfig
from src.models.schemas import LLMRequest, LLMResponse, StreamChunk

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ProviderError(Exception):
    """Base class for provider failures. ``retryable`` says whether retrying may help."""

    retryable: bool = False
    user_message: str = "The model request failed."
    attempts: int = 1  # requests sent before giving up (set by the retry loop)

    def __init__(self, message: str, *, model_id: str | None = None):
        super().__init__(message)
        self.model_id = model_id


class AuthenticationError(ProviderError):
    user_message = "The API key was rejected. Check the key for this provider."


class RateLimitError(ProviderError):
    retryable = True
    user_message = "The provider is rate limiting requests. Try again shortly."

    def __init__(self, message: str, *, model_id: str | None = None, retry_after: float | None = None):
        super().__init__(message, model_id=model_id)
        self.retry_after = retry_after


class ProviderTimeoutError(ProviderError):
    retryable = True
    user_message = "The model took too long to respond."


class ProviderUnavailableError(ProviderError):
    retryable = True
    user_message = "The provider could not be reached or is having an outage."


class InvalidModelError(ProviderError):
    user_message = "The provider does not recognise this model name."


class ContextLengthError(ProviderError):
    user_message = "The conversation is too long for this model's context window."


class BadRequestError(ProviderError):
    user_message = "The provider rejected the request."


class EmptyResponseError(ProviderError):
    retryable = True
    user_message = "The model returned an empty response."


class ProviderNotImplementedError(ProviderError):
    user_message = "This provider type is not available yet."


# --------------------------------------------------------------------------- #
# Base provider
# --------------------------------------------------------------------------- #

SleepFn = Callable[[float], Awaitable[None]]


class BaseProvider(ABC):
    def __init__(
        self,
        model: ModelConfig,
        provider_config: ProviderConfig,
        *,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        retry_backoff_seconds: float = 2.0,
        sleep: SleepFn = asyncio.sleep,
    ):
        self.model = model
        self.provider_config = provider_config
        self.timeout_seconds = next(v for v in (timeout_seconds, provider_config.timeout_seconds, 60.0) if v is not None)
        self.max_retries = next(v for v in (max_retries, provider_config.max_retries, 2) if v is not None)
        self.retry_backoff_seconds = retry_backoff_seconds
        self._sleep = sleep

    # ---- adapter hooks ---------------------------------------------------
    @abstractmethod
    async def _generate(self, request: LLMRequest) -> LLMResponse:
        """Make one request (no retries). Must raise ProviderError subclasses on failure."""

    async def _stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        """Stream one request (no retries). Default: fall back to a single non-streamed chunk."""
        response = await self._generate(request)
        yield StreamChunk(delta=response.text)
        yield StreamChunk(done=True, response=response)

    async def aclose(self) -> None:
        """Release network resources. Override if the adapter holds a client."""

    # ---- public API ------------------------------------------------------
    @property
    def model_id(self) -> str:
        return self.model.id

    def supports(self, capability: Capability) -> bool:
        return self.model.supports(capability)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a full reply with timeout and retries."""
        attempt = 0
        while True:
            attempt += 1
            started = time.perf_counter()
            try:
                response = await asyncio.wait_for(self._generate(request), timeout=self.timeout_seconds)
            except asyncio.TimeoutError as exc:
                error: ProviderError = ProviderTimeoutError(
                    f"no response within {self.timeout_seconds}s", model_id=self.model_id
                )
                error.__cause__ = exc
            except ProviderError as exc:
                error = exc
            else:
                logger.info(
                    "model=%s attempt=%d latency_ms=%.0f tokens_in=%d tokens_out=%d estimated=%s",
                    self.model_id,
                    attempt,
                    (time.perf_counter() - started) * 1000,
                    response.usage.input_tokens,
                    response.usage.output_tokens,
                    response.usage.estimated,
                )
                return response.model_copy(update={"attempts": attempt})

            await self._handle_failure(error, attempt)

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        """Stream a reply. Retries only if the failure happens before any text was sent.

        ``timeout_seconds`` applies to the wait for each chunk, so long replies that
        keep producing text are not cut off.
        """
        if not self.supports(Capability.STREAMING):
            response = await self.generate(request)
            yield StreamChunk(delta=response.text)
            yield StreamChunk(done=True, response=response)
            return

        attempt = 0
        while True:
            attempt += 1
            emitted = False
            iterator = self._stream(request).__aiter__()
            try:
                while True:
                    try:
                        chunk = await asyncio.wait_for(iterator.__anext__(), timeout=self.timeout_seconds)
                    except StopAsyncIteration:
                        return
                    except asyncio.TimeoutError as exc:
                        raise ProviderTimeoutError(
                            f"no streamed data within {self.timeout_seconds}s", model_id=self.model_id
                        ) from exc
                    if chunk.done and chunk.response is not None:
                        chunk = chunk.model_copy(
                            update={"response": chunk.response.model_copy(update={"attempts": attempt})}
                        )
                    emitted = emitted or bool(chunk.delta)
                    yield chunk
            except ProviderError as error:
                if emitted:
                    logger.warning("model=%s stream failed after partial output: %s", self.model_id, error)
                    raise
                await self._handle_failure(error, attempt)
            finally:
                aclose = getattr(iterator, "aclose", None)
                if aclose is not None:
                    await aclose()

    # ---- helpers ---------------------------------------------------------
    async def _handle_failure(self, error: ProviderError, attempt: int) -> None:
        """Re-raise the error, or sleep before the next retry."""
        if error.model_id is None:
            error.model_id = self.model_id
        error.attempts = attempt
        if not error.retryable or attempt > self.max_retries:
            logger.error(
                "model=%s attempt=%d failed: %s: %s", self.model_id, attempt, type(error).__name__, error
            )
            raise error
        delay = self.retry_backoff_seconds * (2 ** (attempt - 1))
        if isinstance(error, RateLimitError) and error.retry_after:
            delay = max(delay, error.retry_after)
        logger.warning(
            "model=%s attempt=%d %s: %s; retrying in %.1fs",
            self.model_id,
            attempt,
            type(error).__name__,
            error,
            delay,
        )
        await self._sleep(delay)
