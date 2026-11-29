"""Shared HTTP error mapping for adapters that call REST APIs directly (Gemini, Ollama)."""

from __future__ import annotations

import json

import httpx

from src.providers.base import (
    AuthenticationError,
    BadRequestError,
    ContextLengthError,
    InvalidModelError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
)

_CONTEXT_MARKERS = ("context length", "context window", "too long", "token count", "exceeds the maximum")
_AUTH_MARKERS = ("api key not valid", "api_key_invalid", "invalid api key", "unauthenticated")


def error_message(response: httpx.Response) -> str:
    """Pull a readable message out of an error response body."""
    try:
        body = response.json()
    except (json.JSONDecodeError, ValueError):
        return response.text[:500] or response.reason_phrase
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
        if err:
            return str(err)
    return json.dumps(body)[:500]


def error_for_status(status: int, message: str, model_id: str, retry_after: str | None = None) -> ProviderError:
    lowered = message.lower()
    if status in (401, 403) or any(m in lowered for m in _AUTH_MARKERS):
        return AuthenticationError(message, model_id=model_id)
    if status == 429:
        try:
            delay = float(retry_after) if retry_after else None
        except ValueError:
            delay = None
        return RateLimitError(message, model_id=model_id, retry_after=delay)
    if status == 404:
        return InvalidModelError(message, model_id=model_id)
    if status in (400, 413, 422):
        if any(m in lowered for m in _CONTEXT_MARKERS):
            return ContextLengthError(message, model_id=model_id)
        return BadRequestError(message, model_id=model_id)
    if status == 408 or status == 504:
        return ProviderTimeoutError(message, model_id=model_id)
    if status >= 500:
        return ProviderUnavailableError(message, model_id=model_id)
    return ProviderError(f"HTTP {status}: {message}", model_id=model_id)


def error_for_response(response: httpx.Response, model_id: str) -> ProviderError:
    return error_for_status(
        response.status_code, error_message(response), model_id, response.headers.get("retry-after")
    )


def error_for_transport(exc: httpx.TransportError, model_id: str) -> ProviderError:
    if isinstance(exc, httpx.TimeoutException):
        return ProviderTimeoutError(str(exc) or "request timed out", model_id=model_id)
    return ProviderUnavailableError(str(exc) or type(exc).__name__, model_id=model_id)
