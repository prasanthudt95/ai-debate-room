"""Adapter for a local Ollama server (``/api/chat``).

Differences handled here:
- Options go in ``options``: ``num_predict`` is the output limit, ``num_ctx`` the context size.
- Streaming is newline-delimited JSON, not server-sent events.
- Token counts come as ``prompt_eval_count`` / ``eval_count`` on the final message.
- No API key; a refused connection usually means Ollama is not running.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from src.models.configuration import Capability, ModelConfig, ProviderConfig
from src.models.schemas import LLMRequest, LLMResponse, Role, StreamChunk, TokenUsage
from src.providers.base import (
    BaseProvider,
    EmptyResponseError,
    ProviderError,
    ProviderUnavailableError,
)
from src.providers.http_errors import (
    error_for_response,
    error_for_status,
    error_for_transport,
)


class OllamaProvider(BaseProvider):
    def __init__(
        self,
        model: ModelConfig,
        provider_config: ProviderConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ):
        super().__init__(model, provider_config, **kwargs)
        self._url = f"{(provider_config.base_url or 'http://localhost:11434').rstrip('/')}/api/chat"
        self._client = http_client or httpx.AsyncClient(timeout=self.timeout_seconds)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _build_body(self, request: LLMRequest, stream: bool) -> dict[str, Any]:
        messages = [{"role": m.role.value, "content": m.content} for m in request.messages]
        if not self.supports(Capability.SYSTEM_PROMPT):
            system = "\n\n".join(m.content for m in request.messages if m.role is Role.SYSTEM)
            messages = [m for m in messages if m["role"] != "system"]
            if system and messages:
                messages[0]["content"] = f"{system}\n\n{messages[0]['content']}"
        options: dict[str, Any] = {
            "num_predict": request.max_output_tokens,
            "num_ctx": self.model.limits.context_window,
        }
        if request.temperature is not None and self.supports(Capability.TEMPERATURE):
            options["temperature"] = request.temperature
        body: dict[str, Any] = {
            "model": self.model.provider_model_id,
            "messages": messages,
            "stream": stream,
            "options": options,
        }
        if request.json_mode and self.supports(Capability.JSON_MODE):
            body["format"] = "json"
        return body

    def _response(self, request: LLMRequest, text: str, final: dict[str, Any], started: float) -> LLMResponse:
        if not text.strip():
            raise EmptyResponseError(f"empty reply (done_reason={final.get('done_reason')})", model_id=self.model_id)
        if "prompt_eval_count" in final or "eval_count" in final:
            usage = TokenUsage(
                input_tokens=final.get("prompt_eval_count", 0),
                output_tokens=final.get("eval_count", 0),
                estimated=False,
            )
        else:
            usage = TokenUsage.estimate(request, text)
        return LLMResponse(
            text=text,
            model_id=self.model_id,
            provider_model_id=self.model.provider_model_id,
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason=final.get("done_reason"),
        )

    def _transport_error(self, exc: httpx.TransportError) -> ProviderError:
        if isinstance(exc, httpx.ConnectError):
            return ProviderUnavailableError(
                f"cannot reach Ollama at {self._url}; is `ollama serve` running? ({exc})", model_id=self.model_id
            )
        return error_for_transport(exc, self.model_id)

    async def _generate(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        try:
            response = await self._client.post(self._url, json=self._build_body(request, stream=False))
        except httpx.TransportError as exc:
            raise self._transport_error(exc) from exc
        if response.status_code >= 400:
            raise error_for_response(response, self.model_id)
        payload = response.json()
        text = (payload.get("message") or {}).get("content", "")
        return self._response(request, text, payload, started)

    async def _stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        started = time.perf_counter()
        parts: list[str] = []
        final: dict[str, Any] = {}
        try:
            async with self._client.stream("POST", self._url, json=self._build_body(request, stream=True)) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise error_for_response(response, self.model_id)
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    payload = json.loads(line)
                    if payload.get("error"):
                        raise error_for_status(500, str(payload["error"]), self.model_id)
                    delta = (payload.get("message") or {}).get("content", "")
                    if delta:
                        parts.append(delta)
                        yield StreamChunk(delta=delta)
                    if payload.get("done"):
                        final = payload
        except httpx.TransportError as exc:
            raise self._transport_error(exc) from exc
        yield StreamChunk(done=True, response=self._response(request, "".join(parts), final, started))
