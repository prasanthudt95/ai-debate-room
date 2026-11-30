"""Adapter for Google Gemini via the Generative Language REST API.

Differences from OpenAI that this adapter handles:
- System instructions go in ``systemInstruction``, not in the message list.
- Roles are ``user`` and ``model``, and consecutive turns with the same role are merged.
- Token limits and temperature live in ``generationConfig``; JSON mode is ``responseMimeType``.
- Thinking models report reasoning tokens separately (``thoughtsTokenCount``); they are
  billed as output, so they are added to output tokens.
- A blocked reply (finishReason SAFETY etc.) comes back as HTTP 200 with no text.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from src.models.configuration import Capability, ModelConfig, ProviderConfig
from src.models.schemas import LLMRequest, LLMResponse, Role, StreamChunk, TokenUsage
from src.providers.base import (
    BadRequestError,
    BaseProvider,
    EmptyResponseError,
    ProviderError,
)
from src.providers.http_errors import error_for_response, error_for_transport

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_BLOCKED_REASONS = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}
_FINISH_MAP = {"STOP": "stop", "MAX_TOKENS": "length"}


class GeminiProvider(BaseProvider):
    def __init__(
        self,
        model: ModelConfig,
        provider_config: ProviderConfig,
        *,
        api_key: str | None,
        http_client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ):
        super().__init__(model, provider_config, **kwargs)
        self._base_url = (provider_config.base_url or DEFAULT_BASE_URL).rstrip("/")
        self._headers = {"x-goog-api-key": api_key or "", "content-type": "application/json"}
        self._client = http_client or httpx.AsyncClient(timeout=self.timeout_seconds)

    async def aclose(self) -> None:
        await self._client.aclose()

    # ---- request building -----------------------------------------------
    def _build_body(self, request: LLMRequest) -> dict[str, Any]:
        system_parts = [m.content for m in request.messages if m.role is Role.SYSTEM]
        contents: list[dict[str, Any]] = []
        for message in request.messages:
            if message.role is Role.SYSTEM:
                continue
            role = "model" if message.role is Role.ASSISTANT else "user"
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].append({"text": message.content})
            else:
                contents.append({"role": role, "parts": [{"text": message.content}]})

        if system_parts and not self.supports(Capability.SYSTEM_PROMPT):
            preamble = {"text": "\n\n".join(system_parts)}
            if contents and contents[0]["role"] == "user":
                contents[0]["parts"].insert(0, preamble)
            else:
                contents.insert(0, {"role": "user", "parts": [preamble]})
            system_parts = []
        if not contents:
            raise BadRequestError("Gemini needs at least one user or assistant message", model_id=self.model_id)

        generation: dict[str, Any] = {"maxOutputTokens": request.max_output_tokens}
        if request.temperature is not None and self.supports(Capability.TEMPERATURE):
            generation["temperature"] = request.temperature
        if request.json_mode and self.supports(Capability.JSON_MODE):
            generation["responseMimeType"] = "application/json"

        body: dict[str, Any] = {"contents": contents, "generationConfig": generation}
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return body

    def _url(self, stream: bool) -> str:
        method = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return f"{self._base_url}/models/{self.model.provider_model_id}:{method}"

    # ---- parsing ----------------------------------------------------------
    @staticmethod
    def _candidate_text(payload: dict[str, Any]) -> tuple[str, str | None]:
        candidates = payload.get("candidates") or []
        if not candidates:
            return "", None
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        # Skip "thought" parts that some thinking models return.
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return text, candidate.get("finishReason")

    def _usage(self, payload: dict[str, Any] | None, request: LLMRequest, text: str) -> TokenUsage:
        meta = (payload or {}).get("usageMetadata") or {}
        if "promptTokenCount" in meta:
            output = meta.get("candidatesTokenCount", 0) + meta.get("thoughtsTokenCount", 0)
            return TokenUsage(
                input_tokens=meta["promptTokenCount"],
                output_tokens=output,
                total_tokens=meta.get("totalTokenCount", meta["promptTokenCount"] + output),
                estimated=False,
            )
        return TokenUsage.estimate(request, text)

    def _check_text(self, text: str, finish: str | None, payload: dict[str, Any] | None) -> None:
        if text.strip():
            return
        block = ((payload or {}).get("promptFeedback") or {}).get("blockReason")
        if block or finish in _BLOCKED_REASONS:
            raise ProviderError(
                f"Gemini blocked the reply (reason: {block or finish})", model_id=self.model_id
            )
        raise EmptyResponseError(f"empty reply (finishReason={finish})", model_id=self.model_id)

    # ---- calls -------------------------------------------------------------
    async def _generate(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        try:
            response = await self._client.post(self._url(False), headers=self._headers, json=self._build_body(request))
        except httpx.TransportError as exc:
            raise error_for_transport(exc, self.model_id) from exc
        if response.status_code >= 400:
            raise error_for_response(response, self.model_id)
        payload = response.json()
        text, finish = self._candidate_text(payload)
        self._check_text(text, finish, payload)
        return LLMResponse(
            text=text,
            model_id=self.model_id,
            provider_model_id=self.model.provider_model_id,
            usage=self._usage(payload, request, text),
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason=_FINISH_MAP.get(finish or "", (finish or "").lower() or None),
        )

    async def _stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        started = time.perf_counter()
        parts: list[str] = []
        finish: str | None = None
        last: dict[str, Any] | None = None
        try:
            async with self._client.stream(
                "POST", self._url(True), headers=self._headers, json=self._build_body(request)
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise error_for_response(response, self.model_id)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data:
                        continue
                    payload = json.loads(data)
                    last = payload if payload.get("usageMetadata") else last or payload
                    delta, reason = self._candidate_text(payload)
                    finish = reason or finish
                    if delta:
                        parts.append(delta)
                        yield StreamChunk(delta=delta)
        except httpx.TransportError as exc:
            raise error_for_transport(exc, self.model_id) from exc

        text = "".join(parts)
        self._check_text(text, finish, last)
        yield StreamChunk(
            done=True,
            response=LLMResponse(
                text=text,
                model_id=self.model_id,
                provider_model_id=self.model.provider_model_id,
                usage=self._usage(last, request, text),
                latency_ms=(time.perf_counter() - started) * 1000,
                finish_reason=_FINISH_MAP.get(finish or "", (finish or "").lower() or None),
            ),
        )
