"""Tests for the Gemini and Ollama adapters, using a fake httpx transport (no network)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from src.models.schemas import ChatMessage, LLMRequest, Role
from src.providers.base import (
    AuthenticationError,
    ContextLengthError,
    EmptyResponseError,
    InvalidModelError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
)
from src.providers.gemini_provider import GeminiProvider
from src.providers.ollama_provider import OllamaProvider
from tests.conftest import no_sleep


def make_request(**kwargs: Any) -> LLMRequest:
    defaults: dict[str, Any] = {
        "messages": [
            ChatMessage(role=Role.SYSTEM, content="You are the Critical Challenger."),
            ChatMessage(role=Role.USER, content="Topic: hybrid monitoring?"),
            ChatMessage(role=Role.USER, content="Model Alpha said: AI is enough."),
            ChatMessage(role=Role.ASSISTANT, content="I disagree."),
            ChatMessage(role=Role.USER, content="Respond."),
        ],
        "max_output_tokens": 300,
        "temperature": 0.5,
    }
    defaults.update(kwargs)
    return LLMRequest(**defaults)


class FakeServer:
    def __init__(self, responses: list[Any]):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return item

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]


def _client(server: FakeServer) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(server))


# =========================================================================== #
# Gemini
# =========================================================================== #


def gemini_body(text: str = "A hybrid design is safer.", finish: str = "STOP", usage: bool = True) -> dict:
    body: dict[str, Any] = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": finish}]
    }
    if usage:
        body["usageMetadata"] = {
            "promptTokenCount": 120,
            "candidatesTokenCount": 15,
            "thoughtsTokenCount": 5,
            "totalTokenCount": 140,
        }
    return body


@pytest.fixture
async def gemini(app_config):
    made: list[GeminiProvider] = []

    def _make(responses: list[Any], model=None, **kwargs: Any):
        server = FakeServer(responses)
        model = model or app_config.get_model("gemini-2.5-flash")
        kwargs.setdefault("sleep", no_sleep)
        provider = GeminiProvider(
            model, app_config.provider_for(model), api_key="g-key", http_client=_client(server), **kwargs
        )
        made.append(provider)
        return provider, server

    yield _make
    for p in made:
        await p.aclose()


async def test_gemini_request_shape_and_usage(gemini):
    provider, server = gemini([httpx.Response(200, json=gemini_body())])
    response = await provider.generate(make_request())

    req = server.requests[0]
    assert str(req.url).endswith("/models/gemini-2.5-flash:generateContent")
    assert req.headers["x-goog-api-key"] == "g-key"
    body = server.bodies[0]
    assert body["systemInstruction"] == {"parts": [{"text": "You are the Critical Challenger."}]}
    # consecutive user messages merged; assistant mapped to "model"
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert len(body["contents"][0]["parts"]) == 2
    assert body["generationConfig"] == {"maxOutputTokens": 300, "temperature": 0.5}

    assert response.text == "A hybrid design is safer."
    assert response.usage.input_tokens == 120
    assert response.usage.output_tokens == 20  # answer + thinking tokens
    assert response.usage.estimated is False
    assert response.finish_reason == "stop"


async def test_gemini_json_mode_and_max_tokens_finish(gemini):
    provider, server = gemini([httpx.Response(200, json=gemini_body("{}", finish="MAX_TOKENS"))])
    response = await provider.generate(make_request(json_mode=True))
    assert server.bodies[0]["generationConfig"]["responseMimeType"] == "application/json"
    assert response.truncated


async def test_gemini_streaming(gemini):
    events = [
        {"candidates": [{"content": {"parts": [{"text": "Hybrid "}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "wins."}]}, "finishReason": "STOP"}],
         "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 4, "totalTokenCount": 54}},
    ]
    sse = "".join(f"data: {json.dumps(e)}\r\n\r\n" for e in events)
    provider, server = gemini([httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})])
    chunks = [c async for c in provider.stream(make_request())]
    assert "streamGenerateContent?alt=sse" in str(server.requests[0].url)
    assert [c.delta for c in chunks if c.delta] == ["Hybrid ", "wins."]
    final = chunks[-1].response
    assert final.text == "Hybrid wins." and final.usage.input_tokens == 50 and not final.usage.estimated


async def test_gemini_skips_thought_parts(gemini):
    body = gemini_body()
    body["candidates"][0]["content"]["parts"].insert(0, {"text": "internal reasoning", "thought": True})
    provider, _ = gemini([httpx.Response(200, json=body)])
    assert (await provider.generate(make_request())).text == "A hybrid design is safer."


async def test_gemini_blocked_reply_is_reported_not_fabricated(gemini):
    blocked = {"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}
    provider, _ = gemini([httpx.Response(200, json=blocked)], max_retries=0)
    with pytest.raises(ProviderError, match="blocked.*SAFETY"):
        await provider.generate(make_request())


async def test_gemini_empty_reply(gemini):
    provider, _ = gemini([httpx.Response(200, json=gemini_body(text=""))], max_retries=0)
    with pytest.raises(EmptyResponseError):
        await provider.generate(make_request())


@pytest.mark.parametrize(
    ("status", "message", "error"),
    [
        (400, "API key not valid. Please pass a valid API key.", AuthenticationError),
        (403, "Permission denied", AuthenticationError),
        (404, "models/gemini-9 is not found", InvalidModelError),
        (400, "The input token count exceeds the maximum number of tokens allowed", ContextLengthError),
    ],
)
async def test_gemini_error_mapping(gemini, status, message, error):
    provider, server = gemini(
        [httpx.Response(status, json={"error": {"code": status, "message": message}})], max_retries=2
    )
    with pytest.raises(error):
        await provider.generate(make_request())
    assert len(server.requests) == 1  # not retryable


async def test_gemini_rate_limit_retried(gemini):
    provider, server = gemini(
        [
            httpx.Response(429, json={"error": {"message": "Resource has been exhausted"}}),
            httpx.Response(200, json=gemini_body()),
        ],
        max_retries=1,
    )
    response = await provider.generate(make_request())
    assert response.attempts == 2 and len(server.requests) == 2


async def test_gemini_stream_error_status(gemini):
    provider, _ = gemini([httpx.Response(503, json={"error": {"message": "overloaded"}})], max_retries=0)
    with pytest.raises(ProviderUnavailableError):
        [c async for c in provider.stream(make_request())]


# =========================================================================== #
# Ollama
# =========================================================================== #


@pytest.fixture
async def ollama(app_config):
    made: list[OllamaProvider] = []

    def _make(responses: list[Any], **kwargs: Any):
        server = FakeServer(responses)
        model = app_config.get_model("ollama-llama3.1-8b", include_disabled=True)
        kwargs.setdefault("sleep", no_sleep)
        provider = OllamaProvider(model, app_config.provider_for(model), http_client=_client(server), **kwargs)
        made.append(provider)
        return provider, server

    yield _make
    for p in made:
        await p.aclose()


def ollama_body(text: str = "Local view: go hybrid.") -> dict:
    return {
        "model": "llama3.1:8b",
        "message": {"role": "assistant", "content": text},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 80,
        "eval_count": 7,
    }


async def test_ollama_request_shape_and_usage(ollama):
    provider, server = ollama([httpx.Response(200, json=ollama_body())])
    response = await provider.generate(make_request(json_mode=False))
    req = server.requests[0]
    assert str(req.url) == "http://localhost:11434/api/chat"
    body = server.bodies[0]
    assert body["model"] == "llama3.1:8b" and body["stream"] is False
    assert body["options"] == {"num_predict": 300, "num_ctx": 8192, "temperature": 0.5}
    assert body["messages"][0]["role"] == "system"
    assert "format" not in body
    assert response.text == "Local view: go hybrid."
    assert (response.usage.input_tokens, response.usage.output_tokens, response.usage.estimated) == (80, 7, False)


async def test_ollama_streaming_ndjson(ollama):
    lines = [
        {"message": {"role": "assistant", "content": "Go "}, "done": False},
        {"message": {"role": "assistant", "content": "hybrid."}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
         "prompt_eval_count": 40, "eval_count": 3},
    ]
    body = "\n".join(json.dumps(line) for line in lines) + "\n"
    provider, server = ollama([httpx.Response(200, text=body)])
    chunks = [c async for c in provider.stream(make_request())]
    assert server.bodies[0]["stream"] is True
    assert [c.delta for c in chunks if c.delta] == ["Go ", "hybrid."]
    assert chunks[-1].response.usage.output_tokens == 3


async def test_ollama_not_running(ollama):
    provider, _ = ollama([httpx.ConnectError("Connection refused")], max_retries=0)
    with pytest.raises(ProviderUnavailableError, match="ollama serve"):
        await provider.generate(make_request())


async def test_ollama_model_not_pulled(ollama):
    provider, _ = ollama([httpx.Response(404, json={"error": "model 'llama3.1:8b' not found, try pulling it first"})])
    with pytest.raises(InvalidModelError, match="pulling"):
        await provider.generate(make_request())


async def test_ollama_error_inside_stream(ollama):
    provider, _ = ollama([httpx.Response(200, text=json.dumps({"error": "out of memory"}) + "\n")], max_retries=0)
    with pytest.raises(ProviderUnavailableError, match="out of memory"):
        [c async for c in provider.stream(make_request())]


async def test_ollama_rate_limit_type_is_retryable(ollama):
    provider, server = ollama(
        [httpx.Response(429, json={"error": "busy"}), httpx.Response(200, json=ollama_body())], max_retries=1
    )
    assert (await provider.generate(make_request())).attempts == 2
    assert isinstance(RateLimitError("x"), ProviderError)
