"""Tests for the provider abstraction, the mock provider, the factory and the OpenAI adapter.

The OpenAI adapter is exercised through the real OpenAI SDK with a fake HTTP
transport, so request building, response parsing and error mapping are all
tested without network access or an API key.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from src.config.config_loader import ConfigError, load_config
from src.models.configuration import ProviderConfig, ProviderType
from src.models.schemas import ChatMessage, LLMRequest, Role, StreamChunk
from src.providers.base import (
    AuthenticationError,
    BaseProvider,
    ContextLengthError,
    EmptyResponseError,
    InvalidModelError,
    ProviderNotImplementedError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
)
from src.providers.gemini_provider import GeminiProvider
from src.providers.mock_provider import MockProvider
from src.providers.ollama_provider import OllamaProvider
from src.providers.openai_provider import OpenAICompatibleProvider
from src.providers.provider_factory import build_provider
from tests.conftest import no_sleep


def make_request(**kwargs: Any) -> LLMRequest:
    defaults: dict[str, Any] = {
        "messages": [
            ChatMessage(role=Role.SYSTEM, content="You are the Technical Analyst."),
            ChatMessage(role=Role.USER, content="Should we replace threshold monitoring with AI?"),
        ],
        "max_output_tokens": 200,
        "temperature": 0.4,
    }
    defaults.update(kwargs)
    return LLMRequest(**defaults)


class SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


@pytest.fixture
def mock_provider_factory(app_config):
    model = app_config.get_model("gpt-4o-mini")
    provider_config = ProviderConfig(type=ProviderType.MOCK)

    def _make(**kwargs: Any) -> MockProvider:
        kwargs.setdefault("sleep", no_sleep)
        return MockProvider(model, provider_config, **kwargs)

    return _make


# =========================================================================== #
# Mock provider + BaseProvider behaviour
# =========================================================================== #


async def test_mock_returns_script_in_order_and_records_requests(mock_provider_factory):
    provider = mock_provider_factory(script=["first", "second"], default_reply="later")
    request = make_request()
    assert (await provider.generate(request)).text == "first"
    assert (await provider.generate(request)).text == "second"
    assert (await provider.generate(request)).text == "later"
    assert len(provider.requests) == 3 and provider.requests[0] is request


async def test_mock_usage_is_marked_estimated(mock_provider_factory):
    response = await mock_provider_factory(script=["a reply of some length"]).generate(make_request())
    assert response.usage.estimated is True
    assert response.usage.total_tokens == response.usage.input_tokens + response.usage.output_tokens > 0


async def test_stream_yields_deltas_then_final_response(mock_provider_factory):
    provider = mock_provider_factory(script=["Hybrid monitoring is safer."], chunk_size=5)
    chunks = [c async for c in provider.stream(make_request())]
    assert "".join(c.delta for c in chunks) == "Hybrid monitoring is safer."
    assert len(chunks) > 2
    assert chunks[-1].done and chunks[-1].response.text == "Hybrid monitoring is safer."


async def test_retryable_error_is_retried_with_backoff(mock_provider_factory):
    sleeper = SleepRecorder()
    provider = mock_provider_factory(
        script=[ProviderUnavailableError("503"), ProviderUnavailableError("503"), "ok"],
        sleep=sleeper,
        max_retries=2,
        retry_backoff_seconds=1.0,
    )
    response = await provider.generate(make_request())
    assert response.text == "ok" and response.attempts == 3
    assert sleeper.delays == [1.0, 2.0]


async def test_rate_limit_respects_retry_after(mock_provider_factory):
    sleeper = SleepRecorder()
    provider = mock_provider_factory(
        script=[RateLimitError("429", retry_after=7)], sleep=sleeper, max_retries=1, retry_backoff_seconds=1.0
    )
    await provider.generate(make_request())
    assert sleeper.delays == [7]


async def test_non_retryable_error_fails_immediately(mock_provider_factory):
    provider = mock_provider_factory(script=[AuthenticationError("bad key"), "never used"], max_retries=3)
    with pytest.raises(AuthenticationError) as exc:
        await provider.generate(make_request())
    assert exc.value.model_id == "gpt-4o-mini"
    assert len(provider.requests) == 1


async def test_gives_up_after_max_retries(mock_provider_factory):
    provider = mock_provider_factory(
        script=[ProviderTimeoutError("t1"), ProviderTimeoutError("t2"), "too late"], max_retries=1
    )
    with pytest.raises(ProviderTimeoutError):
        await provider.generate(make_request())
    assert len(provider.requests) == 2


async def test_empty_response_is_an_error_not_fabricated(mock_provider_factory):
    provider = mock_provider_factory(script=["   "], max_retries=0)
    with pytest.raises(EmptyResponseError):
        await provider.generate(make_request())


async def test_request_timeout(app_config):
    class SlowProvider(MockProvider):
        async def _generate(self, request):
            await asyncio.sleep(5)

    provider = SlowProvider(
        app_config.get_model("gpt-4o-mini"),
        ProviderConfig(type=ProviderType.MOCK),
        timeout_seconds=0.05,
        max_retries=0,
    )
    with pytest.raises(ProviderTimeoutError, match="0.05s"):
        await provider.generate(make_request())


async def test_stream_retries_when_nothing_was_sent_yet(mock_provider_factory):
    provider = mock_provider_factory(script=[ProviderUnavailableError("down"), "recovered"], max_retries=1)
    chunks = [c async for c in provider.stream(make_request())]
    assert chunks[-1].response.text == "recovered"
    assert chunks[-1].response.attempts == 2


async def test_stream_failure_after_partial_output_is_not_retried(app_config):
    class BreaksMidStream(MockProvider):
        async def _stream(self, request):
            self.requests.append(request)
            yield StreamChunk(delta="partial ")
            raise ProviderUnavailableError("connection dropped")

    provider = BreaksMidStream(
        app_config.get_model("gpt-4o-mini"), ProviderConfig(type=ProviderType.MOCK), max_retries=3, sleep=no_sleep
    )
    received: list[str] = []
    with pytest.raises(ProviderUnavailableError):
        async for chunk in provider.stream(make_request()):
            received.append(chunk.delta)
    assert received == ["partial "]
    assert len(provider.requests) == 1


# =========================================================================== #
# Provider factory
# =========================================================================== #


async def test_factory_builds_openai_provider_with_key(app_config):
    provider = build_provider(app_config, "gpt-4o-mini", env={"OPENAI_API_KEY": "sk-test"})
    try:
        assert isinstance(provider, OpenAICompatibleProvider)
        assert isinstance(provider, BaseProvider)
        assert provider.timeout_seconds == 60
    finally:
        await provider.aclose()


async def test_factory_refuses_missing_key(app_config):
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        build_provider(app_config, "gpt-4o-mini", env={})


async def test_factory_builds_gemini_and_ollama(app_config, edit_config):
    gemini = build_provider(app_config, "gemini-2.5-flash", env={"GEMINI_API_KEY": "x"})
    assert isinstance(gemini, GeminiProvider)
    await gemini.aclose()

    def enable_ollama(data):
        data["models"][-1]["enabled"] = True

    config = load_config(edit_config("models.json", enable_ollama))
    ollama = build_provider(config, "ollama-llama3.1-8b", env={})  # no key needed
    assert isinstance(ollama, OllamaProvider)
    await ollama.aclose()


async def test_factory_reports_unregistered_provider_type(app_config, monkeypatch):
    from src.providers import provider_factory

    monkeypatch.delitem(provider_factory._REGISTRY, ProviderType.GEMINI)
    with pytest.raises(ProviderNotImplementedError, match="gemini"):
        build_provider(app_config, "gemini-2.5-flash", env={"GEMINI_API_KEY": "x"})


async def test_factory_builds_mock_provider_from_config(edit_config):
    def add_mock(data):
        data["providers"]["fake"] = {"type": "mock"}
        data["models"].append(dict(data["models"][0], id="fake-model", provider="fake", api_key_env=None))

    config = load_config(edit_config("models.json", add_mock))
    provider = build_provider(config, "fake-model", env={}, script=["hello"])
    assert isinstance(provider, MockProvider)
    assert (await provider.generate(make_request())).text == "hello"


# =========================================================================== #
# OpenAI-compatible adapter (real SDK, fake HTTP)
# =========================================================================== #


def completion_body(content: str | None = "AI helps, but keep thresholds.", usage: bool = True) -> dict:
    body: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }
    if usage:
        body["usage"] = {"prompt_tokens": 42, "completion_tokens": 9, "total_tokens": 51}
    return body


def sse_body(pieces: list[str], with_usage: bool = True) -> bytes:
    events = []
    for i, piece in enumerate(pieces):
        events.append(
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": piece},
                        "finish_reason": "stop" if i == len(pieces) - 1 else None,
                    }
                ],
            }
        )
    if with_usage:
        events.append(
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [],
                "usage": {"prompt_tokens": 30, "completion_tokens": 6, "total_tokens": 36},
            }
        )
    lines = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return lines.encode()


class FakeAPI:
    """Serves queued HTTP responses and records each request body."""

    def __init__(self, http, responses: list[Any]):
        self.http = http
        self.responses = list(responses)
        self.bodies: list[dict] = []

    def __call__(self, request):
        self.bodies.append(json.loads(request.content))
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
async def openai_provider(app_config, mock_http, http):
    created: list[OpenAICompatibleProvider] = []

    def _make(responses: list[Any], model_id: str = "gpt-4o-mini", model=None, **kwargs: Any):
        api = FakeAPI(http, responses)
        model = model or app_config.get_model(model_id)
        kwargs.setdefault("sleep", no_sleep)
        provider = OpenAICompatibleProvider(
            model, app_config.provider_for(model), api_key="sk-test", http_client=mock_http(api), **kwargs
        )
        created.append(provider)
        return provider, api

    yield _make
    for provider in created:
        await provider.aclose()


async def test_openai_success_builds_request_and_parses_usage(openai_provider, http):
    provider, api = openai_provider([http.Response(200, json=completion_body())])
    response = await provider.generate(make_request())

    assert response.text == "AI helps, but keep thresholds."
    assert response.usage.input_tokens == 42 and response.usage.output_tokens == 9
    assert response.usage.estimated is False
    assert response.finish_reason == "stop" and response.attempts == 1

    sent = api.bodies[0]
    assert sent["model"] == "gpt-4o-mini"
    assert sent["max_tokens"] == 200 and sent["temperature"] == 0.4
    assert [m["role"] for m in sent["messages"]] == ["system", "user"]
    assert "response_format" not in sent


async def test_openai_uses_configured_output_token_param(openai_provider, app_config, http):
    model = app_config.get_model("gpt-4o-mini").model_copy(update={"output_token_param": "max_completion_tokens"})
    provider, api = openai_provider([http.Response(200, json=completion_body())], model=model)
    await provider.generate(make_request())
    assert api.bodies[0]["max_completion_tokens"] == 200 and "max_tokens" not in api.bodies[0]


async def test_openai_json_mode_and_unsupported_capabilities(openai_provider, app_config, http):
    provider, api = openai_provider([http.Response(200, json=completion_body("{}"))])
    await provider.generate(make_request(json_mode=True))
    assert api.bodies[0]["response_format"] == {"type": "json_object"}

    bare = app_config.get_model("gpt-4o-mini").model_copy(update={"capabilities": []})
    provider, api = openai_provider([http.Response(200, json=completion_body())], model=bare)
    await provider.generate(make_request(json_mode=True))
    sent = api.bodies[0]
    assert "temperature" not in sent and "response_format" not in sent
    assert [m["role"] for m in sent["messages"]] == ["user"]  # system prompt folded into the user turn
    assert sent["messages"][0]["content"].startswith("You are the Technical Analyst.")


async def test_openai_missing_usage_falls_back_to_estimate(openai_provider, http):
    provider, _ = openai_provider([http.Response(200, json=completion_body(usage=False))])
    response = await provider.generate(make_request())
    assert response.usage.estimated is True and response.usage.output_tokens > 0


async def test_openai_streaming(openai_provider, http):
    body = sse_body(["Hybrid ", "monitoring ", "wins."])
    provider, api = openai_provider(
        [http.Response(200, content=body, headers={"content-type": "text/event-stream"})]
    )
    chunks = [c async for c in provider.stream(make_request())]
    assert [c.delta for c in chunks if c.delta] == ["Hybrid ", "monitoring ", "wins."]
    final = chunks[-1].response
    assert final.text == "Hybrid monitoring wins."
    assert final.usage.output_tokens == 6 and final.usage.estimated is False
    assert api.bodies[0]["stream"] is True
    assert api.bodies[0]["stream_options"] == {"include_usage": True}


async def test_openai_streaming_empty_reply_is_error(openai_provider, http):
    body = sse_body([""], with_usage=False)
    provider, _ = openai_provider(
        [http.Response(200, content=body, headers={"content-type": "text/event-stream"})], max_retries=0
    )
    with pytest.raises(EmptyResponseError):
        [c async for c in provider.stream(make_request())]


async def test_openai_invalid_key_not_retried(openai_provider, http):
    provider, api = openai_provider(
        [http.Response(401, json={"error": {"message": "Incorrect API key", "type": "invalid_request_error"}})],
        max_retries=3,
    )
    with pytest.raises(AuthenticationError):
        await provider.generate(make_request())
    assert len(api.bodies) == 1


async def test_openai_rate_limit_then_success(openai_provider, http):
    sleeper = SleepRecorder()
    provider, api = openai_provider(
        [
            http.Response(429, json={"error": {"message": "slow down"}}, headers={"retry-after": "3"}),
            http.Response(200, json=completion_body()),
        ],
        sleep=sleeper,
        max_retries=2,
        retry_backoff_seconds=0.5,
    )
    response = await provider.generate(make_request())
    assert response.attempts == 2 and len(api.bodies) == 2
    assert sleeper.delays == [3.0]


async def test_openai_unknown_model(openai_provider, http):
    provider, _ = openai_provider([http.Response(404, json={"error": {"message": "model does not exist"}})])
    with pytest.raises(InvalidModelError, match="gpt-4o-mini"):
        await provider.generate(make_request())


async def test_openai_context_length_error(openai_provider, http):
    provider, api = openai_provider(
        [
            http.Response(
                400,
                json={"error": {"message": "This model's maximum context length is 128000 tokens", "code": "context_length_exceeded"}},
            )
        ],
        max_retries=2,
    )
    with pytest.raises(ContextLengthError):
        await provider.generate(make_request())
    assert len(api.bodies) == 1


async def test_openai_outage_retried_then_reported(openai_provider, http):
    provider, api = openai_provider([http.Response(503, json={"error": {"message": "overloaded"}})], max_retries=2)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.generate(make_request())
    assert len(api.bodies) == 3
    assert "could not be reached" in exc.value.user_message


async def test_openai_network_failure(openai_provider, http):
    provider, _ = openai_provider([http.ConnectError("connection refused")], max_retries=0)
    with pytest.raises(ProviderUnavailableError):
        await provider.generate(make_request())


async def test_openai_empty_content(openai_provider, http):
    provider, _ = openai_provider([http.Response(200, json=completion_body(content=""))], max_retries=0)
    with pytest.raises(EmptyResponseError):
        await provider.generate(make_request())


def test_timeouts_and_retries_fall_back_to_debate_settings(edit_config):
    from src.config.config_loader import load_config
    from src.providers.provider_factory import build_provider

    def change_models(data):
        data["providers"]["openai"].pop("timeout_seconds", None)
        data["providers"]["openai"].pop("max_retries", None)

    edit_config("models.json", change_models)
    path = edit_config(
        "debate_settings.json",
        lambda d: d["reliability"].update(request_timeout_seconds=12, max_retries=4),
    )
    config = load_config(path)
    env = {"OPENAI_API_KEY": "sk-test", "GEMINI_API_KEY": "g-test"}
    openai = build_provider(config, "gpt-4o-mini", env=env)
    assert (openai.timeout_seconds, openai.max_retries) == (12, 4)
    gemini = build_provider(config, "gemini-2.5-flash", env=env)  # sets its own values in models.json
    assert (gemini.timeout_seconds, gemini.max_retries) == (60, 2)
