"""Mock-provider helpers shared by the engine tests."""

from __future__ import annotations

import asyncio
from typing import Any

from src.models.configuration import ProviderConfig, ProviderType
from src.providers.mock_provider import MockProvider
from tests.conftest import no_sleep


class DelayedMock(MockProvider):
    """A mock that waits before answering, to control completion order."""

    def __init__(self, *args: Any, delay: float = 0.0, gate: asyncio.Barrier | None = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.delay = delay
        self.gate = gate

    async def _wait(self) -> None:
        if self.gate is not None:
            await self.gate.wait()  # only passes once all three have started
        await asyncio.sleep(self.delay)

    async def _generate(self, request):
        await self._wait()
        return await super()._generate(request)

    async def _stream(self, request):
        await self._wait()
        async for chunk in super()._stream(request):
            yield chunk


class MockFleet:
    """Builds one mock provider per model and remembers them for assertions."""

    def __init__(self, scripts: dict[str, list] | None = None, **options: dict[str, Any]):
        self.scripts = scripts or {}
        self.options = options  # model_id -> extra kwargs (delay, gate, max_retries...)
        self.providers: dict[str, MockProvider] = {}

    def __call__(self, config, model_id: str) -> MockProvider:
        model = config.get_model(model_id)
        kwargs = {"sleep": no_sleep, "max_retries": 0, **self.options.get(model_id.replace("-", "_").replace(".", "_"), {})}
        provider = DelayedMock(
            model,
            ProviderConfig(type=ProviderType.MOCK),
            script=list(self.scripts.get(model_id, [])),
            default_reply=f"Opening from {model.display_name}.",
            **kwargs,
        )
        self.providers[model_id] = provider
        return provider


async def collect(gen) -> list:
    return [event async for event in gen]


def numbered(label: str, count: int = 30) -> list:
    """Script steps that reply "<label> reply 1", "<label> reply 2", ..."""
    return [lambda request, n=n: f"{label} reply {n}" for n in range(1, count + 1)]
