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


# --------------------------------------------------------------------------- #
# Mocks that answer evaluation and consensus requests with JSON
# --------------------------------------------------------------------------- #

import json  # noqa: E402

PARTICIPANT_NAMES = ["Model Alpha", "Model Beta", "Model Gamma"]
DIMENSIONS = [
    "logical_reasoning", "technical_accuracy", "relevance", "evidence",
    "problem_solving", "practicality", "contribution",
]


def evaluation_json(self_name: str, scores: dict[str, float], mvp: str, insight: str = "the event-correlation layer") -> str:
    return json.dumps(
        {
            "evaluations": [
                {
                    "participant": name,
                    "scores": {d: score for d in DIMENSIONS},
                    "strengths": [f"{name} was clear"],
                    "weaknesses": [f"{name} lacked data"],
                }
                for name, score in scores.items()
                if name != self_name
            ],
            "most_valuable_participant": mvp,
            "most_valuable_insight": insight,
            "reasoning": f"{self_name}'s reasoning",
        }
    )


def consensus_json(status: str = "partial", basis: str = "synthesis_judgement", names=PARTICIPANT_NAMES) -> str:
    return json.dumps(
        {
            "position_summaries": [{"participant": n, "summary": f"{n} backs a hybrid design"} for n in names],
            "strongest_arguments": ["Hybrid keeps deterministic alerts (Model Beta)"],
            "key_disagreements": ["How fast to phase out thresholds"],
            "contributions": [{"participant": n, "ideas": [f"idea from {n}"]} for n in names],
            "agreed_points": ["Do not fully replace threshold monitoring"],
            "consensus_status": status,
            "recommended_solution": "Adopt a hybrid architecture with an event-correlation layer.",
            "recommendation_basis": basis,
            "alternative_solutions": ["Stay threshold-only"],
            "risks_and_limitations": ["False positives"],
            "confidence": "medium",
            "unresolved_uncertainties": ["Cost of the correlation layer"],
        }
    )


def is_evaluation_request(request) -> bool:
    return '"most_valuable_participant"' in request.messages[-1].content


def is_consensus_request(request) -> bool:
    return '"consensus_status"' in request.messages[-1].content


def smart_script(
    label: str,
    self_name: str,
    scores: dict[str, float] | None = None,
    mvp: str | None = None,
    consensus: str | None = None,
    bad_evaluations: int = 0,
    count: int = 60,
) -> list:
    """Replies with debate text, or evaluation/consensus JSON when asked for it.

    ``bad_evaluations`` makes the first N evaluation replies malformed, to test repair.
    """
    scores = scores or {n: 7 for n in PARTICIPANT_NAMES}
    mvp = mvp or next(n for n in PARTICIPANT_NAMES if n != self_name)
    state = {"turn": 0, "bad": bad_evaluations}

    def reply(request):
        if is_evaluation_request(request):
            if state["bad"] > 0:
                state["bad"] -= 1
                return "Sure! Here are my scores: {not valid json"
            return evaluation_json(self_name, scores, mvp)
        if is_consensus_request(request):
            return consensus or consensus_json()
        state["turn"] += 1
        return f"{label} reply {state['turn']}"

    return [reply] * count
