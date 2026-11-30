"""Canned replies for offline demos (``--mock``): debate text, or JSON when a report is requested.

The JSON is built from the format example in the prompt itself (participant names
and score keys), so it stays valid if prompts or dimensions change in config.
Clearly labelled as mock output; never used with real providers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from src.models.schemas import LLMRequest

_PARTICIPANT = re.compile(r'"participant":\s*"([^"]+)"')
_SCORE_KEY = re.compile(r'"(\w+)":\s*<\d+-\d+>')
_SCORE_RANGE = re.compile(r"<(\d+)-(\d+)>")


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def demo_responder(display_name: str) -> Callable[[LLMRequest], str]:
    turn = {"n": 0}

    def reply(request: LLMRequest) -> str:
        prompt = request.messages[-1].content
        names = _unique(_PARTICIPANT.findall(prompt))
        if '"most_valuable_participant"' in prompt and names:
            keys = _unique(_SCORE_KEY.findall(prompt))
            low, high = (int(x) for x in (_SCORE_RANGE.search(prompt) or re.match(r"(\d+)-(\d+)", "1-10")).groups())
            evaluations = []
            for i, name in enumerate(names):
                score = max(low, min(high, high - 2 - i))
                evaluations.append(
                    {
                        "participant": name,
                        "scores": {k: score for k in keys},
                        "strengths": [f"(mock) {name} gave structured arguments"],
                        "weaknesses": [f"(mock) {name} offered little evidence"],
                    }
                )
            return json.dumps(
                {
                    "evaluations": evaluations,
                    "most_valuable_participant": names[0],
                    "most_valuable_insight": "(mock) proposed the hybrid approach",
                    "reasoning": f"(mock) evaluation written by {display_name}",
                }
            )
        if '"consensus_status"' in prompt and names:
            return json.dumps(
                {
                    "position_summaries": [{"participant": n, "summary": f"(mock) {n}'s final position"} for n in names],
                    "strongest_arguments": ["(mock) strongest argument"],
                    "key_disagreements": ["(mock) remaining disagreement"],
                    "contributions": [{"participant": n, "ideas": [f"(mock) idea from {n}"]} for n in names],
                    "agreed_points": ["(mock) agreed point"],
                    "consensus_status": "partial",
                    "recommended_solution": "(mock) recommended solution",
                    "recommendation_basis": "synthesis_judgement",
                    "alternative_solutions": ["(mock) alternative"],
                    "risks_and_limitations": ["(mock) risk"],
                    "confidence": "medium",
                    "unresolved_uncertainties": ["(mock) open question"],
                }
            )
        turn["n"] += 1
        return (
            f"**Demo reply {turn['n']} from {display_name}.** This text is generated locally in demo mode, "
            "without calling any language model, so you can try the interface without API keys. "
            "With real models configured, this bubble shows the model's actual argument, streamed as it is written."
        )

    return reply


def demo_provider_builder(config, model_id: str, *, chunk_delay: float = 0.0, first_token_delay: float = 0.0):
    """Provider factory for demo mode: one mock provider per model, no API keys, no network."""
    from src.models.configuration import ProviderConfig, ProviderType
    from src.providers.mock_provider import MockProvider

    model = config.get_model(model_id)
    return MockProvider(
        model,
        ProviderConfig(type=ProviderType.MOCK),
        script=[demo_responder(model.display_name)] * 10_000,
        chunk_size=12,
        chunk_delay=chunk_delay,
        first_token_delay=first_token_delay,
    )
