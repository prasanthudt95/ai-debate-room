"""Ask a model for JSON, validate it, and give the model a chance to repair bad output.

Malformed or invalid JSON is never patched or guessed at. The model is shown the
problem and asked again (up to ``repair_attempts`` times); if it still fails, a
:class:`StructuredOutputError` is raised and the caller reports the failure.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import TypeVar

from pydantic import ValidationError

from src.models.schemas import ChatMessage, LLMRequest, LLMResponse, Role, TokenUsage
from src.providers.base import BaseProvider, ProviderError

logger = logging.getLogger(__name__)

T = TypeVar("T")

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)


class StructuredOutputError(ProviderError):
    user_message = "The model did not return a usable structured answer."

    def __init__(self, message: str, *, model_id: str | None = None, responses: list[LLMResponse] | None = None):
        super().__init__(message, model_id=model_id)
        self.responses = responses or []


def extract_json(text: str) -> dict:
    """Parse a JSON object from a reply, tolerating code fences or a short preamble."""
    cleaned = text.strip()
    fenced = _FENCE.match(cleaned)
    if fenced:
        cleaned = fenced.group(1)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("the reply did not contain a JSON object") from None
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"the JSON is malformed ({exc.msg} at character {exc.pos})") from None
    if not isinstance(value, dict):
        raise ValueError("the reply must be a JSON object")
    return value


def _describe(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for err in exc.errors()[:5]:
            where = ".".join(str(x) for x in err["loc"]) or "top level"
            parts.append(f"{where}: {err['msg']}")
        return "; ".join(parts)
    return str(exc)


def combine_usage(responses: list[LLMResponse]) -> TokenUsage | None:
    if not responses:
        return None
    return TokenUsage(
        input_tokens=sum(r.usage.input_tokens for r in responses),
        output_tokens=sum(r.usage.output_tokens for r in responses),
        estimated=any(r.usage.estimated for r in responses),
    )


async def request_structured(
    provider: BaseProvider,
    request: LLMRequest,
    parse: Callable[[dict], T],
    *,
    repair_template: str,
    json_format: str,
    repair_attempts: int,
) -> tuple[T, list[LLMResponse]]:
    """Return ``(parse(json), responses)``. ``parse`` raises ValueError/ValidationError on bad content."""
    messages = list(request.messages)
    responses: list[LLMResponse] = []
    error = "unknown problem"
    for attempt in range(repair_attempts + 1):
        response = await provider.generate(request.model_copy(update={"messages": messages}))
        responses.append(response)
        try:
            return parse(extract_json(response.text)), responses
        except (ValueError, ValidationError) as exc:
            error = _describe(exc)
            logger.warning("model=%s structured reply rejected (attempt %d): %s", provider.model_id, attempt + 1, error)
        messages = [
            *messages,
            ChatMessage(role=Role.ASSISTANT, content=response.text),
            ChatMessage(role=Role.USER, content=repair_template.format(error=error, json_format=json_format)),
        ]
    raise StructuredOutputError(
        f"no valid JSON after {repair_attempts + 1} attempt(s): {error}", model_id=provider.model_id, responses=responses
    )
