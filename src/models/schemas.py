"""Runtime data structures shared by providers and (later) the debate engine.

Providers accept an :class:`LLMRequest` and return an :class:`LLMResponse`, so the
orchestration layer never deals with provider-specific payloads.
"""

from __future__ import annotations

import math
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Rough characters-per-token ratio used only when a provider does not report usage.
CHARS_PER_TOKEN_ESTIMATE = 4


def estimate_tokens(text: str) -> int:
    """Cheap, dependency-free token estimate. Always labelled as estimated."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN_ESTIMATE))


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    content: str
    name: str | None = Field(default=None, description="Optional speaker label, e.g. a participant name.")

    def to_openai(self) -> dict[str, str]:
        message = {"role": self.role.value, "content": self.content}
        if self.name:
            message["name"] = self.name
        return message


class LLMRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    messages: list[ChatMessage] = Field(min_length=1)
    max_output_tokens: int = Field(gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    json_mode: bool = False

    def prompt_text(self) -> str:
        return "\n".join(m.content for m in self.messages)


class TokenUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated: bool = Field(description="True when counted locally instead of reported by the provider.")

    @model_validator(mode="before")
    @classmethod
    def _fill_total(cls, data: object) -> object:
        if isinstance(data, dict) and data.get("total_tokens") is None:
            data = {**data, "total_tokens": data.get("input_tokens", 0) + data.get("output_tokens", 0)}
        return data

    @classmethod
    def estimate(cls, request: LLMRequest, output_text: str) -> TokenUsage:
        return cls(
            input_tokens=estimate_tokens(request.prompt_text()),
            output_tokens=estimate_tokens(output_text),
            estimated=True,
        )


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    model_id: str
    provider_model_id: str
    usage: TokenUsage
    latency_ms: float = Field(ge=0)
    finish_reason: str | None = None
    attempts: int = Field(default=1, ge=1)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


class StreamChunk(BaseModel):
    """One piece of a streamed reply. The last chunk has ``done=True`` and the full response."""

    model_config = ConfigDict(frozen=True)

    delta: str = ""
    done: bool = False
    response: LLMResponse | None = None


# --------------------------------------------------------------------------- #
# Debate structures
# --------------------------------------------------------------------------- #

import uuid  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from src.models.configuration import (  # noqa: E402
    GenerationSettings,
    ModelConfig,
    Personality,
    ReportPhase,
    TurnKind,
)


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class SpeakerType(str, Enum):
    USER = "user"
    PARTICIPANT = "participant"
    SYSTEM = "system"


class MessageStatus(str, Enum):
    OK = "ok"
    ERROR = "error"  # the model call failed; content is an error notice, never model text
    SKIPPED = "skipped"  # the turn did not run (chat limit or token budget reached)


class DebateMessage(BaseModel):
    """One entry in the shared chat timeline."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=_new_id)
    speaker: SpeakerType
    display_name: str
    content: str
    participant_index: int | None = None
    model_id: str | None = None
    kind: TurnKind | ReportPhase | None = None
    round: int | None = None
    status: MessageStatus = MessageStatus.OK
    error_type: str | None = None
    usage: TokenUsage | None = None
    latency_ms: float | None = None
    truncated: bool = False  # the reply stopped at the participant's output-token limit
    created_at: datetime = Field(default_factory=_now)

    @property
    def is_model_text(self) -> bool:
        """True only for real model output that other participants may see."""
        return self.speaker is SpeakerType.PARTICIPANT and self.status is MessageStatus.OK


class Participant(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    display_name: str
    model: ModelConfig
    personality: Personality
    settings: GenerationSettings


class EventType(str, Enum):
    PHASE_STARTED = "phase_started"
    TURN_STARTED = "turn_started"
    TOKEN = "token"
    TURN_COMPLETED = "turn_completed"
    TURN_FAILED = "turn_failed"
    TURN_SKIPPED = "turn_skipped"
    PHASE_COMPLETED = "phase_completed"


class DebateEvent(BaseModel):
    """What the engine reports while it runs. The UI renders these as they arrive."""

    model_config = ConfigDict(frozen=True)

    type: EventType
    session_id: str
    phase: TurnKind | ReportPhase | None = None
    participant_index: int | None = None
    delta: str = ""
    message: DebateMessage | None = None
    detail: str | None = None
