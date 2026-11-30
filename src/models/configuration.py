"""Pydantic models for the JSON configuration files in ``config/``.

Every file is validated strictly (unknown keys are rejected) so that typos are
reported at startup instead of being silently ignored.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ID_PATTERN = r"^[a-z0-9][a-z0-9_.:-]*$"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _duplicates(values: list[str]) -> list[str]:
    seen: set[str] = set()
    dupes: list[str] = []
    for value in values:
        if value in seen and value not in dupes:
            dupes.append(value)
        seen.add(value)
    return dupes


# --------------------------------------------------------------------------- #
# models.json
# --------------------------------------------------------------------------- #


class ProviderType(str, Enum):
    OPENAI_COMPATIBLE = "openai_compatible"
    GEMINI = "gemini"
    OLLAMA = "ollama"
    MOCK = "mock"


# Provider types that never need an API key.
KEYLESS_PROVIDER_TYPES = {ProviderType.OLLAMA, ProviderType.MOCK}


class Capability(str, Enum):
    STREAMING = "streaming"
    STREAM_USAGE = "stream_usage"  # token usage reported at the end of a stream
    JSON_MODE = "json_mode"
    SYSTEM_PROMPT = "system_prompt"
    TEMPERATURE = "temperature"


class ProviderConfig(StrictModel):
    type: ProviderType
    base_url: str | None = None
    # null: use debate_settings.json -> reliability (request_timeout_seconds, max_retries)
    timeout_seconds: float | None = Field(default=None, gt=0, le=600)
    max_retries: int | None = Field(default=None, ge=0, le=10)

    @model_validator(mode="after")
    def _base_url_required(self) -> ProviderConfig:
        if self.type in {ProviderType.OPENAI_COMPATIBLE, ProviderType.OLLAMA} and not self.base_url:
            raise ValueError(f"base_url is required for provider type '{self.type.value}'")
        return self


class ModelLimits(StrictModel):
    max_input_tokens: int = Field(gt=0, description="Budget for the prompt sent on each turn.")
    max_output_tokens: int = Field(gt=0, description="Default reply length limit.")
    context_window: int = Field(gt=0, description="Model's total context size.")
    max_output_tokens_cap: int = Field(gt=0, description="Highest output limit the model accepts.")

    @model_validator(mode="after")
    def _consistent(self) -> ModelLimits:
        if self.max_output_tokens > self.max_output_tokens_cap:
            raise ValueError(
                f"max_output_tokens ({self.max_output_tokens}) exceeds "
                f"max_output_tokens_cap ({self.max_output_tokens_cap})"
            )
        if self.max_input_tokens + self.max_output_tokens > self.context_window:
            raise ValueError(
                f"max_input_tokens + max_output_tokens ({self.max_input_tokens + self.max_output_tokens}) "
                f"exceeds context_window ({self.context_window})"
            )
        return self


class TemperatureConfig(StrictModel):
    default: float = Field(ge=0.0, le=2.0)
    min: float = Field(default=0.0, ge=0.0, le=2.0)
    max: float = Field(default=2.0, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def _ordered(self) -> TemperatureConfig:
        if not (self.min <= self.default <= self.max):
            raise ValueError(f"temperature must satisfy min <= default <= max (got {self.min}, {self.default}, {self.max})")
        return self


class Pricing(StrictModel):
    input_per_1m_usd: float = Field(ge=0)
    output_per_1m_usd: float = Field(ge=0)


class Avatar(StrictModel):
    emoji: str = Field(min_length=1, max_length=8)
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")


class ModelConfig(StrictModel):
    id: str = Field(pattern=ID_PATTERN)
    display_name: str = Field(min_length=1)
    provider: str = Field(min_length=1, description="Key into ModelsFile.providers.")
    provider_model_id: str = Field(min_length=1)
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Z_][A-Z0-9_]*$")
    enabled: bool = True
    capabilities: list[Capability] = Field(default_factory=list)
    output_token_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    limits: ModelLimits
    temperature: TemperatureConfig
    pricing: Pricing | None = None
    avatar: Avatar | None = None

    def supports(self, capability: Capability) -> bool:
        return capability in self.capabilities


class ModelsFile(StrictModel):
    schema_version: Literal[1]
    allow_duplicate_models: bool = False
    providers: dict[str, ProviderConfig] = Field(min_length=1)
    models: list[ModelConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _cross_checks(self) -> ModelsFile:
        dupes = _duplicates([m.id for m in self.models])
        if dupes:
            raise ValueError(f"duplicate model ids: {', '.join(dupes)}")
        for model in self.models:
            provider = self.providers.get(model.provider)
            if provider is None:
                raise ValueError(
                    f"model '{model.id}' uses unknown provider '{model.provider}' "
                    f"(defined providers: {', '.join(sorted(self.providers))})"
                )
            if provider.type not in KEYLESS_PROVIDER_TYPES and not model.api_key_env:
                raise ValueError(f"model '{model.id}' needs api_key_env for provider type '{provider.type.value}'")
        return self


# --------------------------------------------------------------------------- #
# domains.json
# --------------------------------------------------------------------------- #


class PromptTemplate(StrictModel):
    id: str = Field(pattern=ID_PATTERN)
    name: str = Field(min_length=1)
    description: str = ""
    instructions: str = ""


class Domain(StrictModel):
    id: str = Field(pattern=ID_PATTERN)
    display_name: str = Field(min_length=1)
    description: str = ""
    enabled: bool = True
    is_custom: bool = False
    default_instructions: str = ""
    evaluation_criteria: list[str] = Field(default_factory=list)
    prompt_templates: list[PromptTemplate] = Field(min_length=1)

    @model_validator(mode="after")
    def _checks(self) -> Domain:
        dupes = _duplicates([t.id for t in self.prompt_templates])
        if dupes:
            raise ValueError(f"domain '{self.id}' has duplicate template ids: {', '.join(dupes)}")
        if not self.is_custom and not self.default_instructions.strip():
            raise ValueError(f"domain '{self.id}' needs default_instructions (only custom domains may leave it empty)")
        return self

    def get_template(self, template_id: str) -> PromptTemplate:
        for template in self.prompt_templates:
            if template.id == template_id:
                return template
        raise KeyError(f"template '{template_id}' not found in domain '{self.id}'")


class DomainsFile(StrictModel):
    schema_version: Literal[1]
    domains: list[Domain] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> DomainsFile:
        dupes = _duplicates([d.id for d in self.domains])
        if dupes:
            raise ValueError(f"duplicate domain ids: {', '.join(dupes)}")
        return self


class CustomDomainInput(StrictModel):
    """A temporary domain the user defines at debate time (no file edits needed)."""

    name: str = Field(min_length=1, max_length=100)
    instructions: str = Field(min_length=1, max_length=5000)
    evaluation_criteria: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# personalities.json
# --------------------------------------------------------------------------- #


class PersonalityBehaviour(StrictModel):
    agreement_requires_justification: bool = False


class Personality(StrictModel):
    id: str = Field(pattern=ID_PATTERN)
    name: str = Field(min_length=1)
    short_label: str = Field(min_length=1, max_length=20)
    enabled: bool = True
    instructions: str = Field(min_length=1)
    behaviour: PersonalityBehaviour = Field(default_factory=PersonalityBehaviour)


class PersonalitiesFile(StrictModel):
    schema_version: Literal[1]
    personalities: list[Personality] = Field(min_length=1)
    default_assignment: list[str] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def _checks(self) -> PersonalitiesFile:
        dupes = _duplicates([p.id for p in self.personalities])
        if dupes:
            raise ValueError(f"duplicate personality ids: {', '.join(dupes)}")
        enabled = {p.id for p in self.personalities if p.enabled}
        missing = [pid for pid in self.default_assignment if pid not in enabled]
        if missing:
            raise ValueError(f"default_assignment refers to unknown or disabled personalities: {', '.join(missing)}")
        return self


# --------------------------------------------------------------------------- #
# debate_settings.json
# --------------------------------------------------------------------------- #


class TurnKind(str, Enum):
    OPENING = "opening"
    REBUTTAL = "rebuttal"
    FINAL_POSITION = "final_position"
    FOLLOW_UP = "follow_up"


class ReportPhase(str, Enum):
    """Phases that produce structured reports rather than chat turns (never count toward the chat limit)."""

    PEER_EVALUATION = "peer_evaluation"
    CONSENSUS = "consensus"


class ParticipantsSettings(StrictModel):
    count: Literal[3] = 3
    display_names: list[str] = Field(min_length=3, max_length=3)

    @field_validator("display_names")
    @classmethod
    def _unique_names(cls, names: list[str]) -> list[str]:
        if len(set(names)) != len(names):
            raise ValueError("participant display_names must be unique")
        if any(not n.strip() for n in names):
            raise ValueError("participant display_names must not be empty")
        return names


class RangeSetting(StrictModel):
    default: int
    min: int = Field(ge=1)
    max: int

    @model_validator(mode="after")
    def _ordered(self) -> RangeSetting:
        if not (self.min <= self.default <= self.max):
            raise ValueError(f"must satisfy min <= default <= max (got {self.min}, {self.default}, {self.max})")
        return self


class TurnLimitSettings(StrictModel):
    """Chat limit: when enabled, each model speaks at most ``max_turns_per_model`` times per debate."""

    enabled: bool = False
    max_turns_per_model: int = 5
    min: int = Field(default=2, ge=1)
    max: int = 30
    counts: list[TurnKind] = Field(default_factory=lambda: list(TurnKind))

    @model_validator(mode="after")
    def _checks(self) -> TurnLimitSettings:
        if not (self.min <= self.max_turns_per_model <= self.max):
            raise ValueError(
                f"max_turns_per_model must be between {self.min} and {self.max} (got {self.max_turns_per_model})"
            )
        if TurnKind.FINAL_POSITION in self.counts and TurnKind.OPENING in self.counts and self.min < 2:
            raise ValueError("turn_limit.min must be at least 2 when both openings and final positions count")
        return self


class GenerationOverrides(StrictModel):
    """Debate-wide overrides. ``null`` means: use each model's own default."""

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    max_input_tokens: int | None = Field(default=None, gt=0)


class PhaseSettings(StrictModel):
    peer_evaluation: bool = True
    final_consensus: bool = True
    synthesis_participant: int = Field(default=0, ge=0, le=2)


class ReliabilitySettings(StrictModel):
    request_timeout_seconds: float = Field(default=60, gt=0, le=600)
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_backoff_seconds: float = Field(default=2.0, ge=0, le=60)
    max_total_tokens_per_debate: int = Field(default=200_000, gt=0)
    # Optional limit on the estimated cost (from models.json pricing) of one debate; null = no limit.
    max_estimated_cost_usd_per_debate: float | None = Field(default=None, gt=0)


class StreamingSettings(StrictModel):
    enabled: bool = True


class EvaluationDimension(StrictModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1)
    description: str = ""


def _default_dimensions() -> list[EvaluationDimension]:
    return [
        EvaluationDimension(id="logical_reasoning", label="Logical reasoning"),
        EvaluationDimension(id="technical_accuracy", label="Technical accuracy"),
        EvaluationDimension(id="relevance", label="Relevance"),
        EvaluationDimension(id="evidence", label="Evidence and supporting arguments"),
        EvaluationDimension(id="problem_solving", label="Problem-solving ability"),
        EvaluationDimension(id="practicality", label="Practicality of proposed solutions"),
        EvaluationDimension(id="contribution", label="Contribution to the discussion"),
    ]


class EvaluationSettings(StrictModel):
    dimensions: list[EvaluationDimension] = Field(default_factory=_default_dimensions, min_length=1)
    score_min: int = Field(default=1, ge=0)
    score_max: int = Field(default=10, le=100)
    max_output_tokens: int = Field(default=1500, gt=0, description="Reply limit for each peer evaluation.")
    consensus_max_output_tokens: int = Field(default=2500, gt=0, description="Reply limit for the consensus report.")
    temperature: float | None = Field(default=0.2, ge=0.0, le=2.0, description="Low temperature for consistent scoring.")
    json_repair_attempts: int = Field(default=1, ge=0, le=3)

    @model_validator(mode="after")
    def _checks(self) -> EvaluationSettings:
        if self.score_min >= self.score_max:
            raise ValueError("score_min must be lower than score_max")
        dupes = _duplicates([d.id for d in self.dimensions])
        if dupes:
            raise ValueError(f"duplicate evaluation dimension ids: {', '.join(dupes)}")
        return self


class DebateSettings(StrictModel):
    schema_version: Literal[1]
    room_name: str = Field(default="AI Debate Room", min_length=1)
    participants: ParticipantsSettings
    rounds: RangeSetting
    turn_limit: TurnLimitSettings = Field(default_factory=TurnLimitSettings)
    generation_overrides: GenerationOverrides = Field(default_factory=GenerationOverrides)
    phases: PhaseSettings = Field(default_factory=PhaseSettings)
    reliability: ReliabilitySettings = Field(default_factory=ReliabilitySettings)
    streaming: StreamingSettings = Field(default_factory=StreamingSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)


# --------------------------------------------------------------------------- #
# Resolved per-participant generation settings
# --------------------------------------------------------------------------- #


class ParticipantOverrides(StrictModel):
    """Values a user picks for one participant in the UI. ``None`` = not set."""

    temperature: float | None = None
    max_output_tokens: int | None = None
    max_input_tokens: int | None = None


class GenerationSettings(StrictModel):
    temperature: float | None  # None when the model does not accept a temperature
    max_output_tokens: int
    max_input_tokens: int
    adjustments: list[str] = Field(default_factory=list)  # human-readable notes about clamping


# --------------------------------------------------------------------------- #
# prompts.json
# --------------------------------------------------------------------------- #

import string as _string  # noqa: E402

PARTICIPANT_PLACEHOLDERS = frozenset(
    {
        "display_name",
        "model_name",
        "personality_name",
        "personality_instructions",
        "domain_name",
        "domain_instructions",
        "template_name",
        "template_instructions",
        "roster",
        "max_output_tokens",
    }
)
PHASE_PLACEHOLDERS = PARTICIPANT_PLACEHOLDERS | {"topic", "round", "total_rounds", "turns_left"}


def template_fields(template: str) -> set[str]:
    """Return the ``{placeholder}`` names used in a format string."""
    return {field for _, field, _, _ in _string.Formatter().parse(template) if field}


def _check_placeholders(template: str, allowed: frozenset[str] | set[str], where: str) -> None:
    try:
        unknown = template_fields(template) - set(allowed)
    except ValueError as exc:  # unbalanced braces
        raise ValueError(f"{where}: invalid template ({exc})") from exc
    if unknown:
        raise ValueError(f"{where}: unknown placeholder(s) {sorted(unknown)}; allowed: {sorted(allowed)}")


class TranscriptPrompts(StrictModel):
    participant_label: str = "{display_name} ({personality_name})"
    user_label: str = "User"
    trimmed_notice: str = "[{count} earlier message(s) omitted]"

    @model_validator(mode="after")
    def _placeholders(self) -> TranscriptPrompts:
        _check_placeholders(self.participant_label, {"display_name", "personality_name", "model_name"}, "participant_label")
        _check_placeholders(self.user_label, set(), "user_label")
        _check_placeholders(self.trimmed_notice, {"count", "display_name"}, "trimmed_notice")
        return self


REPORT_PLACEHOLDERS = {
    "peer_evaluation": PARTICIPANT_PLACEHOLDERS
    | {"topic", "others", "dimensions", "criteria", "score_min", "score_max", "json_format"},
    "consensus_system": frozenset({"display_name", "model_name", "domain_name", "roster"}),
    "consensus": frozenset({"topic", "roster", "criteria", "transcript", "json_format"}),
    "json_repair": frozenset({"error", "json_format"}),
}


class ReportPrompts(StrictModel):
    peer_evaluation: str = Field(min_length=1)
    consensus_system: str = Field(min_length=1)
    consensus: str = Field(min_length=1)
    json_repair: str = Field(min_length=1)

    @model_validator(mode="after")
    def _placeholders(self) -> ReportPrompts:
        for name, allowed in REPORT_PLACEHOLDERS.items():
            _check_placeholders(getattr(self, name), allowed, f"reports.{name}")
        for name in ("peer_evaluation", "consensus", "json_repair"):
            if "json_format" not in template_fields(getattr(self, name)):
                raise ValueError(f"reports.{name} must include {{json_format}} so the model knows the expected JSON")
        if "transcript" not in template_fields(self.consensus):
            raise ValueError("reports.consensus must include {transcript}")
        return self


class BehaviourPrompts(StrictModel):
    """Text added to a personality's instructions when its ``behaviour`` switches a rule on."""

    agreement_requires_justification: str = (
        "Whenever you agree with another participant, say exactly why: which evidence or reasoning convinced you. "
        "Do not agree just to reach consensus."
    )


class PromptsFile(StrictModel):
    schema_version: Literal[1]
    system: str = Field(min_length=1)
    phases: dict[TurnKind, str]
    transcript: TranscriptPrompts = Field(default_factory=TranscriptPrompts)
    behaviour: BehaviourPrompts = Field(default_factory=BehaviourPrompts)
    reports: ReportPrompts

    @model_validator(mode="after")
    def _checks(self) -> PromptsFile:
        _check_placeholders(self.system, PARTICIPANT_PLACEHOLDERS, "system")
        missing = [k.value for k in TurnKind if k not in self.phases]
        if missing:
            raise ValueError(f"phases is missing template(s) for: {', '.join(missing)}")
        for kind, text in self.phases.items():
            if not text.strip():
                raise ValueError(f"phases.{kind.value} must not be empty")
            _check_placeholders(text, PHASE_PLACEHOLDERS, f"phases.{kind.value}")
        return self
