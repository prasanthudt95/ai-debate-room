"""Load, validate and query the JSON configuration in ``config/``.

All problems found across all four files are collected and raised together as a
single :class:`ConfigError`, so a user can fix everything in one pass.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.models.configuration import (
    KEYLESS_PROVIDER_TYPES,
    Capability,
    DebateSettings,
    Domain,
    DomainsFile,
    GenerationOverrides,
    GenerationSettings,
    ModelConfig,
    ModelsFile,
    ParticipantOverrides,
    PersonalitiesFile,
    Personality,
    PromptsFile,
    PromptTemplate,
    ProviderConfig,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "config"

CONFIG_FILES = {
    "models": "models.json",
    "domains": "domains.json",
    "personalities": "personalities.json",
    "debate_settings": "debate_settings.json",
    "prompts": "prompts.json",
}


@dataclass(frozen=True)
class ConfigProblem:
    file: str
    location: str
    message: str

    def __str__(self) -> str:
        where = f"{self.file}" + (f" -> {self.location}" if self.location else "")
        return f"{where}: {self.message}"


class ConfigError(Exception):
    """Raised when configuration is missing or invalid. Lists every problem found."""

    def __init__(self, problems: list[ConfigProblem]):
        self.problems = problems
        lines = "\n".join(f"  - {p}" for p in problems)
        super().__init__(f"Configuration is invalid ({len(problems)} problem(s)):\n{lines}")


T = TypeVar("T", bound=BaseModel)


def _format_location(loc: tuple[object, ...], raw: object) -> str:
    """Turn a Pydantic error location into a readable path, naming list items by id when possible."""
    parts: list[str] = []
    node = raw
    for item in loc:
        if isinstance(item, int) and isinstance(node, list) and 0 <= item < len(node):
            entry = node[item]
            label = entry.get("id") if isinstance(entry, dict) else None
            parts[-1:] = [f"{parts[-1] if parts else ''}[{label or item}]"]
            node = entry
        else:
            parts.append(str(item))
            node = node.get(item) if isinstance(node, dict) else None
    return ".".join(p for p in parts if p)


def _load_file(path: Path, schema: type[T], problems: list[ConfigProblem]) -> T | None:
    if not path.is_file():
        problems.append(ConfigProblem(path.name, "", f"file not found at {path}"))
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        problems.append(ConfigProblem(path.name, f"line {exc.lineno}", f"invalid JSON: {exc.msg}"))
        return None
    try:
        return schema.model_validate(raw)
    except ValidationError as exc:
        for err in exc.errors():
            message = err["msg"].removeprefix("Value error, ")
            problems.append(ConfigProblem(path.name, _format_location(err["loc"], raw), message))
        return None


@dataclass(frozen=True)
class AppConfig:
    models_file: ModelsFile
    domains_file: DomainsFile
    personalities_file: PersonalitiesFile
    debate_settings: DebateSettings
    prompts: PromptsFile
    config_dir: Path

    # ---- models ----------------------------------------------------------
    def enabled_models(self) -> list[ModelConfig]:
        return [m for m in self.models_file.models if m.enabled]

    def get_model(self, model_id: str, *, include_disabled: bool = False) -> ModelConfig:
        for model in self.models_file.models:
            if model.id == model_id:
                if not model.enabled and not include_disabled:
                    raise KeyError(f"model '{model_id}' is disabled in models.json")
                return model
        raise KeyError(f"model '{model_id}' is not defined in models.json")

    def provider_for(self, model: ModelConfig) -> ProviderConfig:
        return self.models_file.providers[model.provider]

    # ---- domains ---------------------------------------------------------
    def enabled_domains(self) -> list[Domain]:
        return [d for d in self.domains_file.domains if d.enabled]

    def get_domain(self, domain_id: str) -> Domain:
        for domain in self.domains_file.domains:
            if domain.id == domain_id:
                if not domain.enabled:
                    raise KeyError(f"domain '{domain_id}' is disabled in domains.json")
                return domain
        raise KeyError(f"domain '{domain_id}' is not defined in domains.json")

    def templates_for(self, domain_id: str) -> list[PromptTemplate]:
        return list(self.get_domain(domain_id).prompt_templates)

    # ---- personalities ---------------------------------------------------
    def enabled_personalities(self) -> list[Personality]:
        return [p for p in self.personalities_file.personalities if p.enabled]

    def get_personality(self, personality_id: str) -> Personality:
        for personality in self.enabled_personalities():
            if personality.id == personality_id:
                return personality
        raise KeyError(f"personality '{personality_id}' is not defined or is disabled")

    # ---- selection -------------------------------------------------------
    def validate_participants(self, model_ids: list[str]) -> list[ModelConfig]:
        """Check a selection of participant models; raises ValueError with a clear message."""
        expected = self.debate_settings.participants.count
        if len(model_ids) != expected:
            raise ValueError(f"exactly {expected} participants are required (got {len(model_ids)})")
        if not self.models_file.allow_duplicate_models and len(set(model_ids)) != len(model_ids):
            raise ValueError("each participant must use a different model (allow_duplicate_models is false)")
        try:
            return [self.get_model(mid) for mid in model_ids]
        except KeyError as exc:
            raise ValueError(exc.args[0]) from exc


def load_config(config_dir: str | Path | None = None) -> AppConfig:
    """Load and validate all configuration files. Raises :class:`ConfigError` listing every problem."""
    directory = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
    problems: list[ConfigProblem] = []

    models = _load_file(directory / CONFIG_FILES["models"], ModelsFile, problems)
    domains = _load_file(directory / CONFIG_FILES["domains"], DomainsFile, problems)
    personalities = _load_file(directory / CONFIG_FILES["personalities"], PersonalitiesFile, problems)
    settings = _load_file(directory / CONFIG_FILES["debate_settings"], DebateSettings, problems)
    prompts = _load_file(directory / CONFIG_FILES["prompts"], PromptsFile, problems)

    # Cross-file and "is the app usable" checks.
    if models is not None:
        enabled = [m for m in models.models if m.enabled]
        needed = 1 if models.allow_duplicate_models else 3
        if len(enabled) < needed:
            problems.append(
                ConfigProblem(
                    CONFIG_FILES["models"],
                    "models",
                    f"at least {needed} enabled model(s) are needed for a 3-way debate (found {len(enabled)})",
                )
            )
    if domains is not None and not any(d.enabled for d in domains.domains):
        problems.append(ConfigProblem(CONFIG_FILES["domains"], "domains", "no enabled domains"))

    if problems:
        error = ConfigError(problems)
        logger.error("%s", error)
        raise error

    assert models and domains and personalities and settings and prompts  # for type checkers
    config = AppConfig(models, domains, personalities, settings, prompts, directory)
    logger.info(
        "Loaded config from %s: %d enabled models, %d enabled domains, %d personalities",
        directory,
        len(config.enabled_models()),
        len(config.enabled_domains()),
        len(config.enabled_personalities()),
    )
    return config


def missing_api_keys(
    config: AppConfig, model_ids: list[str], env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Return ``{model_id: env_var}`` for selected models whose API key variable is unset or empty."""
    environment = os.environ if env is None else env
    missing: dict[str, str] = {}
    for model_id in model_ids:
        model = config.get_model(model_id, include_disabled=True)
        provider = config.provider_for(model)
        if provider.type in KEYLESS_PROVIDER_TYPES or not model.api_key_env:
            continue
        if not environment.get(model.api_key_env, "").strip():
            missing[model_id] = model.api_key_env
    return missing


def require_api_keys(config: AppConfig, model_ids: list[str], env: Mapping[str, str] | None = None) -> None:
    """Raise :class:`ConfigError` if any selected model is missing its API key."""
    missing = missing_api_keys(config, model_ids, env)
    if missing:
        raise ConfigError(
            [
                ConfigProblem(".env / environment", var, f"not set; needed by model '{model_id}'")
                for model_id, var in missing.items()
            ]
        )


def resolve_generation_settings(
    model: ModelConfig,
    debate_overrides: GenerationOverrides | None = None,
    participant: ParticipantOverrides | None = None,
) -> GenerationSettings:
    """Work out the temperature and token limits for one participant.

    Precedence (highest first): the participant's own choice, the debate-wide
    override, then the model's defaults. Every value is clamped to what the model
    allows, and each clamp is recorded in ``adjustments``.
    """
    debate_overrides = debate_overrides or GenerationOverrides()
    participant = participant or ParticipantOverrides()
    adjustments: list[str] = []

    def pick(name: str, default: float | int) -> float | int:
        for source in (participant, debate_overrides):
            value = getattr(source, name)
            if value is not None:
                return value
        return default

    def clamp(name: str, value: float | int, low: float | int, high: float | int) -> float | int:
        if value < low or value > high:
            clamped = min(max(value, low), high)
            adjustments.append(f"{name} {value} is outside {low}..{high} for '{model.id}'; using {clamped}")
            logger.warning("%s", adjustments[-1])
            return clamped
        return value

    limits = model.limits
    max_output = int(clamp("max_output_tokens", pick("max_output_tokens", limits.max_output_tokens), 1, limits.max_output_tokens_cap))
    max_input = int(clamp("max_input_tokens", pick("max_input_tokens", limits.max_input_tokens), 1, limits.context_window - max_output))

    temperature: float | None
    if model.supports(Capability.TEMPERATURE):
        temperature = float(clamp("temperature", pick("temperature", model.temperature.default), model.temperature.min, model.temperature.max))
    else:
        temperature = None
        if participant.temperature is not None or debate_overrides.temperature is not None:
            adjustments.append(f"'{model.id}' does not accept a temperature; the setting is ignored")

    return GenerationSettings(
        temperature=temperature,
        max_output_tokens=max_output,
        max_input_tokens=max_input,
        adjustments=adjustments,
    )
