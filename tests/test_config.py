"""Tests for configuration loading and validation."""

from __future__ import annotations

import pytest

from src.config.config_loader import (
    ConfigError,
    load_config,
    missing_api_keys,
    require_api_keys,
    resolve_generation_settings,
)
from src.models.configuration import GenerationOverrides, ParticipantOverrides


def _problems(exc: pytest.ExceptionInfo[ConfigError]) -> str:
    return "\n".join(str(p) for p in exc.value.problems)


# ---- the shipped configuration --------------------------------------------


def test_shipped_config_is_valid(app_config):
    assert len(app_config.enabled_models()) >= 3
    assert len(app_config.enabled_domains()) == 9
    assert {p.id for p in app_config.enabled_personalities()} == {
        "technical_analyst",
        "critical_challenger",
        "creative_innovator",
    }
    assert app_config.debate_settings.rounds.default == 3


def test_every_domain_has_templates_and_custom_domain_exists(app_config):
    for domain in app_config.enabled_domains():
        assert app_config.templates_for(domain.id)
    custom = [d for d in app_config.enabled_domains() if d.is_custom]
    assert len(custom) == 1


def test_disabled_model_is_hidden(app_config):
    ids = [m.id for m in app_config.enabled_models()]
    assert "ollama-llama3.1-8b" not in ids
    with pytest.raises(KeyError, match="disabled"):
        app_config.get_model("ollama-llama3.1-8b")


def test_new_model_appears_without_code_changes(edit_config):
    def add_model(data):
        new = dict(data["models"][0], id="brand-new-model", display_name="Brand New")
        data["models"].append(new)

    config = load_config(edit_config("models.json", add_model))
    assert "brand-new-model" in [m.id for m in config.enabled_models()]


# ---- validation errors ------------------------------------------------------


def test_missing_required_field(edit_config):
    def drop(data):
        del data["models"][0]["provider_model_id"]

    with pytest.raises(ConfigError) as exc:
        load_config(edit_config("models.json", drop))
    text = _problems(exc)
    assert "models.json" in text and "gpt-4o-mini" in text and "provider_model_id" in text


def test_duplicate_model_ids(edit_config):
    def dup(data):
        data["models"].append(dict(data["models"][0]))

    with pytest.raises(ConfigError, match="duplicate model ids: gpt-4o-mini"):
        load_config(edit_config("models.json", dup))


def test_invalid_provider_type(edit_config):
    def bad(data):
        data["providers"]["openai"]["type"] = "not_a_provider"

    with pytest.raises(ConfigError) as exc:
        load_config(edit_config("models.json", bad))
    assert "providers.openai.type" in _problems(exc)


def test_model_referencing_unknown_provider(edit_config):
    def bad(data):
        data["models"][0]["provider"] = "nowhere"

    with pytest.raises(ConfigError, match="unknown provider 'nowhere'"):
        load_config(edit_config("models.json", bad))


def test_api_key_never_stored_in_config(edit_config):
    def leak(data):
        data["models"][0]["api_key"] = "sk-secret"

    with pytest.raises(ConfigError) as exc:
        load_config(edit_config("models.json", leak))
    assert "api_key" in _problems(exc)


def test_output_limit_above_model_cap(edit_config):
    def bad(data):
        data["models"][0]["limits"]["max_output_tokens"] = 999_999

    with pytest.raises(ConfigError, match="exceeds max_output_tokens_cap"):
        load_config(edit_config("models.json", bad))


def test_input_plus_output_above_context_window(edit_config):
    def bad(data):
        data["models"][0]["limits"]["max_input_tokens"] = 128_000

    with pytest.raises(ConfigError, match="exceeds context_window"):
        load_config(edit_config("models.json", bad))


def test_temperature_default_outside_range(edit_config):
    def bad(data):
        data["models"][0]["temperature"] = {"default": 1.5, "min": 0.0, "max": 1.0}

    with pytest.raises(ConfigError, match="min <= default <= max"):
        load_config(edit_config("models.json", bad))


def test_turn_limit_outside_range(edit_config):
    def bad(data):
        data["turn_limit"]["max_turns_per_model"] = 50

    with pytest.raises(ConfigError, match="max_turns_per_model must be between 2 and 30"):
        load_config(edit_config("debate_settings.json", bad))


def test_duplicate_domain_ids(edit_config):
    with pytest.raises(ConfigError, match="duplicate domain ids: general"):
        load_config(edit_config("domains.json", lambda d: d["domains"].append(dict(d["domains"][0]))))


def test_duplicate_template_ids(edit_config):
    def dup(data):
        data["domains"][1]["prompt_templates"].append(data["domains"][1]["prompt_templates"][0])

    with pytest.raises(ConfigError, match=r"domains\[ai_ml\].*duplicate template ids"):
        load_config(edit_config("domains.json", dup))


def test_default_personality_must_exist(edit_config):
    def bad(data):
        data["default_assignment"][2] = "ghost"

    with pytest.raises(ConfigError, match="ghost"):
        load_config(edit_config("personalities.json", bad))


def test_invalid_json_and_missing_file_reported_together(config_dir):
    (config_dir / "domains.json").write_text("{ not json", encoding="utf-8")
    (config_dir / "personalities.json").unlink()
    with pytest.raises(ConfigError) as exc:
        load_config(config_dir)
    text = _problems(exc)
    assert "domains.json" in text and "invalid JSON" in text
    assert "personalities.json" in text and "file not found" in text


def test_too_few_enabled_models(edit_config):
    def disable(data):
        for model in data["models"][1:]:
            model["enabled"] = False

    with pytest.raises(ConfigError, match="at least 3 enabled model"):
        load_config(edit_config("models.json", disable))


# ---- API keys -----------------------------------------------------------------


def test_missing_api_keys_only_for_selected_models(app_config):
    env = {"OPENAI_API_KEY": "sk-test"}
    assert missing_api_keys(app_config, ["gpt-4o-mini", "gpt-4o"], env) == {}
    assert missing_api_keys(app_config, ["gpt-4o-mini", "gemini-2.5-flash"], env) == {
        "gemini-2.5-flash": "GEMINI_API_KEY"
    }


def test_keyless_provider_needs_no_key(app_config):
    assert missing_api_keys(app_config, ["ollama-llama3.1-8b"], {}) == {}


def test_require_api_keys_raises_clear_error(app_config):
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        require_api_keys(app_config, ["gemini-2.5-flash"], {"GEMINI_API_KEY": "  "})


# ---- participant selection ----------------------------------------------------


def test_validate_participants(app_config):
    models = app_config.validate_participants(["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"])
    assert [m.id for m in models] == ["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"]
    with pytest.raises(ValueError, match="different model"):
        app_config.validate_participants(["gpt-4o", "gpt-4o", "gemini-2.5-flash"])
    with pytest.raises(ValueError, match="exactly 3"):
        app_config.validate_participants(["gpt-4o"])
    with pytest.raises(ValueError, match="disabled"):
        app_config.validate_participants(["gpt-4o", "gpt-4o-mini", "ollama-llama3.1-8b"])


def test_duplicates_allowed_when_enabled(edit_config):
    config = load_config(edit_config("models.json", lambda d: d.update(allow_duplicate_models=True)))
    assert len(config.validate_participants(["gpt-4o", "gpt-4o", "gpt-4o"])) == 3


# ---- per-model generation settings ----------------------------------------------


def test_model_defaults_used_when_nothing_overridden(app_config):
    model = app_config.get_model("gpt-4o-mini")
    settings = resolve_generation_settings(model)
    assert (settings.temperature, settings.max_output_tokens, settings.max_input_tokens) == (0.7, 800, 16000)
    assert settings.adjustments == []


def test_participant_beats_debate_override_beats_model_default(app_config):
    model = app_config.get_model("gpt-4o-mini")
    debate = GenerationOverrides(temperature=0.2, max_output_tokens=500)
    settings = resolve_generation_settings(model, debate, ParticipantOverrides(temperature=1.1))
    assert settings.temperature == 1.1  # participant
    assert settings.max_output_tokens == 500  # debate override
    assert settings.max_input_tokens == 16000  # model default


def test_out_of_range_values_are_clamped_and_reported(app_config):
    model = app_config.get_model("gpt-4o-mini")
    settings = resolve_generation_settings(
        model, participant=ParticipantOverrides(max_output_tokens=100_000, max_input_tokens=500_000)
    )
    assert settings.max_output_tokens == 16384
    assert settings.max_input_tokens == 128000 - 16384
    assert len(settings.adjustments) == 2


def test_temperature_dropped_for_models_without_it(edit_config):
    def no_temp(data):
        data["models"][0]["capabilities"] = ["streaming"]

    config = load_config(edit_config("models.json", no_temp))
    settings = resolve_generation_settings(
        config.get_model("gpt-4o-mini"), participant=ParticipantOverrides(temperature=0.3)
    )
    assert settings.temperature is None
    assert "does not accept a temperature" in settings.adjustments[0]
