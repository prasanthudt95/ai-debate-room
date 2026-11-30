"""Sidebar: domain, prompt template, the three participants, debate settings and API status.

Everything is built from the loaded configuration, so new models, domains and
personalities appear here without code changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import streamlit as st

from src.config.config_loader import AppConfig, missing_api_keys
from src.models.configuration import (
    KEYLESS_PROVIDER_TYPES,
    CustomDomainInput,
    ModelConfig,
    ParticipantOverrides,
)


@dataclass
class SidebarChoices:
    setup: dict[str, Any]
    models: list[ModelConfig]
    personality_names: list[str]
    demo: bool
    problems: list[str] = field(default_factory=list)


def _model_label(config: AppConfig, model: ModelConfig) -> str:
    return f"{model.avatar.emoji + ' ' if model.avatar else ''}{model.display_name}"


def _any_key_present(config: AppConfig) -> bool:
    return not all(
        missing_api_keys(config, [m.id]) for m in config.enabled_models()
        if config.provider_for(m).type not in KEYLESS_PROVIDER_TYPES
    )


def render_sidebar(config: AppConfig) -> SidebarChoices:
    settings = config.debate_settings
    problems: list[str] = []

    with st.sidebar:
        st.markdown(f"### 💬 {settings.room_name}")
        demo = st.toggle(
            "Demo mode (no API calls)",
            value=not _any_key_present(config),
            key="demo_mode",
            help="Uses canned, clearly labelled replies so you can try the interface without API keys.",
        )
        st.caption("Settings below apply when you start the next debate.")

        # ---- Domain and template ------------------------------------------
        st.markdown("#### Discussion")
        domains = config.enabled_domains()
        domain = st.selectbox("Domain", domains, format_func=lambda d: d.display_name, key="domain")
        st.caption(domain.description)
        template = st.selectbox(
            "Debate prompt",
            domain.prompt_templates,
            format_func=lambda t: t.name,
            key=f"template-{domain.id}",
            help=None,
        )
        if template.description:
            st.caption(template.description)

        custom = None
        if domain.is_custom:
            name = st.text_input("Custom domain name", key="custom_name", placeholder="e.g. Logistics")
            instructions = st.text_area(
                "Custom instructions", key="custom_instructions", placeholder="What should the debaters focus on?"
            )
            criteria_text = st.text_area(
                "Custom evaluation criteria (one per line)", key="custom_criteria", height=80
            )
            if name.strip() and instructions.strip():
                custom = CustomDomainInput(
                    name=name.strip(),
                    instructions=instructions.strip(),
                    evaluation_criteria=[c.strip() for c in criteria_text.splitlines() if c.strip()],
                )
            else:
                problems.append("Enter a name and instructions for the custom domain.")

        # ---- Participants -----------------------------------------------------
        st.markdown("#### Participants")
        models = config.enabled_models()
        personalities = config.enabled_personalities()
        default_personalities = config.personalities_file.default_assignment
        same_for_all = st.toggle("Same temperature and output limit for all", key="same_for_all")
        if same_for_all:
            shared_temp = st.slider("Temperature (all)", 0.0, 2.0, 0.7, 0.05, key="shared_temp")
            shared_out = st.number_input("Max output tokens (all)", 50, 32000, 800, 50, key="shared_out")

        chosen: list[ModelConfig] = []
        personality_ids: list[str] = []
        overrides: list[ParticipantOverrides] = []
        for i, display_name in enumerate(settings.participants.display_names):
            model = st.selectbox(
                display_name,
                models,
                index=min(i, len(models) - 1),
                format_func=lambda m: _model_label(config, m),
                key=f"model-{i}",
            )
            provider = config.provider_for(model)
            st.markdown(
                f"<div class='model-id'>{provider.type.value} · <code>{model.provider_model_id}</code></div>",
                unsafe_allow_html=True,
            )
            default_p = next((p for p in personalities if p.id == default_personalities[i]), personalities[0])
            personality = st.selectbox(
                "Personality",
                personalities,
                index=personalities.index(default_p),
                format_func=lambda p: p.name,
                key=f"personality-{i}",
                label_visibility="collapsed",
            )
            with st.expander(f"{display_name} limits", expanded=False):
                t = model.temperature
                temperature = st.slider(
                    "Temperature", t.min, t.max, t.default, 0.05, key=f"temp-{i}-{model.id}",
                    disabled=same_for_all,
                )
                max_out = st.number_input(
                    "Max output tokens", 1, model.limits.max_output_tokens_cap, model.limits.max_output_tokens, 50,
                    key=f"out-{i}-{model.id}", disabled=same_for_all,
                )
                max_in = st.number_input(
                    "Max input tokens", 500, model.limits.context_window, model.limits.max_input_tokens, 500,
                    key=f"in-{i}-{model.id}",
                    help="How much of the conversation this model is sent each turn; older messages are dropped first.",
                )
            chosen.append(model)
            personality_ids.append(personality.id)
            overrides.append(
                ParticipantOverrides(
                    temperature=shared_temp if same_for_all else temperature,
                    max_output_tokens=int(shared_out if same_for_all else max_out),
                    max_input_tokens=int(max_in),
                )
            )

        if not config.models_file.allow_duplicate_models and len({m.id for m in chosen}) < len(chosen):
            problems.append("Each participant must use a different model.")

        # ---- Debate settings -------------------------------------------------
        st.markdown("#### Debate")
        rounds = st.slider("Debate rounds", settings.rounds.min, settings.rounds.max, settings.rounds.default, key="rounds")
        limit_cfg = settings.turn_limit
        limit_on = st.toggle("Chat limit", value=limit_cfg.enabled, key="limit_on",
                             help="Maximum number of times each model may speak in this debate, follow-ups included.")
        limit = None
        if limit_on:
            limit = int(st.number_input("Turns per model", limit_cfg.min, limit_cfg.max, limit_cfg.max_turns_per_model, key="limit"))
            planned = max(0, min(rounds, limit - 2))
            if planned < rounds:
                st.caption(f"With {limit} turns, the debate runs {planned} round(s) plus opening and final position.")
            else:
                st.caption(f"{limit - 2 - rounds} turn(s) per model left for follow-ups.")
        default_cost = settings.reliability.max_estimated_cost_usd_per_debate
        cost_on = st.toggle(
            "Cost limit", value=default_cost is not None, key="cost_on",
            help="Stop starting new model calls once the estimated cost (from models.json prices) reaches this amount.",
        )
        max_cost = None
        if cost_on:
            max_cost = float(st.number_input("Max estimated cost (USD)", 0.01, 1000.0, default_cost or 0.50, 0.05,
                                             format="%.2f", key="max_cost"))
        st.caption(f"Token budget per debate: {settings.reliability.max_total_tokens_per_debate:,}")
        streaming = st.toggle("Stream replies", value=settings.streaming.enabled, key="streaming")
        peer = st.toggle("Peer evaluation", value=settings.phases.peer_evaluation, key="peer")
        consensus = st.toggle("Final consensus", value=settings.phases.final_consensus, key="consensus")
        synthesis = settings.phases.synthesis_participant
        if consensus:
            synthesis = st.selectbox(
                "Report written by",
                [0, 1, 2],
                index=settings.phases.synthesis_participant,
                format_func=lambda i: f"{settings.participants.display_names[i]} ({chosen[i].display_name})",
                key="synthesis",
            )

        # ---- API status ------------------------------------------------------
        st.markdown("#### API connection")
        if demo:
            st.markdown("<div class='api-row'>🧪 Demo mode: no API calls are made.</div>", unsafe_allow_html=True)
        else:
            missing = missing_api_keys(config, [m.id for m in chosen], os.environ)
            for model in chosen:
                provider = config.provider_for(model)
                if provider.type in KEYLESS_PROVIDER_TYPES:
                    status = f"🏠 local at {provider.base_url}"
                elif model.id in missing:
                    status = f"⚠️ {missing[model.id]} not set"
                    problems.append(f"Set {missing[model.id]} in .env for {model.display_name}, or turn on demo mode.")
                else:
                    status = "✅ key found"
                st.markdown(f"<div class='api-row'><b>{model.display_name}</b>: {status}</div>", unsafe_allow_html=True)

    setup = {
        "domain_id": domain.id,
        "template_id": template.id,
        "custom_domain": custom,
        "model_ids": [m.id for m in chosen],
        "personality_ids": personality_ids,
        "participant_overrides": overrides,
        "rounds": rounds,
        "turn_limit_enabled": limit_on,
        "max_turns_per_model": limit,
        "stream": streaming,
        "peer_evaluation": peer,
        "final_consensus": consensus,
        "synthesis_participant": synthesis,
        "max_cost_usd": max_cost,
    }
    names = [p.name for pid in personality_ids for p in personalities if p.id == pid]
    return SidebarChoices(setup=setup, models=chosen, personality_names=names, demo=demo, problems=problems)
