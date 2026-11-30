"""Phase 6 tests: call records, cost estimates, budgets, error handling and metrics."""

from __future__ import annotations

import pytest

from src.models.configuration import ParticipantOverrides, Pricing, ReportPhase, TurnKind
from src.models.schemas import EventType, MessageStatus, TokenUsage
from src.orchestration.debate_engine import DebateEngine, DebateSetup
from src.providers.base import AuthenticationError, ProviderUnavailableError
from src.services.metrics import compute_metrics, estimate_cost, format_cost, summarize_sessions
from tests.helpers import PARTICIPANT_NAMES, MockFleet, collect, smart_script

MODELS = ["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"]
TOPIC = "Should organizations replace traditional network monitoring with AI-driven monitoring?"
ALPHA, BETA, GAMMA = PARTICIPANT_NAMES
SCORES = {ALPHA: 6, BETA: 7, GAMMA: 9}


def smart_fleet(**options) -> MockFleet:
    return MockFleet(
        scripts={
            "gpt-4o-mini": smart_script("Alpha", ALPHA, SCORES),
            "gpt-4o": smart_script("Beta", BETA, SCORES),
            "gemini-2.5-flash": smart_script("Gamma", GAMMA, SCORES),
        },
        **options,
    )


def setup_for(**kwargs) -> DebateSetup:
    return DebateSetup(**{"domain_id": "telecom_networking", "model_ids": MODELS, "rounds": 1, **kwargs})


def test_estimate_cost():
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=500_000, estimated=False)
    assert estimate_cost(Pricing(input_per_1m_usd=2.5, output_per_1m_usd=10), usage) == pytest.approx(7.5)
    assert estimate_cost(None, usage) is None
    assert estimate_cost(Pricing(input_per_1m_usd=1, output_per_1m_usd=1), None) is None
    assert format_cost(0.00123) == "$0.0012" and format_cost(3.456) == "$3.46" and format_cost(None) == "n/a"


async def test_every_call_is_recorded_with_cost(app_config):
    engine = DebateEngine(app_config, provider_builder=smart_fleet())
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_debate(session))

    # 3 openings + 3 rebuttals + 3 final positions + 3 evaluations + 1 consensus report
    assert len(session.calls) == 13 and all(c.ok for c in session.calls)
    assert session.total_tokens == sum(c.usage.total_tokens for c in session.calls)
    for call in session.calls:
        model = app_config.get_model(call.model_id)
        assert call.cost_usd == pytest.approx(estimate_cost(model.pricing, call.usage))
    assert session.total_cost_usd == pytest.approx(sum(c.cost_usd for c in session.calls))

    metrics = compute_metrics(session)
    assert [p.calls for p in metrics.participants] == [5, 4, 4]  # Alpha also writes the consensus report
    assert [ph.phase for ph in metrics.phases] == [
        TurnKind.OPENING, TurnKind.REBUTTAL, TurnKind.FINAL_POSITION, ReportPhase.PEER_EVALUATION, ReportPhase.CONSENSUS,
    ]
    assert sum(ph.input_tokens + ph.output_tokens for ph in metrics.phases) == metrics.total_tokens
    assert metrics.cost_complete and metrics.tokens_estimated  # mock tokens are counted locally
    data = metrics.to_dict()
    assert data["totals"]["calls"] == 13 and data["totals"]["estimated_cost_usd"] > 0
    assert summarize_sessions([session])["by_model"]["gpt-4o"]["calls"] == 4


async def test_retries_and_first_token_time_are_measured(app_config):
    fleet = MockFleet(
        scripts={"gpt-4o": [ProviderUnavailableError("blip"), ProviderUnavailableError("blip"), "Third time lucky."]},
        gpt_4o={"max_retries": 2},
    )
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_openings(session))
    beta = next(c for c in session.calls if c.participant_index == 1)
    assert beta.ok and beta.attempts == 3
    assert all(c.first_token_ms is not None for c in session.calls)  # streaming is on by default
    assert compute_metrics(session).retries == 2


async def test_failure_after_retries_says_how_many_attempts(app_config):
    fleet = MockFleet(scripts={"gpt-4o": [ProviderUnavailableError("down")] * 3}, gpt_4o={"max_retries": 2})
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_openings(session))
    error = next(m for m in session.transcript if m.status is MessageStatus.ERROR)
    assert "gave up after 3 attempts" in error.content
    failed = next(c for c in session.calls if not c.ok)
    assert failed.attempts == 3 and failed.error_type == "ProviderUnavailableError" and failed.usage is None
    assert compute_metrics(session).errors == {"ProviderUnavailableError": 1}


async def test_unexpected_error_in_one_model_does_not_stop_the_others(app_config):
    fleet = MockFleet(scripts={"gpt-4o": [RuntimeError("bug in an adapter")]})
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    events = await collect(engine.run_openings(session))
    assert sorted(e.participant_index for e in events if e.type is EventType.TURN_COMPLETED) == [0, 2]
    error = next(m for m in session.transcript if m.status is MessageStatus.ERROR)
    assert error.error_type == "RuntimeError" and "unexpected" in error.content
    assert "bug in an adapter" not in error.content  # internals go to the log, not the chat
    assert 1 in session.failed_turns  # and it can be retried


async def test_authentication_error_is_not_retried(app_config):
    fleet = MockFleet(scripts={"gpt-4o": [AuthenticationError("401")]}, gpt_4o={"max_retries": 3})
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_openings(session))
    assert len(fleet.providers["gpt-4o"].requests) == 1
    assert next(c for c in session.calls if not c.ok).attempts == 1


async def test_cost_limit_stops_new_calls(app_config):
    engine = DebateEngine(app_config, provider_builder=smart_fleet())
    session = engine.start_debate(setup_for(rounds=2, max_cost_usd=0.000001), TOPIC)
    events = await collect(engine.run_debate(session))

    # The three openings start together, before any cost is known; after that nothing new starts.
    assert len(session.calls) == 3
    skipped = [e for e in events if e.type is EventType.TURN_SKIPPED]
    assert skipped and all("estimated cost limit of $0.00" in (e.detail or "") for e in skipped)
    assert session.evaluation is not None and len(session.evaluation.failures) == 3
    consensus = session.transcript[-1]
    assert consensus.kind is ReportPhase.CONSENSUS and consensus.status is MessageStatus.SKIPPED
    assert compute_metrics(session).cost_budget_used == 1.0


async def test_token_budget_stops_new_calls(app_config):
    engine = DebateEngine(app_config, provider_builder=smart_fleet())
    session = engine.start_debate(setup_for(peer_evaluation=False, final_consensus=False), TOPIC)
    session.max_total_tokens = 1
    await collect(engine.run_debate(session))
    assert len(session.calls) == 3
    notes = [m.content for m in session.transcript if m.status is MessageStatus.SKIPPED]
    assert notes and all("token budget of 1 tokens" in n for n in notes)


async def test_cost_limit_from_settings(app_config, edit_config):
    from src.config.config_loader import load_config

    path = edit_config(
        "debate_settings.json", lambda d: d["reliability"].update(max_estimated_cost_usd_per_debate=1.25)
    )
    engine = DebateEngine(load_config(path), provider_builder=smart_fleet())
    assert engine.start_debate(setup_for(), TOPIC).max_cost_usd == 1.25
    assert engine.start_debate(setup_for(max_cost_usd=0.5), TOPIC).max_cost_usd == 0.5


async def test_truncated_reply_is_flagged(app_config):
    long_reply = "word " * 400  # about 500 tokens
    fleet = MockFleet(scripts={"gpt-4o": [long_reply]})
    engine = DebateEngine(app_config, provider_builder=fleet)
    overrides = [ParticipantOverrides(), ParticipantOverrides(max_output_tokens=50), ParticipantOverrides()]
    session = engine.start_debate(setup_for(participant_overrides=overrides), TOPIC)
    await collect(engine.run_openings(session))
    beta = next(m for m in session.transcript if m.participant_index == 1)
    assert beta.truncated and len(beta.content) == 200
    assert not any(m.truncated for m in session.transcript if m.participant_index != 1)
    assert compute_metrics(session).truncated == 1


def test_models_without_pricing_make_the_total_a_lower_bound(app_config, edit_config):
    from src.config.config_loader import load_config

    def drop_price(data):
        for model in data["models"]:
            if model["id"] == "gpt-4o":
                model.pop("pricing", None)

    config = load_config(edit_config("models.json", drop_price))
    engine = DebateEngine(config, provider_builder=smart_fleet())
    session = engine.start_debate(setup_for(), TOPIC)
    session.record_call(session.participants[1], TurnKind.OPENING, ok=True,
                        usage=TokenUsage(input_tokens=10, output_tokens=10, estimated=False))
    metrics = compute_metrics(session)
    assert not metrics.cost_complete and metrics.participants[1].cost_usd is None
