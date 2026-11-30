"""Phase 3 tests: debate rounds, final positions, follow-ups and the chat limit.

All models are mock providers; no API keys or network are used.
"""

from __future__ import annotations

import asyncio

import pytest

from src.models.configuration import ParticipantOverrides, TurnKind
from src.models.schemas import EventType, MessageStatus
from src.orchestration.debate_engine import DebateEngine, DebateSetup, DebateSetupError
from src.providers.base import ProviderUnavailableError
from src.services.session_manager import SessionStatus, plan_debate
from tests.helpers import MockFleet, collect, numbered

MODELS = ["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"]
LABELS = {"gpt-4o-mini": "Alpha", "gpt-4o": "Beta", "gemini-2.5-flash": "Gamma"}
TOPIC = "Should organizations replace traditional network monitoring with AI-driven monitoring?"
ALL_KINDS = set(TurnKind)


def numbered_fleet(**options) -> MockFleet:
    return MockFleet(scripts={mid: numbered(label) for mid, label in LABELS.items()}, **options)


def setup_for(**kwargs) -> DebateSetup:
    """Debate-only setup: peer evaluation and consensus are covered in test_evaluation.py."""
    defaults = {"domain_id": "software_engineering", "model_ids": MODELS, "peer_evaluation": False, "final_consensus": False}
    return DebateSetup(**{**defaults, **kwargs})


def turns(session, kind: TurnKind):
    return [m for m in session.transcript if m.kind is kind]


def sent_text(provider, call: int) -> str:
    return "\n".join(m.content for m in provider.requests[call].messages)


@pytest.fixture
def fleet() -> MockFleet:
    return numbered_fleet()


@pytest.fixture
def engine(app_config, fleet) -> DebateEngine:
    return DebateEngine(app_config, provider_builder=fleet)


# =========================================================================== #
# Planning rounds around the chat limit
# =========================================================================== #


@pytest.mark.parametrize(
    ("rounds", "limit", "counted", "expected_rounds", "note_part"),
    [
        (3, None, ALL_KINDS, 3, None),
        (3, 5, ALL_KINDS, 3, "no turns will be left for follow-up"),
        (4, 5, ALL_KINDS, 3, "runs 3 round(s) instead of 4"),
        (3, 7, ALL_KINDS, 3, "2 turn(s) left for follow-up"),
        (3, 2, ALL_KINDS, 0, "runs 0 round(s) instead of 3"),
        (3, 3, {TurnKind.OPENING, TurnKind.REBUTTAL}, 2, "instead of 3"),
        (6, 2, {TurnKind.OPENING, TurnKind.FINAL_POSITION}, 6, None),  # rebuttals not counted
    ],
)
def test_plan_debate(rounds, limit, counted, expected_rounds, note_part):
    plan = plan_debate(rounds, limit, counted)
    assert plan.rounds == expected_rounds
    if note_part is None:
        assert plan.note is None
    else:
        assert note_part in plan.note


# =========================================================================== #
# Full debate
# =========================================================================== #


async def test_full_debate_runs_every_phase_in_order(engine):
    session = engine.start_debate(setup_for(), TOPIC)
    events = await collect(engine.run_debate(session))

    phases = [(e.type, e.phase) for e in events if e.type in (EventType.PHASE_STARTED, EventType.PHASE_COMPLETED)]
    assert phases == [
        (EventType.PHASE_STARTED, TurnKind.OPENING),
        (EventType.PHASE_COMPLETED, TurnKind.OPENING),
        (EventType.PHASE_STARTED, TurnKind.REBUTTAL),
        (EventType.PHASE_COMPLETED, TurnKind.REBUTTAL),
        (EventType.PHASE_STARTED, TurnKind.FINAL_POSITION),
        (EventType.PHASE_COMPLETED, TurnKind.FINAL_POSITION),
    ]
    assert len(turns(session, TurnKind.OPENING)) == 3
    rebuttals = turns(session, TurnKind.REBUTTAL)
    assert [(m.round, m.participant_index) for m in rebuttals] == [(r, i) for r in (1, 2, 3) for i in (0, 1, 2)]
    assert len(turns(session, TurnKind.FINAL_POSITION)) == 3
    assert session.status is SessionStatus.COMPLETED
    assert session.turn_counter.used == [5, 5, 5]
    assert len(session.transcript) == 1 + 3 + 9 + 3


async def test_rounds_are_sequential_and_see_the_latest_transcript(engine, fleet):
    session = engine.start_debate(setup_for(rounds=1), TOPIC)
    await collect(engine.run_debate(session))
    alpha_round1 = turns(session, TurnKind.REBUTTAL)[0].content
    # Beta's second request (its round-1 turn) includes Alpha's round-1 reply, labelled with Alpha's name.
    beta_round1 = sent_text(fleet.providers["gpt-4o"], 1)
    assert f"Model Alpha (Technical Analyst): {alpha_round1}" in beta_round1
    assert "Debate round 1 of 1" in beta_round1
    # Gamma, speaking last, sees both.
    gamma_round1 = sent_text(fleet.providers["gemini-2.5-flash"], 1)
    assert alpha_round1 in gamma_round1 and turns(session, TurnKind.REBUTTAL)[1].content in gamma_round1


async def test_final_positions_are_independent_and_cover_the_whole_debate(engine, fleet):
    session = engine.start_debate(setup_for(rounds=2), TOPIC)
    await collect(engine.run_debate(session))
    finals = {m.participant_index: m.content for m in turns(session, TurnKind.FINAL_POSITION)}
    last_rebuttal = turns(session, TurnKind.REBUTTAL)[-1].content
    for index, model_id in enumerate(MODELS):
        request = sent_text(fleet.providers[model_id], -1)
        assert "final position" in request and "What changed from your opening position" in request
        assert last_rebuttal in request
        assert not any(text in request for other, text in finals.items() if other != index)


async def test_final_position_keeps_own_opening_even_when_trimmed(app_config):
    long_fleet = MockFleet(
        scripts={mid: [f"{label} OPENING MARKER"] + [f"{label} rebuttal " + "detail " * 300] * 10 for mid, label in LABELS.items()}
    )
    engine = DebateEngine(app_config, provider_builder=long_fleet)
    tight = ParticipantOverrides(max_input_tokens=2500)
    session = engine.start_debate(setup_for(participant_overrides=[tight, tight, tight]), TOPIC)
    await collect(engine.run_debate(session))
    final_request = long_fleet.providers["gpt-4o-mini"].requests[-1]
    text = "\n".join(m.content for m in final_request.messages)
    assert "omitted to fit Model Alpha's input limit" in text  # trimming happened
    assert "Alpha OPENING MARKER" in text  # own opening kept
    assert "Beta OPENING MARKER" not in text  # others' openings may be dropped


# =========================================================================== #
# Chat limit
# =========================================================================== #


async def test_chat_limit_of_5_means_5_turns_per_model(engine):
    session = engine.start_debate(setup_for(rounds=4, turn_limit_enabled=True, max_turns_per_model=5), TOPIC)
    events = await collect(engine.run_debate(session))
    started = next(e for e in events if e.type is EventType.PHASE_STARTED and e.phase is TurnKind.REBUTTAL)
    assert "runs 3 round(s) instead of 4" in started.detail
    for index in range(3):
        assert len(session.messages_by(index)) == 5
    assert session.turn_counter.used == [5, 5, 5]
    assert not any(m.status is MessageStatus.SKIPPED for m in session.transcript)

    follow_up = await collect(engine.send_message(session, "Can you make it cheaper?"))
    skipped = [e for e in follow_up if e.type is EventType.TURN_SKIPPED]
    assert len(skipped) == 3 and "used all 5 turns" in skipped[0].detail
    assert session.turn_counter.used == [5, 5, 5]


async def test_spare_turns_go_to_follow_ups(engine):
    session = engine.start_debate(setup_for(rounds=1, turn_limit_enabled=True, max_turns_per_model=4), TOPIC)
    await collect(engine.run_debate(session))
    assert session.turn_counter.used == [3, 3, 3]
    first = await collect(engine.send_message(session, "Follow-up one"))
    assert sum(e.type is EventType.TURN_COMPLETED for e in first) == 3
    second = await collect(engine.send_message(session, "Follow-up two"))
    assert sum(e.type is EventType.TURN_SKIPPED for e in second) == 3


# =========================================================================== #
# Follow-ups
# =========================================================================== #


async def test_follow_up_goes_to_all_three_with_full_context(engine, fleet):
    session = engine.start_debate(setup_for(rounds=1), TOPIC)
    await collect(engine.run_debate(session))
    events = await collect(engine.send_message(session, "Can you make the solution more cost-effective?"))

    replies = turns(session, TurnKind.FOLLOW_UP)
    assert [m.participant_index for m in replies] == [0, 1, 2]
    assert sum(e.type is EventType.TURN_COMPLETED for e in events) == 3
    beta_request = sent_text(fleet.providers["gpt-4o"], -1)
    assert "User: Can you make the solution more cost-effective?" in beta_request
    assert replies[0].content in beta_request  # sees Alpha's answer to the follow-up
    assert TOPIC in beta_request  # still has the original topic
    assert session.status is SessionStatus.COMPLETED


async def test_follow_up_validation(engine):
    session = engine.start_debate(setup_for(rounds=1), TOPIC)
    with pytest.raises(DebateSetupError, match="enter a message"):
        await collect(engine.send_message(session, "  "))
    session.status = SessionStatus.RUNNING
    with pytest.raises(DebateSetupError, match="while the debate is running"):
        await collect(engine.send_message(session, "hello"))


# =========================================================================== #
# Failures, ordering guards, stopping
# =========================================================================== #


async def test_failure_mid_round_does_not_stop_the_debate(app_config):
    scripts = {mid: numbered(label) for mid, label in LABELS.items()}
    beta = numbered("Beta")
    scripts["gpt-4o"] = beta[:2] + [ProviderUnavailableError("outage")] + beta[2:]  # fails in round 2
    engine = DebateEngine(app_config, provider_builder=MockFleet(scripts=scripts))
    session = engine.start_debate(setup_for(), TOPIC)
    events = await collect(engine.run_debate(session))

    failed = [e for e in events if e.type is EventType.TURN_FAILED]
    assert [(e.participant_index, e.message.round) for e in failed] == [(1, 2)]
    assert session.status is SessionStatus.COMPLETED
    assert len(turns(session, TurnKind.FINAL_POSITION)) == 3
    assert session.turn_counter.used == [5, 4, 5]

    retry = await collect(engine.retry_turn(session, 1))
    assert retry[-1].type is EventType.TURN_COMPLETED and retry[-1].message.round == 2


async def test_rounds_end_early_when_nobody_can_answer(app_config):
    always_down = [ProviderUnavailableError("down")] * 50
    scripts = {mid: numbered(label, 3) + always_down for mid, label in LABELS.items()}
    engine = DebateEngine(app_config, provider_builder=MockFleet(scripts=scripts))
    session = engine.start_debate(setup_for(rounds=5), TOPIC)
    events = await collect(engine.run_debate(session))
    rebuttal_attempts = [e for e in events if e.phase is TurnKind.REBUTTAL and e.type is EventType.TURN_FAILED]
    assert len(rebuttal_attempts) == 3  # one failed round, then the engine stops trying


async def test_phases_must_run_in_order(engine):
    session = engine.start_debate(setup_for(), TOPIC)
    with pytest.raises(DebateSetupError, match="openings_done"):
        await collect(engine.run_rounds(session))
    with pytest.raises(DebateSetupError, match="rounds_done"):
        await collect(engine.run_final_positions(session))
    await collect(engine.run_openings(session))
    with pytest.raises(DebateSetupError, match="'created'"):
        await collect(engine.run_openings(session))


async def test_stopping_full_debate_cancels_running_requests(app_config):
    slow = {"delay": 5}
    fleet = numbered_fleet(gpt_4o_mini=slow, gpt_4o=slow, gemini_2_5_flash=slow)
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    gen = engine.run_debate(session)
    seen = []
    async for event in gen:
        seen.append(event)
        if sum(e.type is EventType.TURN_STARTED for e in seen) == 3:
            break
    await asyncio.wait_for(gen.aclose(), timeout=1)
    assert session.status is SessionStatus.STOPPED
    assert len(session.transcript) == 1  # nothing fabricated for the cancelled turns


async def test_stop_during_rounds_then_follow_up_still_works(engine):
    session = engine.start_debate(setup_for(rounds=3), TOPIC)
    gen = engine.run_debate(session)
    async for event in gen:
        if event.type is EventType.TURN_COMPLETED and event.phase is TurnKind.REBUTTAL:
            break  # stop after the first rebuttal
    await gen.aclose()
    assert session.status is SessionStatus.STOPPED
    assert len(turns(session, TurnKind.REBUTTAL)) == 1
    events = await collect(engine.send_message(session, "Summarise where you all stand."))
    assert sum(e.type is EventType.TURN_COMPLETED for e in events) == 3
