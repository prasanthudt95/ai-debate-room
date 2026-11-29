"""Tests for debate setup, the shared transcript, sessions and concurrent opening arguments.

Every model is a mock provider, so these tests need no API keys or network.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.config.config_loader import ConfigError, load_config
from src.models.configuration import CustomDomainInput, ParticipantOverrides, ProviderConfig, ProviderType, TurnKind
from src.models.schemas import DebateMessage, EventType, MessageStatus, Role, SpeakerType
from src.orchestration.debate_engine import DebateEngine, DebateSetup, DebateSetupError
from src.providers.base import AuthenticationError, ProviderUnavailableError
from src.providers.mock_provider import MockProvider
from src.services.session_manager import SessionManager, SessionStatus, TurnCounter
from tests.conftest import no_sleep

MODELS = ["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"]
TOPIC = "Should organizations replace traditional network monitoring with AI-driven monitoring?"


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


def setup_for(**kwargs: Any) -> DebateSetup:
    return DebateSetup(**{"domain_id": "telecom_networking", "model_ids": MODELS, **kwargs})


async def collect(gen) -> list:
    return [event async for event in gen]


@pytest.fixture
def fleet() -> MockFleet:
    return MockFleet()


@pytest.fixture
def engine(app_config, fleet) -> DebateEngine:
    return DebateEngine(app_config, provider_builder=fleet)


# =========================================================================== #
# Initialisation
# =========================================================================== #


def test_start_debate_initialises_session(engine, app_config):
    session = engine.start_debate(setup_for(), TOPIC)

    assert [p.display_name for p in session.participants] == ["Model Alpha", "Model Beta", "Model Gamma"]
    assert [p.personality.id for p in session.participants] == app_config.personalities_file.default_assignment
    assert [p.model.id for p in session.participants] == MODELS
    assert session.template_id == "architecture_review"  # first template of the domain
    assert session.context.domain_name == "Telecom and Networking"
    assert session.rounds == 3 and session.status is SessionStatus.CREATED
    assert len(session.transcript) == 1
    topic = session.transcript[0]
    assert topic.speaker is SpeakerType.USER and topic.content == TOPIC
    assert engine.sessions.active is session
    assert len(session.id) == 32


def test_per_participant_settings_and_personalities(engine):
    setup = setup_for(
        personality_ids=["creative_innovator", "technical_analyst", "critical_challenger"],
        participant_overrides=[
            ParticipantOverrides(temperature=0.1, max_output_tokens=300),
            ParticipantOverrides(),
            ParticipantOverrides(max_input_tokens=5000),
        ],
    )
    session = engine.start_debate(setup, TOPIC)
    alpha, beta, gamma = session.participants
    assert alpha.personality.id == "creative_innovator"
    assert (alpha.settings.temperature, alpha.settings.max_output_tokens) == (0.1, 300)
    assert (beta.settings.temperature, beta.settings.max_output_tokens) == (0.7, 1000)  # gpt-4o defaults
    assert gamma.settings.max_input_tokens == 5000


@pytest.mark.parametrize(
    ("change", "topic", "message"),
    [
        ({}, "   ", "enter a topic"),
        ({"domain_id": "nope"}, TOPIC, "not defined"),
        ({"template_id": "nope"}, TOPIC, "template 'nope' not found"),
        ({"domain_id": "custom"}, TOPIC, "custom domain"),
        ({"model_ids": ["gpt-4o", "gpt-4o", "gpt-4o-mini"]}, TOPIC, "different model"),
        ({"model_ids": ["gpt-4o", "gpt-4o-mini"]}, TOPIC, "exactly 3"),
        ({"rounds": 99}, TOPIC, "rounds must be between"),
        ({"turn_limit_enabled": True, "max_turns_per_model": 1}, TOPIC, "chat limit must be between"),
        ({"personality_ids": ["technical_analyst"]}, TOPIC, "exactly 3 personalities"),
        ({"personality_ids": ["technical_analyst", "ghost", "creative_innovator"]}, TOPIC, "ghost"),
    ],
)
def test_invalid_setup_is_rejected(engine, change, topic, message):
    with pytest.raises(DebateSetupError, match=message):
        engine.start_debate(setup_for(**change), topic)


def test_custom_domain_needs_no_config_change(engine, fleet):
    custom = CustomDomainInput(
        name="Logistics", instructions="Think about fleet utilisation and delivery windows.", evaluation_criteria=["Cost"]
    )
    session = engine.start_debate(setup_for(domain_id="custom", custom_domain=custom), "Own trucks or contract out?")
    assert session.context.domain_name == "Logistics"
    assert session.context.evaluation_criteria == ["Cost"]
    system = engine.prompts.system_prompt(session.participants[0], session.participants, session.context)
    assert "Logistics" in system and "fleet utilisation" in system


def test_missing_api_key_reported_at_start(app_config, monkeypatch):
    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    engine = DebateEngine(app_config)  # real provider factory
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        engine.start_debate(setup_for(), TOPIC)


# =========================================================================== #
# Opening arguments
# =========================================================================== #


async def test_openings_complete_and_stream(engine, fleet):
    session = engine.start_debate(setup_for(), TOPIC)
    events = await collect(engine.run_openings(session))

    assert events[0].type is EventType.PHASE_STARTED and events[-1].type is EventType.PHASE_COMPLETED
    for index in range(3):
        mine = [e.type for e in events if e.participant_index == index]
        assert mine[0] is EventType.TURN_STARTED and mine[-1] is EventType.TURN_COMPLETED
        assert EventType.TOKEN in mine
        streamed = "".join(e.delta for e in events if e.participant_index == index)
        assert streamed == session.messages_by(index)[0].content

    openings = [m for m in session.transcript if m.kind is TurnKind.OPENING]
    assert len(openings) == 3 and all(m.status is MessageStatus.OK for m in openings)
    assert all(m.usage and m.latency_ms is not None for m in openings)
    assert session.status is SessionStatus.OPENINGS_DONE
    assert session.turn_counter.used == [1, 1, 1]


async def test_openings_run_concurrently(app_config):
    gate = asyncio.Barrier(3)  # deadlocks unless all three requests are in flight at once
    opts = {"gate": gate}
    fleet = MockFleet(gpt_4o_mini=opts, gpt_4o=opts, gemini_2_5_flash=opts)
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    events = await asyncio.wait_for(collect(engine.run_openings(session)), timeout=2)
    assert sum(e.type is EventType.TURN_COMPLETED for e in events) == 3


async def test_openings_are_independent(engine, fleet):
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_openings(session))
    for model_id, provider in fleet.providers.items():
        sent = "\n".join(m.content for m in provider.requests[0].messages)
        assert TOPIC in sent
        others = [p.default_reply for mid, p in fleet.providers.items() if mid != model_id]
        assert not any(reply in sent for reply in others)


async def test_replies_appear_in_completion_order(app_config):
    fleet = MockFleet(
        gpt_4o_mini={"delay": 0.06}, gpt_4o={"delay": 0.0}, gemini_2_5_flash={"delay": 0.03}
    )
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_openings(session))
    order = [m.participant_index for m in session.transcript if m.kind is TurnKind.OPENING]
    assert order == [1, 2, 0]


async def test_non_streaming_mode(engine):
    session = engine.start_debate(setup_for(stream=False), TOPIC)
    events = await collect(engine.run_openings(session))
    assert not any(e.type is EventType.TOKEN for e in events)
    assert sum(e.type is EventType.TURN_COMPLETED for e in events) == 3


async def test_one_failure_does_not_stop_the_others(app_config):
    fleet = MockFleet(scripts={"gpt-4o": [AuthenticationError("bad key")]})
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    events = await collect(engine.run_openings(session))

    failed = [e for e in events if e.type is EventType.TURN_FAILED]
    assert len(failed) == 1 and failed[0].participant_index == 1
    error_message = failed[0].message
    assert error_message.status is MessageStatus.ERROR
    assert error_message.error_type == "AuthenticationError"
    assert "API key" in error_message.content  # a clear notice, not invented model text
    assert sum(e.type is EventType.TURN_COMPLETED for e in events) == 2
    assert 1 in session.failed_turns
    assert session.turn_counter.used == [1, 0, 1]  # failed turns do not use up the chat limit


async def test_retry_failed_participant(app_config):
    fleet = MockFleet(scripts={"gpt-4o": [ProviderUnavailableError("down"), "Recovered opening."]})
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_openings(session))

    events = await collect(engine.retry_turn(session, 1))
    assert events[-1].type is EventType.TURN_COMPLETED
    assert session.messages_by(1)[0].content == "Recovered opening."
    first, retry = fleet.providers["gpt-4o"].requests
    assert first.messages == retry.messages  # same independent context as the first try
    assert 1 not in session.failed_turns

    with pytest.raises(DebateSetupError, match="no failed turn"):
        await collect(engine.retry_turn(session, 1))


async def test_chat_limit_skips_turns(engine):
    session = engine.start_debate(setup_for(turn_limit_enabled=True, max_turns_per_model=2), TOPIC)
    session.turn_counter.used[0] = 2  # Alpha has already used its allowance
    events = await collect(engine.run_openings(session))
    skipped = [e for e in events if e.type is EventType.TURN_SKIPPED]
    assert [e.participant_index for e in skipped] == [0]
    assert "2 turns" in skipped[0].detail
    assert skipped[0].message.status is MessageStatus.SKIPPED


async def test_token_budget_skips_turns(engine):
    session = engine.start_debate(setup_for(), TOPIC)
    session.max_total_tokens = 0
    events = await collect(engine.run_openings(session))
    assert sum(e.type is EventType.TURN_SKIPPED for e in events) == 3


async def test_stop_cancels_unfinished_requests(app_config):
    fleet = MockFleet(gpt_4o_mini={"delay": 5}, gpt_4o={"delay": 5}, gemini_2_5_flash={"delay": 5})
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    gen = engine.run_openings(session)
    seen = []
    async for event in gen:
        seen.append(event)
        if sum(e.type is EventType.TURN_STARTED for e in seen) == 3:
            break  # the user pressed Stop
    await asyncio.wait_for(gen.aclose(), timeout=1)
    assert session.status is SessionStatus.STOPPED
    assert not any(m.kind is TurnKind.OPENING for m in session.transcript)


# =========================================================================== #
# Shared transcript as each model sees it
# =========================================================================== #


async def test_each_model_sees_transcript_from_its_own_view(engine):
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_openings(session))
    alpha = session.participants[0]
    messages = engine.conversation.build_messages(
        alpha, session.participants, session.context, session.transcript, "Respond to the others."
    )
    assert messages[0].role is Role.SYSTEM and "Model Alpha" in messages[0].content
    assert messages[1].content == f"User: {TOPIC}"
    own = [m for m in messages if m.role is Role.ASSISTANT]
    assert len(own) == 1 and own[0].content == session.messages_by(0)[0].content
    labelled = [m.content for m in messages if m.content.startswith("Model Beta (Critical Challenger): ")]
    assert len(labelled) == 1
    assert messages[-1].content == "Respond to the others."


def test_error_and_skipped_notices_are_hidden_from_models(engine):
    session = engine.start_debate(setup_for(), TOPIC)
    session.add(
        DebateMessage(
            speaker=SpeakerType.PARTICIPANT, display_name="Model Beta", participant_index=1,
            content="The API key was rejected.", status=MessageStatus.ERROR,
        )
    )
    messages = engine.conversation.build_messages(
        session.participants[0], session.participants, session.context, session.transcript, "Go."
    )
    assert not any("API key was rejected" in m.content for m in messages)


def test_input_limit_trims_oldest_messages_but_keeps_topic(engine):
    session = engine.start_debate(
        setup_for(participant_overrides=[ParticipantOverrides(max_input_tokens=900), ParticipantOverrides(), ParticipantOverrides()]),
        TOPIC,
    )
    for i in range(30):
        session.add(
            DebateMessage(
                speaker=SpeakerType.PARTICIPANT, display_name="Model Beta", participant_index=1,
                content=f"point {i} " + "word " * 60,
            )
        )
    messages = engine.conversation.build_messages(
        session.participants[0], session.participants, session.context, session.transcript, "Go."
    )
    text = [m.content for m in messages]
    assert text[1] == f"User: {TOPIC}"
    assert "earlier message(s) omitted to fit Model Alpha's input limit" in text[2]
    assert "point 29" in text[-2]  # newest kept
    assert not any("point 0 " in t for t in text)  # oldest dropped
    total = sum(len(t) / 4 + 4 for t in text)
    assert total <= 900


# =========================================================================== #
# Sessions, turn counter, prompts config
# =========================================================================== #


async def test_new_debate_keeps_previous_session(engine, fleet):
    first = engine.start_debate(setup_for(), TOPIC)
    second = engine.start_debate(setup_for(), "A different question")
    assert engine.sessions.active is second
    assert [s.id for s in engine.sessions.list()] == [first.id, second.id]
    assert engine.sessions.activate(first.id).transcript[0].content == TOPIC
    await engine.sessions.close_all()
    assert first.status is SessionStatus.CLOSED and engine.sessions.list() == []


def test_turn_counter():
    counter = TurnCounter(3, limit=2, counted={TurnKind.OPENING, TurnKind.REBUTTAL})
    assert counter.can_speak(0, TurnKind.OPENING)
    counter.record(0, TurnKind.OPENING)
    counter.record(0, TurnKind.REBUTTAL)
    assert not counter.can_speak(0, TurnKind.REBUTTAL) and counter.remaining(0) == 0
    counter.record(0, TurnKind.FINAL_POSITION)  # not counted
    assert counter.used[0] == 2 and counter.can_speak(0, TurnKind.FINAL_POSITION)
    unlimited = TurnCounter(3, limit=None, counted=set(TurnKind))
    assert unlimited.can_speak(1, TurnKind.OPENING) and unlimited.remaining(1) is None


def test_session_manager_unknown_id():
    with pytest.raises(KeyError, match="no debate session"):
        SessionManager().get("missing")


def test_prompts_file_rejects_unknown_placeholder(edit_config):
    def bad(data):
        data["phases"]["opening"] = "Topic: {topik}"

    with pytest.raises(ConfigError, match="unknown placeholder.*topik"):
        load_config(edit_config("prompts.json", bad))
