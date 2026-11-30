"""Phase 4 tests: peer evaluation, scoring, ranking and the final consensus report.

All models are mock providers; no API keys or network are used.
"""

from __future__ import annotations

import json

import pytest

from src.models.configuration import EvaluationSettings, ReportPhase, TurnKind
from src.models.reports import (
    PeerAssessment,
    PeerEvaluation,
    aggregate_evaluations,
    resolve_participant,
    validate_consensus,
    validate_peer_evaluation,
)
from src.models.schemas import EventType, MessageStatus
from src.orchestration.debate_engine import DebateEngine, DebateSetup, DebateSetupError
from src.orchestration.structured_output import extract_json
from src.providers.base import ProviderUnavailableError
from src.services.session_manager import SessionStatus
from tests.helpers import (
    DIMENSIONS,
    PARTICIPANT_NAMES,
    MockFleet,
    collect,
    consensus_json,
    evaluation_json,
    smart_script,
)

MODELS = ["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"]
TOPIC = "Should organizations replace traditional network monitoring with AI-driven monitoring?"
ALPHA, BETA, GAMMA = PARTICIPANT_NAMES

# Scores each evaluator gives: Gamma is rated best, then Beta, then Alpha.
SCORES = {ALPHA: 6, BETA: 7, GAMMA: 9}


def scripts(**overrides) -> dict[str, list]:
    base = {
        "gpt-4o-mini": smart_script("Alpha", ALPHA, SCORES, mvp=GAMMA),
        "gpt-4o": smart_script("Beta", BETA, SCORES, mvp=GAMMA),
        "gemini-2.5-flash": smart_script("Gamma", GAMMA, SCORES, mvp=BETA),
    }
    base.update(overrides)
    return base


def setup_for(**kwargs) -> DebateSetup:
    return DebateSetup(**{"domain_id": "telecom_networking", "model_ids": MODELS, "rounds": 1, **kwargs})


@pytest.fixture
def fleet() -> MockFleet:
    return MockFleet(scripts=scripts())


@pytest.fixture
def engine(app_config, fleet) -> DebateEngine:
    return DebateEngine(app_config, provider_builder=fleet)


def report_requests(provider, kind: str) -> list:
    marker = '"most_valuable_participant"' if kind == "evaluation" else '"consensus_status"'
    return [r for r in provider.requests if marker in r.messages[-1].content]


# =========================================================================== #
# Full flow
# =========================================================================== #


async def test_full_debate_includes_evaluation_and_consensus(engine):
    session = engine.start_debate(setup_for(turn_limit_enabled=True, max_turns_per_model=3), TOPIC)
    events = await collect(engine.run_debate(session))

    started = [e.phase for e in events if e.type is EventType.PHASE_STARTED]
    assert started == [
        TurnKind.OPENING, TurnKind.REBUTTAL, TurnKind.FINAL_POSITION, ReportPhase.PEER_EVALUATION, ReportPhase.CONSENSUS
    ]
    result = session.evaluation
    assert result is not None and result.complete
    assert [s.display_name for s in result.standings] == [GAMMA, BETA, ALPHA]
    assert [s.rank for s in result.standings] == [1, 2, 3]
    assert [s.average_score for s in result.standings] == [9.0, 7.0, 6.0]
    assert result.winner_index == 2
    assert result.most_valuable_index == 2  # two of three votes
    assert "not necessarily right" in result.note

    assert session.consensus is not None
    last = session.transcript[-1]
    assert last.kind is ReportPhase.CONSENSUS and last.status is MessageStatus.OK
    assert "## Final consensus report" in last.content and "### 10. Confidence" in last.content
    assert session.status is SessionStatus.COMPLETED

    # Reports do not use up the chat limit, but their tokens are counted.
    assert session.turn_counter.used == [3, 3, 3]
    reports = [c for c in session.calls if c.phase in ReportPhase]
    assert len(reports) == 4 and all(c.ok and c.usage for c in reports)
    chat_tokens = sum(m.usage.total_tokens for m in session.transcript if m.usage and m.kind in TurnKind)
    assert session.total_tokens == chat_tokens + sum(c.usage.total_tokens for c in reports)


async def test_evaluators_score_only_the_other_two(engine, fleet):
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_debate(session))
    request = report_requests(fleet.providers["gpt-4o"], "evaluation")[0]
    instruction = request.messages[-1].content
    assert "evaluate the other two participants: Model Alpha and Model Gamma" in instruction
    assert "Operational feasibility" in instruction  # telecom domain criteria
    assert request.json_mode is True
    assert request.temperature == 0.2
    for index, evaluation in session.evaluations.items():
        assert index not in evaluation.assessments
        assert len(evaluation.assessments) == 2


async def test_reports_can_be_switched_off(engine):
    session = engine.start_debate(setup_for(peer_evaluation=False, final_consensus=False), TOPIC)
    events = await collect(engine.run_debate(session))
    assert not any(e.phase in (ReportPhase.PEER_EVALUATION, ReportPhase.CONSENSUS) for e in events)
    assert session.evaluation is None and session.consensus is None


async def test_consensus_without_evaluation(engine):
    session = engine.start_debate(setup_for(peer_evaluation=False), TOPIC)
    await collect(engine.run_debate(session))
    assert session.evaluation is None and session.consensus is not None


# =========================================================================== #
# JSON repair and failures
# =========================================================================== #


async def test_malformed_json_is_repaired(app_config):
    fleet = MockFleet(scripts=scripts(**{"gpt-4o": smart_script("Beta", BETA, SCORES, mvp=GAMMA, bad_evaluations=1)}))
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_debate(session))

    assert session.evaluations[1].attempts == 2
    repair = report_requests(fleet.providers["gpt-4o"], "evaluation")[1]
    assert "could not be used" in repair.messages[-1].content
    assert repair.messages[-2].content.startswith("Sure! Here are my scores")
    assert session.evaluation.complete


async def test_failed_evaluator_is_left_out_not_invented(app_config):
    # Two bad replies: the first try and its one repair attempt both fail; the later retry succeeds.
    fleet = MockFleet(scripts=scripts(**{"gpt-4o": smart_script("Beta", BETA, SCORES, mvp=GAMMA, bad_evaluations=2)}))
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(final_consensus=False), TOPIC)
    events = await collect(engine.run_debate(session))

    failed = [e for e in events if e.type is EventType.TURN_FAILED and e.phase is ReportPhase.PEER_EVALUATION]
    assert [e.participant_index for e in failed] == [1]
    result = session.evaluation
    assert not result.complete and 1 in result.failures
    assert "no valid JSON after 2 attempt(s)" in result.failures[1]
    by_name = {s.display_name: s for s in result.standings}
    assert by_name[ALPHA].evaluations_received == 1  # only Gamma's evaluation of Alpha
    assert by_name[GAMMA].evaluations_received == 1  # only Alpha's evaluation of Gamma
    assert by_name[BETA].evaluations_received == 2
    evaluations = [c for c in session.calls if c.phase is ReportPhase.PEER_EVALUATION]
    failed_call = next(c for c in evaluations if not c.ok)
    assert failed_call.participant_index == 1 and failed_call.attempts == 2
    assert failed_call.usage is not None  # the failed attempts' tokens are still counted
    assert failed_call.error_type == "StructuredOutputError"

    retry = await collect(engine.retry_evaluation(session, 1))
    assert any(e.type is EventType.TURN_COMPLETED for e in retry)
    assert session.evaluation.complete
    with pytest.raises(DebateSetupError, match="no failed evaluation"):
        await collect(engine.retry_evaluation(session, 1))


async def test_provider_outage_during_consensus(app_config):
    alpha = smart_script("Alpha", ALPHA, SCORES, mvp=GAMMA)

    def outage_on_consensus(request):
        if '"consensus_status"' in request.messages[-1].content:
            raise ProviderUnavailableError("down")
        return alpha[0](request)

    fleet = MockFleet(scripts=scripts(**{"gpt-4o-mini": [outage_on_consensus] * 60}))
    engine = DebateEngine(app_config, provider_builder=fleet)
    session = engine.start_debate(setup_for(peer_evaluation=False), TOPIC)
    events = await collect(engine.run_debate(session))
    failure = next(e for e in events if e.type is EventType.TURN_FAILED)
    assert failure.phase is ReportPhase.CONSENSUS
    assert session.consensus is None
    assert session.transcript[-1].status is MessageStatus.ERROR
    assert "could not be written" in session.transcript[-1].content


# =========================================================================== #
# Consensus
# =========================================================================== #


async def test_synthesis_participant_is_configurable_and_does_not_see_scores(engine, fleet):
    session = engine.start_debate(setup_for(synthesis_participant=2), TOPIC)
    await collect(engine.run_debate(session))
    assert report_requests(fleet.providers["gemini-2.5-flash"], "consensus")
    assert not report_requests(fleet.providers["gpt-4o-mini"], "consensus")
    consensus_prompt = report_requests(fleet.providers["gemini-2.5-flash"], "consensus")[0]
    text = "\n".join(m.content for m in consensus_prompt.messages)
    assert "Model Gamma (Gemini 2.5 Flash)" in text and "neutral moderator" in text
    assert "Model Alpha's reasoning" not in text  # evaluator reasoning stays out
    finals = [m.content for m in session.transcript if m.kind is TurnKind.FINAL_POSITION]
    assert all(f in text for f in finals)
    assert session.consensus.synthesis_name == GAMMA


@pytest.mark.parametrize(
    ("status", "basis", "expected"),
    [
        ("full", "consensus", "Genuine consensus"),
        ("partial", "synthesis_judgement", "No full consensus.** The participants partly agreed"),
        ("none", "synthesis_judgement", "did not agree, so this is Model Alpha's recommendation as moderator"),
    ],
)
async def test_report_separates_consensus_from_moderator_view(app_config, status, basis, expected):
    alpha = smart_script("Alpha", ALPHA, SCORES, mvp=GAMMA, consensus=consensus_json(status, basis))
    engine = DebateEngine(app_config, provider_builder=MockFleet(scripts=scripts(**{"gpt-4o-mini": alpha})))
    session = engine.start_debate(setup_for(peer_evaluation=False), TOPIC)
    await collect(engine.run_debate(session))
    assert expected in session.transcript[-1].content
    assert session.consensus.is_genuine_consensus is (status == "full")


def test_consensus_claim_without_agreement_is_rejected(app_config):
    engine = DebateEngine(app_config, provider_builder=MockFleet(scripts=scripts()))
    session = engine.start_debate(setup_for(), TOPIC)
    raw = json.loads(consensus_json(status="partial", basis="consensus"))
    with pytest.raises(ValueError, match="only when consensus_status is 'full'"):
        validate_consensus(raw, TOPIC, session.participants[0], session.participants)
    raw = json.loads(consensus_json(names=[ALPHA, BETA]))
    with pytest.raises(ValueError, match="missing: Model Gamma"):
        validate_consensus(raw, TOPIC, session.participants[0], session.participants)


async def test_follow_up_after_report_sees_the_conclusion(engine, fleet):
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_debate(session))
    await collect(engine.send_message(session, "Can you make it more cost-effective?"))
    last_request = fleet.providers["gpt-4o"].requests[-1]
    assert any("Final consensus report" in m.content for m in last_request.messages)
    assert len([m for m in session.transcript if m.kind is TurnKind.FOLLOW_UP]) == 3


async def test_report_phases_require_finished_debate(engine):
    session = engine.start_debate(setup_for(), TOPIC)
    with pytest.raises(DebateSetupError, match="'completed'"):
        await collect(engine.run_peer_evaluation(session))
    with pytest.raises(DebateSetupError, match="'completed'"):
        await collect(engine.run_consensus(session))


# =========================================================================== #
# Validation and aggregation (pure functions)
# =========================================================================== #


@pytest.fixture
def participants(engine):
    return engine.start_debate(setup_for(), TOPIC).participants


SETTINGS = EvaluationSettings()


def raw_eval(**changes) -> dict:
    raw = json.loads(evaluation_json(ALPHA, SCORES, GAMMA))
    raw.update(changes)
    return raw


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r["evaluations"][0].update(participant="Model Alpha"), "must not score yourself"),
        (lambda r: r["evaluations"][0].update(participant="Model Zeta"), "unknown participant 'Model Zeta'"),
        (lambda r: r["evaluations"].pop(), "Model Gamma is missing"),
        (lambda r: r["evaluations"][0]["scores"].pop("evidence"), "missing: evidence"),
        (lambda r: r["evaluations"][0]["scores"].update(relevance=11), "between 1 and 10"),
        (lambda r: r.update(most_valuable_participant="Model Alpha"), "most_valuable_participant"),
        (lambda r: r["evaluations"].append(dict(r["evaluations"][0])), "more than once"),
    ],
)
def test_invalid_evaluations_are_rejected(participants, mutate, message):
    raw = raw_eval()
    mutate(raw)
    with pytest.raises(ValueError, match=message):
        validate_peer_evaluation(raw, participants[0], participants, SETTINGS)


def test_valid_evaluation_and_name_matching(participants):
    raw = raw_eval()
    raw["evaluations"][0]["participant"] = "model beta (Critical Challenger)"
    evaluation = validate_peer_evaluation(raw, participants[0], participants, SETTINGS)
    assert set(evaluation.assessments) == {1, 2}
    assert evaluation.most_valuable_index == 2
    assert resolve_participant("Gamma", participants) is None  # too vague to guess


def _evaluation(evaluator: int, scores: dict[int, float], mvp: int) -> PeerEvaluation:
    return PeerEvaluation(
        evaluator_index=evaluator,
        assessments={
            t: PeerAssessment(target_index=t, scores={d: s for d in DIMENSIONS}, strengths=[], weaknesses=[])
            for t, s in scores.items()
        },
        most_valuable_index=mvp,
        most_valuable_insight="x",
        reasoning="y",
    )


def test_aggregation_ties_are_broken_by_votes_then_reported(participants):
    evaluations = {
        0: _evaluation(0, {1: 8, 2: 8}, mvp=1),
        1: _evaluation(1, {0: 5, 2: 8}, mvp=2),
        2: _evaluation(2, {0: 5, 1: 8}, mvp=1),
    }
    result = aggregate_evaluations(evaluations, {}, participants, SETTINGS)
    assert [(s.index, s.rank, s.average_score) for s in result.standings] == [(1, 1, 8.0), (2, 1, 8.0), (0, 3, 5.0)]
    assert result.winner_index == 1 and result.tied_indices == []  # 2 MVP votes vs 1

    # Same averages and one MVP vote each: reported as a tie, not decided arbitrarily.
    evaluations[2] = _evaluation(2, {0: 5, 1: 8}, mvp=0)
    result = aggregate_evaluations(evaluations, {}, participants, SETTINGS)
    assert result.winner_index is None and result.tied_indices == [1, 2]
    assert result.most_valuable_index is None


def test_aggregation_with_missing_evaluations(participants):
    evaluations = {0: _evaluation(0, {1: 6, 2: 9}, mvp=2)}
    result = aggregate_evaluations(evaluations, {1: "failed", 2: "failed"}, participants, SETTINGS)
    by_index = {s.index: s for s in result.standings}
    assert by_index[0].average_score is None and by_index[0].rank is None
    assert result.standings[-1].index == 0  # unscored participants are listed last
    assert result.winner_index == 2
    empty = aggregate_evaluations({}, {0: "x", 1: "x", 2: "x"}, participants, SETTINGS)
    assert empty.winner_index is None and all(s.rank is None for s in empty.standings)


def test_equal_weight_per_evaluator(participants):
    evaluations = {
        1: _evaluation(1, {0: 10, 2: 5}, mvp=0),
        2: _evaluation(2, {0: 4, 1: 5}, mvp=0),
    }
    result = aggregate_evaluations(evaluations, {0: "failed"}, participants, SETTINGS)
    alpha = next(s for s in result.standings if s.index == 0)
    assert alpha.average_score == 7.0 and alpha.dimension_averages["evidence"] == 7.0
    assert alpha.most_valuable_votes == 2


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('Here you go:\n{"a": {"b": 2}}\nThanks!', {"a": {"b": 2}}),
    ],
)
def test_extract_json(text, expected):
    assert extract_json(text) == expected


@pytest.mark.parametrize(("text", "message"), [("no json here", "did not contain"), ("[1, 2]", "must be a JSON object"), ('{"a": }', "malformed")])
def test_extract_json_errors(text, message):
    with pytest.raises(ValueError, match=message):
        extract_json(text)


async def test_demo_responder_produces_valid_reports(app_config):
    """The offline --mock mode builds its JSON from the prompt's own format, so reports succeed."""
    from src.main import _mock_builder

    engine = DebateEngine(app_config, provider_builder=_mock_builder)
    session = engine.start_debate(setup_for(), TOPIC)
    await collect(engine.run_debate(session))
    assert session.evaluation.complete and len(session.evaluation.standings) == 3
    assert session.consensus is not None and not session.consensus.is_genuine_consensus
