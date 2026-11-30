"""Phase 5 tests: the background loop and DebateJob that connect the Streamlit page to the engine."""

from __future__ import annotations

import asyncio
import time

import pytest

from src.models.configuration import TurnKind
from src.models.schemas import DebateEvent, EventType
from src.orchestration.debate_engine import DebateEngine, DebateSetup
from src.services.session_manager import SessionStatus
from src.ui.runtime import BackgroundLoop, DebateJob, start_job
from src.ui.theme import FALLBACK_COLORS, participant_colors
from tests.helpers import MockFleet

MODELS = ["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"]


def wait_for(job: DebateJob, timeout: float = 10) -> None:
    end = time.monotonic() + timeout
    while not job.done:
        assert time.monotonic() < end, "job did not finish"
        time.sleep(0.01)


@pytest.fixture(scope="module")
def runner() -> BackgroundLoop:
    return BackgroundLoop()


def test_job_tracks_typing_and_partial_text():
    job = DebateJob(label="t")
    e = lambda type_, **kw: DebateEvent(type=type_, session_id="s", **kw)  # noqa: E731
    job.apply(e(EventType.PHASE_STARTED, phase=TurnKind.OPENING, detail="note"))
    job.apply(e(EventType.TURN_STARTED, participant_index=1))
    job.apply(e(EventType.TOKEN, participant_index=1, delta="Hel"))
    job.apply(e(EventType.TOKEN, participant_index=1, delta="lo"))
    assert job.phase is TurnKind.OPENING and job.notes == ["note"]
    assert job.typing == {1} and job.partial[1] == "Hello"
    job.apply(e(EventType.TURN_COMPLETED, participant_index=1))
    assert job.typing == set() and 1 not in job.partial


def test_background_loop_runs_coroutines(runner):
    async def add(a, b):
        await asyncio.sleep(0)
        return a + b

    assert runner.run(add(2, 3), timeout=5) == 5


def test_start_job_runs_a_debate_in_the_background(runner, app_config):
    engine = DebateEngine(app_config, provider_builder=MockFleet())
    setup = DebateSetup(domain_id="telecom_networking", model_ids=MODELS, rounds=1,
                        peer_evaluation=False, final_consensus=False)
    session = engine.start_debate(setup, "Topic?")
    finished = []
    job = start_job(runner, "debate", lambda: engine.run_debate(session), on_finish=finished.append)
    wait_for(job)
    assert job.error is None and not job.cancelled
    assert finished == [job]
    assert session.status is SessionStatus.COMPLETED
    assert job.typing == set() and job.partial == {}


def test_stop_cancels_requests_in_flight(runner, app_config):
    fleet = MockFleet(**{m.replace("-", "_").replace(".", "_"): {"delay": 30} for m in MODELS})
    engine = DebateEngine(app_config, provider_builder=fleet)
    setup = DebateSetup(domain_id="telecom_networking", model_ids=MODELS, rounds=1,
                        peer_evaluation=False, final_consensus=False, stream=False)
    session = engine.start_debate(setup, "Topic?")
    job = start_job(runner, "debate", lambda: engine.run_debate(session))
    end = time.monotonic() + 5
    while len(job.typing) < 3:
        assert time.monotonic() < end
        time.sleep(0.01)
    started = time.monotonic()
    job.cancel()
    wait_for(job, timeout=5)
    assert time.monotonic() - started < 2  # did not wait for the 30 s replies
    assert job.cancelled
    assert session.status is SessionStatus.STOPPED


def test_job_reports_errors_instead_of_crashing(runner):
    async def broken():
        yield DebateEvent(type=EventType.PHASE_STARTED, session_id="s", phase=TurnKind.OPENING)
        raise RuntimeError("boom")

    job = start_job(runner, "broken", broken)
    wait_for(job)
    assert job.error == "boom" and job.events == 1


def test_participant_colours_stay_distinct(app_config):
    models = [app_config.get_model(m) for m in MODELS]
    colors = participant_colors(models)
    assert len({c.lower() for c in colors}) == 3
    same = [models[0], models[0], models[0]]
    assert participant_colors(same) == FALLBACK_COLORS
