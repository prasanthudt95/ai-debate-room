"""Phase 5 tests: the FastAPI layer, driven with mock providers (no keys, no network)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from src.api.server import create_app
from src.providers.base import ProviderUnavailableError
from tests.helpers import PARTICIPANT_NAMES, MockFleet, smart_script

MODELS = ["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"]
TOPIC = "Should organizations replace traditional network monitoring with AI-driven monitoring?"
ALPHA, BETA, GAMMA = PARTICIPANT_NAMES
SCORES = {ALPHA: 6, BETA: 7, GAMMA: 9}


def scripts(**overrides) -> dict[str, list]:
    base = {
        "gpt-4o-mini": smart_script("Alpha", ALPHA, SCORES, mvp=GAMMA),
        "gpt-4o": smart_script("Beta", BETA, SCORES, mvp=GAMMA),
        "gemini-2.5-flash": smart_script("Gamma", GAMMA, SCORES, mvp=BETA),
    }
    base.update(overrides)
    return base


def body(**kwargs) -> dict:
    return {"domain_id": "telecom_networking", "model_ids": MODELS, "rounds": 1, "topic": TOPIC, **kwargs}


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


@pytest.fixture
def client_for(app_config):
    clients = []

    def make(fleet=None, **kwargs) -> TestClient:
        client = TestClient(create_app(app_config, provider_builder=fleet or MockFleet(scripts=scripts()), **kwargs))
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def test_health_and_config(client_for, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = client_for()
    assert client.get("/health").json()["status"] == "ok"
    config = client.get("/config").json()
    keys = {m["id"]: m["api_key"] for m in config["models"]}
    assert keys["gpt-4o"] == "found"
    assert keys["gemini-2.5-flash"] == "missing"
    assert any(d["id"] == "telecom_networking" for d in config["domains"])
    assert config["defaults"]["participant_names"] == PARTICIPANT_NAMES


def test_full_debate_streams_events_and_results(client_for):
    client = client_for()
    created = client.post("/debates", json=body())
    assert created.status_code == 201, created.text
    session_id = created.json()["id"]
    assert created.json()["status"] == "created"

    response = client.post(f"/debates/{session_id}/run")
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "phase_started" and names[-1] == "done"
    assert names.count("turn_completed") >= 9  # 3 openings + 3 rebuttals + 3 final positions
    assert "error" not in names

    detail = client.get(f"/debates/{session_id}").json()
    assert detail["status"] == "completed"
    assert detail["evaluation"]["standings"][0]["display_name"] == GAMMA
    assert detail["consensus"] is not None
    assert detail["transcript"][0]["content"] == TOPIC
    assert [p["turns_used"] for p in detail["participants"]] == [3, 3, 3]
    assert client.get("/debates").json()[0]["id"] == session_id
    assert detail["estimated_cost_usd"] > 0

    metrics = client.get(f"/debates/{session_id}/metrics").json()
    assert metrics["totals"]["calls"] == 13 and metrics["totals"]["failed_calls"] == 0
    assert [p["calls"] for p in metrics["participants"]] == [5, 4, 4]
    assert [ph["phase"] for ph in metrics["phases"]][-1] == "consensus"
    overall = client.get("/metrics").json()
    assert overall["debates"] == 1 and overall["calls"] == 13
    assert overall["estimated_cost_usd"] == pytest.approx(detail["estimated_cost_usd"], rel=1e-3)


def test_run_twice_is_a_conflict(client_for):
    client = client_for()
    session_id = client.post("/debates", json=body(peer_evaluation=False, final_consensus=False)).json()["id"]
    client.post(f"/debates/{session_id}/run")
    again = client.post(f"/debates/{session_id}/run")
    assert again.status_code == 409
    assert "created" in again.json()["detail"]


def test_follow_up_message(client_for):
    client = client_for()
    session_id = client.post("/debates", json=body(peer_evaluation=False, final_consensus=False)).json()["id"]
    client.post(f"/debates/{session_id}/run")
    before = len(client.get(f"/debates/{session_id}").json()["transcript"])

    events = parse_sse(client.post(f"/debates/{session_id}/messages", json={"text": "What about cost?"}).text)
    assert [n for n, _ in events].count("turn_completed") == 3
    transcript = client.get(f"/debates/{session_id}").json()["transcript"]
    assert len(transcript) == before + 4
    assert transcript[before]["speaker"] == "user"
    assert transcript[before]["content"] == "What about cost?"

    assert client.post(f"/debates/{session_id}/messages", json={"text": ""}).status_code == 422


def test_failed_turn_is_reported_and_can_be_retried(client_for):
    fleet = MockFleet(scripts={"gpt-4o": [ProviderUnavailableError("down"), "Recovered opening."]})
    client = client_for(fleet)
    session_id = client.post("/debates", json=body(rounds=1, peer_evaluation=False, final_consensus=False)).json()["id"]
    events = parse_sse(client.post(f"/debates/{session_id}/run").text)
    failed = [data for name, data in events if name == "turn_failed"]
    assert [d["participant_index"] for d in failed] == [1]
    assert client.get(f"/debates/{session_id}").json()["failed_turns"] == [1]

    retry = parse_sse(client.post(f"/debates/{session_id}/retry/1").text)
    completed = [d for n, d in retry if n == "turn_completed"]
    assert [d["participant_index"] for d in completed] == [1]
    assert completed[0]["message"]["kind"] == "opening"
    assert client.get(f"/debates/{session_id}").json()["failed_turns"] == []
    assert client.post(f"/debates/{session_id}/retry/1").status_code == 409


def test_setup_errors(client_for, app_config, monkeypatch):
    client = client_for()
    duplicate = client.post("/debates", json=body(model_ids=["gpt-4o", "gpt-4o", "gpt-4o-mini"]))
    assert duplicate.status_code == 422
    assert "different model" in duplicate.json()["detail"]
    assert client.post("/debates", json=body(unknown_field=1)).status_code == 422

    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    real = TestClient(create_app(app_config))
    with real:
        missing = real.post("/debates", json=body(demo=False))
        assert missing.status_code == 400
        assert "OPENAI_API_KEY" in missing.json()["detail"]
        demo = real.post("/debates", json=body(demo=True, peer_evaluation=False, final_consensus=False))
        assert demo.status_code == 201
        events = parse_sse(real.post(f"/debates/{demo.json()['id']}/run").text)
        assert events[-1][0] == "done"
        # A later request without demo goes back to the real providers.
        assert real.post("/debates", json=body()).status_code == 400


def test_demo_mode_from_environment(app_config, monkeypatch):
    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DEBATE_ROOM_DEMO", "1")
    with TestClient(create_app(app_config)) as client:
        assert client.get("/health").json()["demo_mode"] is True
        assert client.post("/debates", json=body()).status_code == 201


def test_unknown_and_deleted_sessions(client_for):
    client = client_for()
    assert client.get("/debates/nope").status_code == 404
    assert client.post("/debates/nope/run").status_code == 404
    session_id = client.post("/debates", json=body()).json()["id"]
    assert client.delete(f"/debates/{session_id}").status_code == 204
    assert client.get(f"/debates/{session_id}").status_code == 404
