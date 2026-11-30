"""Phase 5 smoke test: the Streamlit page renders without errors (no keys, demo mode)."""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit")
from pathlib import Path  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "src" / "ui" / "app.py")


@pytest.fixture
def no_keys(monkeypatch):
    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(var, "")


def test_page_renders_empty_room(no_keys):
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert app.toggle(key="demo_mode").value is True  # no keys, so demo mode is on
    assert [s.label for s in app.sidebar.selectbox][:2] == ["Domain", "Debate prompt"]
    assert any("Try:" in b.label for b in app.button)
    assert app.chat_input(key="chat").disabled is False


def test_duplicate_models_are_reported(no_keys):
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.selectbox(key="model-1").set_value(app.selectbox(key="model-0").value).run()
    app.chat_input(key="chat").set_value("A topic").run()
    assert not app.exception
    assert any("different model" in e.value for e in app.error)


def test_results_panel_renders_metrics_for_a_finished_debate():
    def page():
        import asyncio

        from src.config.config_loader import load_config
        from src.orchestration.debate_engine import DebateEngine, DebateSetup
        from src.providers.demo_responder import demo_provider_builder
        from src.ui.results_dashboard import render_results

        engine = DebateEngine(load_config(), provider_builder=demo_provider_builder)
        setup = DebateSetup(domain_id="general", model_ids=["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"], rounds=1)
        session = engine.start_debate(setup, "Topic?")

        async def run():
            async for _ in engine.run_debate(session):
                pass

        asyncio.run(run())
        render_results(session)

    app = AppTest.from_function(page, default_timeout=30).run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert labels == ["Tokens used", "Estimated cost", "Model calls", "Duration"]
    assert app.metric[2].value == "13"
    assert app.metric[1].value.startswith("$")
