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
