"""Phase 6 tests: logging setup and secret redaction."""

from __future__ import annotations

import json
import logging

import pytest

from src.logging_config import HANDLER_MARK, configure_logging, redact


@pytest.fixture(autouse=True)
def restore_root_logger():
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    yield
    for handler in [h for h in root.handlers if getattr(h, HANDLER_MARK, False)]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)
    assert [h for h in root.handlers if h not in handlers] == []


def test_redact_patterns_and_env_values():
    secret = "my-very-secret-value-123"
    text = (
        f"key sk-proj-ABCDEFGH12345678 and AIzaSyA1234567890abcdefghijklmn "
        f"url https://x/v1?key=abc123&alt=sse Authorization: Bearer tok.en-12345678 env {secret}"
    )
    clean = redact(text, [secret])
    for leaked in ("sk-proj-ABCDEFGH", "AIzaSyA123", "abc123", "tok.en-12345678", secret):
        assert leaked not in clean
    assert "?key=***&alt=sse" in clean and "Bearer ***" in clean


def test_log_file_is_redacted_json(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-0123456789abcdef")
    log_file = tmp_path / "logs" / "app.log"
    configure_logging("INFO", log_file, "json")
    logger = logging.getLogger("test.redaction")
    logger.info("calling with key %s", "sk-live-0123456789abcdef")
    try:
        raise RuntimeError("request failed for key sk-live-0123456789abcdef")
    except RuntimeError:
        logger.exception("provider crashed")
    for handler in logging.getLogger().handlers:
        handler.flush()

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [line["message"] for line in lines] == ["calling with key ***", "provider crashed"]
    assert "RuntimeError" in lines[1]["exception"]
    assert "0123456789abcdef" not in log_file.read_text(encoding="utf-8")


def test_configure_twice_does_not_duplicate_handlers(tmp_path):
    configure_logging("WARNING", tmp_path / "a.log")
    configure_logging("DEBUG")
    ours = [h for h in logging.getLogger().handlers if getattr(h, HANDLER_MARK, False)]
    assert len(ours) == 1 and logging.getLogger().level == logging.DEBUG
    assert logging.getLogger("httpx").level == logging.WARNING
