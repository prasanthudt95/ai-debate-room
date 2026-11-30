"""Logging setup shared by the CLI, the Streamlit app and the API.

- Console output, plus an optional rotating log file.
- Text or JSON lines (JSON is easier to search and ship to a log service).
- A filter that masks API keys and tokens before anything is written, so a key
  pasted into an error message or URL never ends up in a log.

Environment variables (all optional):
    DEBATE_ROOM_LOG_LEVEL   DEBUG, INFO (default), WARNING, ERROR
    DEBATE_ROOM_LOG_FILE    path of a log file, e.g. logs/debate-room.log
    DEBATE_ROOM_LOG_FORMAT  text (default) or json
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Mapping
from logging.handlers import RotatingFileHandler
from pathlib import Path

HANDLER_MARK = "_debate_room_handler"
MASK = "***"

# Shapes of common secrets: OpenAI/OpenRouter/Anthropic-style keys, Google API keys,
# bearer tokens, and key=... query parameters.
_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)([?&](?:key|api_key|apikey|token)=)[^&\s\"']+"),
]
_SECRET_ENV = re.compile(r"(?i)(API_KEY|_KEY|TOKEN|SECRET|PASSWORD)$")


def _secret_values(env: Mapping[str, str]) -> list[str]:
    return sorted(
        {v for k, v in env.items() if _SECRET_ENV.search(k) and v and len(v.strip()) >= 8},
        key=len,
        reverse=True,
    )


def redact(text: str, secrets: list[str] | None = None) -> str:
    for value in secrets if secrets is not None else _secret_values(os.environ):
        text = text.replace(value, MASK)
    for pattern in _PATTERNS:
        text = pattern.sub(lambda m: (m.group(1) if m.groups() else "") + MASK, text)
    return text


class RedactSecretsFilter(logging.Filter):
    """Masks secrets in the fully formatted message (arguments and exception text included)."""

    def __init__(self, env: Mapping[str, str] | None = None):
        super().__init__()
        self._env = env

    def filter(self, record: logging.LogRecord) -> bool:
        secrets = _secret_values(self._env if self._env is not None else os.environ)
        message = record.getMessage()
        clean = redact(message, secrets)
        if clean != message:
            record.msg, record.args = clean, None
        if record.exc_info:
            # Format the traceback now so it can be cleaned too.
            text = logging.Formatter().formatException(record.exc_info)
            record.exc_text = redact(text, secrets)
            record.exc_info = None
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_text:
            data["exception"] = record.exc_text
        elif record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False)


TEXT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def configure_logging(
    level: str | int | None = None,
    log_file: str | Path | None = None,
    fmt: str | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Configure the root logger once. Calling it again replaces this module's handlers."""
    environment = os.environ if env is None else env
    level = level or environment.get("DEBATE_ROOM_LOG_LEVEL", "INFO")
    log_file = log_file or environment.get("DEBATE_ROOM_LOG_FILE") or None
    fmt = (fmt or environment.get("DEBATE_ROOM_LOG_FORMAT", "text")).lower()

    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, HANDLER_MARK, False)]:
        root.removeHandler(handler)
        handler.close()

    formatter: logging.Formatter = JsonFormatter() if fmt == "json" else logging.Formatter(TEXT_FORMAT)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8"))
    for handler in handlers:
        setattr(handler, HANDLER_MARK, True)
        handler.setFormatter(formatter)
        handler.addFilter(RedactSecretsFilter(env))
        root.addHandler(handler)
    root.setLevel(level if isinstance(level, int) else str(level).upper())
    # Third-party HTTP libraries are noisy at INFO and may log full URLs.
    for name in ("httpx", "httpx2", "httpcore", "openai", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)
