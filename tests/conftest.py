"""Shared fixtures. No test makes a real network call or needs an API key."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.config.config_loader import DEFAULT_CONFIG_DIR, AppConfig, load_config

try:  # newer OpenAI SDKs ship their own fork of httpx
    import httpx2 as http_lib
except ImportError:  # pragma: no cover - older SDKs use httpx
    import httpx as http_lib  # type: ignore[no-redef]


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    """A private copy of the shipped config that a test may modify."""
    target = tmp_path / "config"
    shutil.copytree(DEFAULT_CONFIG_DIR, target)
    return target


@pytest.fixture
def edit_config(config_dir: Path) -> Callable[[str, Callable[[dict[str, Any]], None]], Path]:
    """Load a config file, apply ``change`` to its JSON, and write it back."""

    def _edit(filename: str, change: Callable[[dict[str, Any]], None]) -> Path:
        path = config_dir / filename
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(json.dumps(data), encoding="utf-8")
        return config_dir

    return _edit


@pytest.fixture
def app_config() -> AppConfig:
    return load_config()


@pytest.fixture
def mock_http() -> Callable[[Callable[[Any], Any]], Any]:
    """Build an async HTTP client whose responses come from ``handler(request)``."""

    def _make(handler: Callable[[Any], Any]) -> Any:
        return http_lib.AsyncClient(transport=http_lib.MockTransport(handler))

    return _make


@pytest.fixture
def http() -> Any:
    """The HTTP library the installed OpenAI SDK uses (for building fake responses)."""
    return http_lib


async def no_sleep(_: float) -> None:
    """Replacement for asyncio.sleep so retry tests run instantly."""
