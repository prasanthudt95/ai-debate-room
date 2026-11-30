"""HTTP API around the same :class:`DebateEngine` the Streamlit app uses.

Run from the project root:
    uvicorn src.api.server:app --reload

Long-running steps (the debate itself, follow-ups, retries, reports) answer with a
Server-Sent Events stream: one ``event: <type>`` / ``data: <json>`` block per
engine event, ending with ``event: done``. Closing the stream stops the step, the
same way the Stop button does in the UI.

Demo mode (no API keys, no network) is on when ``DEBATE_ROOM_DEMO=1`` is set, or
per debate with ``"demo": true`` in the create request.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from src.config.config_loader import (
    AppConfig,
    ConfigError,
    load_config,
    missing_api_keys,
)
from src.logging_config import configure_logging
from src.models.configuration import KEYLESS_PROVIDER_TYPES
from src.models.schemas import DebateEvent
from src.orchestration.debate_engine import DebateEngine, DebateSetup, DebateSetupError
from src.providers.base import ProviderError
from src.providers.demo_responder import demo_provider_builder
from src.providers.provider_factory import build_provider
from src.services.metrics import compute_metrics, summarize_sessions
from src.services.session_manager import DebateSession

logger = logging.getLogger(__name__)

DEMO_ENV = "DEBATE_ROOM_DEMO"
ROOT = Path(__file__).resolve().parents[2]


class CreateDebateRequest(DebateSetup):
    """A :class:`DebateSetup` plus the opening topic."""

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(min_length=1)
    demo: bool | None = None  # None: follow the DEBATE_ROOM_DEMO environment variable


class MessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)


def _env_demo() -> bool:
    return os.environ.get(DEMO_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------- #
# Serialisation
# --------------------------------------------------------------------------- #


def session_summary(session: DebateSession) -> dict[str, Any]:
    return {
        "id": session.id,
        "topic": session.context.topic,
        "domain": session.context.domain_name,
        "status": session.status.value,
        "created_at": session.created_at.isoformat(),
        "messages": len(session.transcript),
    }


def session_detail(session: DebateSession) -> dict[str, Any]:
    counter = session.turn_counter
    return {
        **session_summary(session),
        "domain_id": session.domain_id,
        "template_id": session.template_id,
        "rounds": {"requested": session.plan.requested_rounds, "planned": session.plan.rounds},
        "plan_note": session.plan.note,
        "chat_limit": counter.limit,
        "participants": [
            {
                "index": p.index,
                "display_name": p.display_name,
                "model_id": p.model.id,
                "model": p.model.display_name,
                "personality": p.personality.name,
                "temperature": p.settings.temperature,
                "max_output_tokens": p.settings.max_output_tokens,
                "max_input_tokens": p.settings.max_input_tokens,
                "turns_used": counter.used[p.index],
                "turns_left": counter.remaining(p.index),
            }
            for p in session.participants
        ],
        "transcript": [m.model_dump(mode="json") for m in session.transcript],
        "failed_turns": sorted(session.failed_turns),
        "evaluation": session.evaluation.model_dump(mode="json") if session.evaluation else None,
        "consensus": session.consensus.model_dump(mode="json") if session.consensus else None,
        "total_tokens": session.total_tokens,
        "max_total_tokens": session.max_total_tokens,
        "estimated_cost_usd": round(session.total_cost_usd, 6),
        "max_cost_usd": session.max_cost_usd,
    }


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #


def create_app(
    config: AppConfig | None = None,
    provider_builder: Callable[..., Any] | None = None,
    demo_builder: Callable[..., Any] | None = None,
) -> FastAPI:
    """Build the API. Tests pass their own config and provider builders."""
    state: dict[str, Any] = {"demo": False}

    def real(cfg, model_id):
        return (provider_builder or build_provider)(cfg, model_id)

    def demo(cfg, model_id):
        return (demo_builder or demo_provider_builder)(cfg, model_id)

    def builder(cfg, model_id):
        # start_debate builds every provider synchronously, so this flag cannot change mid-build.
        return demo(cfg, model_id) if state["demo"] else real(cfg, model_id)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = config or load_config()
        app.state.engine = DebateEngine(cfg, provider_builder=builder)
        yield
        await app.state.engine.sessions.close_all()

    app = FastAPI(
        title="AI Debate Room API",
        version="0.5.0",
        description="Three language models debate a topic, evaluate each other and write a consensus report.",
        lifespan=lifespan,
    )

    def engine() -> DebateEngine:
        return app.state.engine

    def get_session(session_id: str) -> DebateSession:
        try:
            return engine().sessions.get(session_id)
        except KeyError as exc:
            raise HTTPException(404, exc.args[0]) from None

    async def stream(make: Callable[[], AsyncIterator[DebateEvent]]) -> StreamingResponse:
        """Start an engine step and stream its events.

        The first event is read before answering, so a step that cannot start
        (wrong status, nothing to retry) is a normal 409 instead of a broken stream.
        """
        events = make()
        try:
            first = await events.__anext__()
        except StopAsyncIteration:
            first = None
        except DebateSetupError as exc:
            await events.aclose()
            raise HTTPException(409, str(exc)) from None

        async def body() -> AsyncIterator[str]:
            async with aclosing(events):
                try:
                    if first is not None:
                        yield sse(first.type.value, first.model_dump(mode="json"))
                    async for event in events:
                        yield sse(event.type.value, event.model_dump(mode="json"))
                except Exception as exc:  # noqa: BLE001 - reported to the client, not hidden
                    logger.exception("stream failed")
                    yield sse("error", {"detail": str(exc) or type(exc).__name__})
                    return
            yield sse("done", {})

        return StreamingResponse(body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # ---- read-only ---------------------------------------------------------

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "demo_mode": _env_demo(), "sessions": len(engine().sessions.list())}

    @app.get("/config")
    async def get_config() -> dict[str, Any]:
        cfg = engine().config
        settings = cfg.debate_settings
        models = cfg.enabled_models()
        missing = missing_api_keys(cfg, [m.id for m in models])
        return {
            "models": [
                {
                    "id": m.id,
                    "display_name": m.display_name,
                    "provider": cfg.provider_for(m).type.value,
                    "provider_model_id": m.provider_model_id,
                    "api_key": (
                        "not needed" if cfg.provider_for(m).type in KEYLESS_PROVIDER_TYPES
                        else ("missing" if m.id in missing else "found")
                    ),
                    "temperature": m.temperature.model_dump(),
                    "limits": m.limits.model_dump(),
                }
                for m in models
            ],
            "domains": [
                {
                    "id": d.id,
                    "display_name": d.display_name,
                    "description": d.description,
                    "is_custom": d.is_custom,
                    "templates": [{"id": t.id, "name": t.name} for t in d.prompt_templates],
                }
                for d in cfg.enabled_domains()
            ],
            "personalities": [{"id": p.id, "name": p.name} for p in cfg.enabled_personalities()],
            "defaults": {
                "rounds": settings.rounds.model_dump(),
                "turn_limit": settings.turn_limit.model_dump(mode="json"),
                "phases": settings.phases.model_dump(),
                "streaming": settings.streaming.enabled,
                "participant_names": settings.participants.display_names,
            },
        }

    @app.get("/metrics")
    async def app_metrics() -> dict[str, Any]:
        """Totals across all debates kept by this server (tokens, estimated cost, failures by model)."""
        return summarize_sessions(engine().sessions.list())

    @app.get("/debates/{session_id}/metrics")
    async def debate_metrics(session_id: str) -> dict[str, Any]:
        return compute_metrics(get_session(session_id)).to_dict()

    @app.get("/debates")
    async def list_debates() -> list[dict[str, Any]]:
        return [session_summary(s) for s in engine().sessions.list()]

    @app.get("/debates/{session_id}")
    async def get_debate(session_id: str) -> dict[str, Any]:
        return session_detail(get_session(session_id))

    # ---- actions -----------------------------------------------------------

    @app.post("/debates", status_code=201)
    async def create_debate(request: CreateDebateRequest) -> dict[str, Any]:
        data = request.model_dump(exclude={"topic", "demo"})
        state["demo"] = request.demo if request.demo is not None else _env_demo()
        try:
            session = engine().start_debate(DebateSetup(**data), request.topic)
        except DebateSetupError as exc:
            raise HTTPException(422, str(exc)) from None
        except (ConfigError, ProviderError) as exc:
            raise HTTPException(400, str(exc)) from None
        finally:
            state["demo"] = False
        return session_detail(session)

    @app.post("/debates/{session_id}/run")
    async def run_debate(session_id: str) -> StreamingResponse:
        session = get_session(session_id)
        return await stream(lambda: engine().run_debate(session))

    @app.post("/debates/{session_id}/messages")
    async def send_message(session_id: str, request: MessageRequest) -> StreamingResponse:
        session = get_session(session_id)
        return await stream(lambda: engine().send_message(session, request.text))

    @app.post("/debates/{session_id}/retry/{participant_index}")
    async def retry_turn(session_id: str, participant_index: int) -> StreamingResponse:
        session = get_session(session_id)
        return await stream(lambda: engine().retry_turn(session, participant_index))

    @app.post("/debates/{session_id}/evaluation")
    async def run_evaluation(session_id: str) -> StreamingResponse:
        session = get_session(session_id)
        return await stream(lambda: engine().run_peer_evaluation(session))

    @app.post("/debates/{session_id}/evaluation/retry/{evaluator_index}")
    async def retry_evaluation(session_id: str, evaluator_index: int) -> StreamingResponse:
        session = get_session(session_id)
        return await stream(lambda: engine().retry_evaluation(session, evaluator_index))

    @app.post("/debates/{session_id}/consensus")
    async def run_consensus(session_id: str) -> StreamingResponse:
        session = get_session(session_id)
        return await stream(lambda: engine().run_consensus(session))

    @app.delete("/debates/{session_id}", status_code=204)
    async def delete_debate(session_id: str) -> None:
        get_session(session_id)
        await engine().sessions.close(session_id)

    return app


load_dotenv(ROOT / ".env")
configure_logging()
app = create_app()
