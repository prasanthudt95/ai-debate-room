"""AI Debate Room: Streamlit entry point.

Run from the project root:
    streamlit run src/ui/app.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from src.config.config_loader import ConfigError, load_config  # noqa: E402
from src.logging_config import configure_logging  # noqa: E402
from src.models.configuration import ReportPhase  # noqa: E402
from src.models.schemas import ChatMessage, LLMRequest, Role  # noqa: E402
from src.orchestration.debate_engine import DebateEngine, DebateSetup, DebateSetupError  # noqa: E402
from src.providers.base import ProviderError  # noqa: E402
from src.providers.demo_responder import demo_provider_builder  # noqa: E402
from src.providers.provider_factory import build_provider  # noqa: E402
from src.services.session_manager import DebateSession, SessionStatus  # noqa: E402
from src.ui.chat_interface import (  # noqa: E402
    render_header,
    render_timeline,
    render_typing,
    status_text,
    usage_text,
)
from src.ui.results_dashboard import render_results  # noqa: E402
from src.ui.runtime import BackgroundLoop, DebateJob, start_job  # noqa: E402
from src.ui.sidebar import SidebarChoices, render_sidebar  # noqa: E402
from src.ui.theme import BASE_CSS, avatar_for, participant_colors, participant_css  # noqa: E402

load_dotenv(ROOT / ".env")


@st.cache_resource
def _setup_logging() -> bool:
    configure_logging()
    return True


_setup_logging()
st.set_page_config(page_title="AI Debate Room", page_icon="💬", layout="wide", initial_sidebar_state="expanded")
st.markdown(BASE_CSS, unsafe_allow_html=True)

logger = logging.getLogger(__name__)
EXAMPLE_TOPIC = "Should organizations replace traditional network monitoring with AI-driven monitoring?"
POLL_SECONDS = 0.2


# --------------------------------------------------------------------------- #
# Shared resources and per-browser state
# --------------------------------------------------------------------------- #


@st.cache_resource
def get_runner() -> BackgroundLoop:
    return BackgroundLoop()


@st.cache_resource
def get_config():
    return load_config()


def get_engine(config) -> DebateEngine:
    state = st.session_state
    if "engine" not in state:
        mode = {"demo": False}

        def builder(cfg, model_id):
            if mode["demo"]:
                return demo_provider_builder(cfg, model_id, chunk_delay=0.03, first_token_delay=0.5)
            return build_provider(cfg, model_id)

        state.mode = mode
        state.engine = DebateEngine(config, provider_builder=builder)
        state.job = None
    return state.engine


def current_job() -> DebateJob | None:
    return st.session_state.get("job")


def stop_job() -> None:
    job = current_job()
    if job is not None:
        logger.info("stop requested for job %s", job.label)
        job.cancel()


def launch(label: str, make_events) -> None:
    st.session_state.job = start_job(get_runner(), label, make_events)


# --------------------------------------------------------------------------- #
# Actions
# --------------------------------------------------------------------------- #


def start_debate(engine: DebateEngine, choices: SidebarChoices, topic: str) -> None:
    if choices.problems:
        st.session_state.flash = ("error", " ".join(choices.problems))
        return
    st.session_state.mode["demo"] = choices.demo
    try:
        session = engine.start_debate(DebateSetup(**choices.setup), topic)
    except (DebateSetupError, ConfigError, ProviderError) as exc:
        st.session_state.flash = ("error", str(exc))
        return
    launch("debate", lambda: engine.run_debate(session))


def test_connections(engine: DebateEngine, choices: SidebarChoices) -> list[str]:
    async def ping(model_id: str) -> str:
        try:
            provider = build_provider(engine.config, model_id)
        except Exception as exc:  # noqa: BLE001
            return f"❌ {model_id}: {exc}"
        try:
            request = LLMRequest(messages=[ChatMessage(role=Role.USER, content="Reply with OK.")], max_output_tokens=5)
            response = await provider.generate(request)
            return f"✅ {model_id}: reachable ({response.latency_ms:.0f} ms)"
        except ProviderError as exc:
            return f"❌ {model_id}: {exc.user_message}"
        finally:
            await provider.aclose()

    runner = get_runner()
    return [runner.run(ping(mid), timeout=90) for mid in dict.fromkeys(choices.setup["model_ids"])]


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #


def main() -> None:
    try:
        config = get_config()
    except ConfigError as exc:
        st.error("The configuration in `config/` is invalid. Fix these problems and reload the page.")
        st.code(str(exc))
        st.stop()

    engine = get_engine(config)
    choices = render_sidebar(config)
    job = current_job()
    running = job is not None and not job.done
    session: DebateSession | None = engine.sessions.active

    # ---- sidebar extras: connection test and earlier debates ----------------
    with st.sidebar:
        if not choices.demo and st.button("Test connection", use_container_width=True, disabled=running):
            st.session_state.conn = test_connections(engine, choices)
        for line in st.session_state.get("conn", []):
            st.markdown(f"<div class='api-row'>{line}</div>", unsafe_allow_html=True)
        sessions = engine.sessions.list()
        if sessions:
            st.markdown("#### Debates")
            for s in reversed(sessions):
                label = s.context.topic[:48] + ("…" if len(s.context.topic) > 48 else "")
                current = session is not None and s.id == session.id
                if st.button(("▶ " if current else "") + label, key=f"open-{s.id}", use_container_width=True,
                             disabled=running or current):
                    engine.sessions.activate(s.id)
                    st.rerun()
        if st.button("Reload configuration", use_container_width=True, disabled=running,
                     help="Re-read config/*.json after editing them."):
            get_config.clear()
            for key in ("engine", "job"):
                st.session_state.pop(key, None)
            st.rerun()

    # ---- header ---------------------------------------------------------------
    if session is not None:
        models = [p.model for p in session.participants]
        colors = participant_colors(models)
        people = [
            (p.display_name, p.personality.name, p.model.display_name, avatar_for(p.model, p.index), colors[p.index])
            for p in session.participants
        ]
        domain_name = session.context.domain_name
    else:
        colors = participant_colors(choices.models)
        names = config.debate_settings.participants.display_names
        people = [
            (names[i], choices.personality_names[i], m.display_name, avatar_for(m, i), colors[i])
            for i, m in enumerate(choices.models)
        ]
        domain_name = config.get_domain(choices.setup["domain_id"]).display_name
        if choices.setup["custom_domain"] is not None:
            domain_name = choices.setup["custom_domain"].name
    st.markdown(participant_css(colors), unsafe_allow_html=True)
    header = st.empty()

    def draw_header() -> None:
        with header.container():
            render_header(
                config.debate_settings.room_name, domain_name, people, status_text(session, job), usage_text(session)
            )

    draw_header()

    flash = st.session_state.pop("flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])
    if job is not None and job.done and job.error:
        st.error(f"Something went wrong: {job.error}")

    # ---- timeline ---------------------------------------------------------------
    committed = 0
    last_phase = None
    if session is None:
        st.markdown(
            "<div class='empty'>Pick a domain and three models in the sidebar, then type a topic or question below "
            "to start the debate.</div>",
            unsafe_allow_html=True,
        )
        if st.button(f"Try: “{EXAMPLE_TOPIC}”", use_container_width=True):
            start_debate(engine, choices, EXAMPLE_TOPIC)
            st.rerun()
    else:
        committed = len(session.transcript)
        last_phase, retry_index = render_timeline(
            session, colors, list(session.transcript), allow_retry=not running, plan_note=session.plan.note
        )
        if retry_index is not None:
            launch("retry", lambda: engine.retry_turn(session, retry_index))
            st.rerun()

    live = st.empty()

    # ---- results and report retries -------------------------------------------------
    if session is not None and not running:
        if session.calls:
            st.markdown("<div class='phase-divider'><span>Results</span></div>", unsafe_allow_html=True)
            render_results(session)
        if session.evaluation is not None:
            for index in list(session.evaluation.failures):
                name = session.participants[index].display_name
                if st.button(f"Retry evaluation by {name}", key=f"retry-eval-{index}"):
                    launch("retry evaluation", lambda i=index: engine.retry_evaluation(session, i))
                    st.rerun()
        elif session.status is SessionStatus.COMPLETED and session.peer_evaluation:
            if st.button("Run peer evaluation"):
                launch("evaluation", lambda: engine.run_peer_evaluation(session))
                st.rerun()
        if (
            session.final_consensus
            and session.consensus is None
            and session.status is SessionStatus.COMPLETED
            and any(m.kind is ReportPhase.CONSENSUS for m in session.transcript)
        ):
            if st.button("Retry consensus report"):
                launch("consensus", lambda: engine.run_consensus(session))
                st.rerun()

    # ---- action buttons and input ----------------------------------------------------
    # The controls stick to the bottom of the view, so Stop stays in one place while replies stream in.
    controls = st.container(key="controls")
    cols = controls.columns(3)
    if running:
        # A callback runs before the next script run starts, so Stop works even
        # while this run is busy polling the job below.
        cols[0].button("⏹ Stop", use_container_width=True, type="primary", key="stop", on_click=stop_job)
    elif session is not None:
        if cols[0].button("➕ New debate", use_container_width=True,
                          help="Start fresh. This debate stays available under Debates in the sidebar."):
            engine.sessions.active_id = None
            st.session_state.job = None
            st.rerun()
        if cols[1].button("🗑 Clear conversation", use_container_width=True, help="Close and remove this debate."):
            get_runner().run(engine.sessions.close(session.id), timeout=30)
            st.session_state.job = None
            st.rerun()

    placeholder = (
        "Enter a debate topic or question…" if session is None
        else "Ask a follow-up, add context, or challenge the models…"
    )
    text = st.chat_input(placeholder, disabled=running, key="chat")
    if text:
        if session is None:
            start_debate(engine, choices, text)
        else:
            launch("follow-up", lambda: engine.send_message(session, text))
        st.rerun()

    # ---- live updates while the engine works -------------------------------------------
    if running and session is not None:
        tick = 0
        while not job.done:
            tick += 1
            with live.container():
                render_timeline(
                    session, colors, list(session.transcript[committed:]),
                    previous_phase=last_phase, allow_retry=False, key_suffix=f"t{tick}",
                    plan_note=session.plan.note,
                )
                verb = "is evaluating the others" if job.phase is ReportPhase.PEER_EVALUATION else None
                for index in sorted(job.typing):
                    render_typing(index, job.partial.get(index, ""), session, colors, key_suffix=f"t{tick}", verb=verb)
            if tick % 5 == 0:
                draw_header()  # refresh the running token and cost totals about once a second
            time.sleep(POLL_SECONDS)
        st.rerun()


main()
