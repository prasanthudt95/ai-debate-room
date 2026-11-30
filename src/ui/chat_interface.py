"""The group-chat timeline: room header, message bubbles, phase dividers and live typing bubbles."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import streamlit as st

from src.models.configuration import ReportPhase, TurnKind
from src.models.schemas import DebateMessage, MessageStatus, SpeakerType
from src.services.metrics import estimate_cost, format_cost
from src.services.session_manager import DebateSession, SessionStatus
from src.ui.runtime import DebateJob
from src.ui.theme import avatar_for

PHASE_LABELS = {
    TurnKind.OPENING: "Opening arguments",
    TurnKind.REBUTTAL: "Debate rounds",
    TurnKind.FINAL_POSITION: "Final positions",
    TurnKind.FOLLOW_UP: "Follow-up",
    ReportPhase.PEER_EVALUATION: "Peer evaluation",
    ReportPhase.CONSENSUS: "Final consensus",
}

TAGS = {
    TurnKind.OPENING: "opening",
    TurnKind.FINAL_POSITION: "final position",
    TurnKind.FOLLOW_UP: "follow-up",
    ReportPhase.CONSENSUS: "consensus report",
}


def _tz() -> ZoneInfo | timezone:
    try:
        name = st.context.timezone
        return ZoneInfo(name) if name else timezone.utc
    except Exception:  # noqa: BLE001 - fall back to UTC outside a browser session
        return timezone.utc


def _time(moment: datetime) -> str:
    return moment.astimezone(_tz()).strftime("%H:%M")


def esc(text: object) -> str:
    return html.escape(str(text))


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #


def status_text(session: DebateSession | None, job: DebateJob | None) -> tuple[str, str]:
    if job is not None and not job.done:
        phase = PHASE_LABELS.get(job.phase, "Starting")
        return f"● Live: {phase}", "running"
    if session is None:
        return "Not started", ""
    if session.status is SessionStatus.STOPPED:
        return "Stopped", "stopped"
    if session.status is SessionStatus.COMPLETED:
        return "Debate complete", "done"
    return session.status.value.replace("_", " ").capitalize(), ""


def usage_text(session: DebateSession | None) -> str:
    """Running totals for the header: tokens and estimated cost against the debate's limits."""
    if session is None or not session.calls:
        return ""
    text = f"{session.total_tokens:,} / {session.max_total_tokens:,} tokens · ~{format_cost(session.total_cost_usd)}"
    if session.max_cost_usd:
        text += f" of ${session.max_cost_usd:.2f} limit"
    return text + " (est.)"


def render_header(
    room: str,
    domain_name: str,
    people: list[tuple[str, str, str, str, str]],
    status: tuple[str, str],
    usage: str = "",
) -> None:
    """``people`` items: (name, personality, model label, emoji, colour)."""
    chips = "".join(
        f"<span class='chip'><span class='dot' style='background:{esc(color)}33;border:1px solid {esc(color)}'>"
        f"{esc(emoji)}</span><b>{esc(name)}</b><small>{esc(role)} · {esc(model)}</small></span>"
        for name, role, model, emoji, color in people
    )
    text, css = status
    st.markdown(
        f"<div class='room-header'><div class='room-title'>💬 {esc(room)}"
        f"<span class='status {css}'>{esc(text)}</span></div>"
        f"<div class='room-sub'>Domain: {esc(domain_name)}"
        + (f"<span class='room-usage'>{esc(usage)}</span>" if usage else "")
        + "</div>"
        f"<div class='room-people'>{chips}</div></div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Messages
# --------------------------------------------------------------------------- #


def _phase_of(message: DebateMessage) -> object:
    return message.kind if message.speaker is SpeakerType.PARTICIPANT else None


def render_divider(label: str) -> None:
    st.markdown(f"<div class='phase-divider'><span>{esc(label)}</span></div>", unsafe_allow_html=True)


def render_message(
    message: DebateMessage,
    session: DebateSession,
    colors: list[str],
    *,
    retry_key: str | None = None,
    key_suffix: str = "",
) -> bool:
    """Render one bubble. Returns True if its Retry button was pressed."""
    if message.speaker is SpeakerType.USER:
        with st.container(key=f"msg-user-{message.id}{key_suffix}"):
            st.markdown(
                f"<div class='bubble-head'><span class='name'>You</span>"
                f"<span class='time'>{_time(message.created_at)}</span></div>",
                unsafe_allow_html=True,
            )
            st.markdown(message.content)
        return False

    index = message.participant_index or 0
    participant = session.participants[index]
    color = colors[index]
    prefix = {
        MessageStatus.ERROR: f"msg-err-p{index}",
        MessageStatus.SKIPPED: f"msg-skip-p{index}",
    }.get(message.status, f"msg-consensus-p{index}" if message.kind is ReportPhase.CONSENSUS else f"msg-p{index}")

    tag = TAGS.get(message.kind, "")
    if message.round:
        tag = f"round {message.round}"
    if message.status is MessageStatus.ERROR:
        tag = "error"
    elif message.status is MessageStatus.SKIPPED:
        tag = "skipped"
    role = "moderator" if message.kind is ReportPhase.CONSENSUS else participant.personality.name

    pressed = False
    with st.container(key=f"{prefix}-{message.id}{key_suffix}"):
        st.markdown(
            f"<div class='bubble-head'>"
            f"<span class='avatar' style='background:{esc(color)}33;border:1px solid {esc(color)}'>"
            f"{esc(avatar_for(participant.model, index))}</span>"
            f"<span class='name' style='color:{esc(color)}'>{esc(participant.display_name)}</span>"
            f"<span class='role'>{esc(role)}</span>"
            + (f"<span class='tag'>{esc(tag)}</span>" if tag else "")
            + f"<span class='time'>{_time(message.created_at)}</span></div>"
            f"<div class='bubble-model'>{esc(participant.model.display_name)} · "
            f"{esc(session.providers[index].provider_config.type.value)}/{esc(participant.model.provider_model_id)}</div>",
            unsafe_allow_html=True,
        )
        if message.status is MessageStatus.ERROR:
            st.markdown(f"⚠️ {message.content}")
            if message.error_type:
                st.caption(f"{message.error_type}")
            if retry_key:
                pressed = st.button("Retry", key=retry_key, icon="🔁")
        elif message.status is MessageStatus.SKIPPED:
            st.markdown(f"⏭️ {message.content}")
        else:
            st.markdown(message.content)
            if message.truncated:
                st.markdown(
                    "<div class='note-warn'>✂️ This reply stopped at the output-token limit, so it may be cut off. "
                    "Raise <b>Max output tokens</b> for this model in the sidebar.</div>",
                    unsafe_allow_html=True,
                )
            if message.usage is not None:
                label = " est." if message.usage.estimated else ""
                latency = f" · {message.latency_ms / 1000:.1f}s" if message.latency_ms else ""
                cost = estimate_cost(participant.model.pricing, message.usage)
                cost_text = f" · ~{format_cost(cost)}" if cost is not None else ""
                st.markdown(
                    f"<div class='bubble-foot'>{message.usage.input_tokens:,} in · "
                    f"{message.usage.output_tokens:,} out tokens{label}{cost_text}{latency}</div>",
                    unsafe_allow_html=True,
                )
    return pressed


def render_typing(
    index: int, partial: str, session: DebateSession, colors: list[str], *, key_suffix: str = "", verb: str | None = None
) -> None:
    participant = session.participants[index]
    color = colors[index]
    verb = verb or ("is writing" if partial else "is thinking")
    with st.container(key=f"msg-p{index}-live{key_suffix}"):
        st.markdown(
            f"<div class='bubble-head'>"
            f"<span class='avatar' style='background:{esc(color)}33;border:1px solid {esc(color)}'>"
            f"{esc(avatar_for(participant.model, index))}</span>"
            f"<span class='name' style='color:{esc(color)}'>{esc(participant.display_name)}</span>"
            f"<span class='role'>{esc(verb)}</span>"
            f"<span class='typing'><i></i><i></i><i></i></span></div>",
            unsafe_allow_html=True,
        )
        if partial:
            st.markdown(partial + " ▌")


def render_timeline(
    session: DebateSession,
    colors: list[str],
    messages: list[DebateMessage],
    previous_phase: object = None,
    *,
    allow_retry: bool = True,
    key_suffix: str = "",
    plan_note: str | None = None,
) -> tuple[object, int | None]:
    """Render messages with phase dividers. Returns (last phase shown, participant whose Retry was pressed)."""
    retry_index = None
    phase = previous_phase
    retryable = set(session.failed_turns)
    last_error = {}
    for m in messages:
        if m.status is MessageStatus.ERROR and m.participant_index is not None and m.kind in TurnKind:
            last_error[m.participant_index] = m.id
    for m in messages:
        current = _phase_of(m)
        if current is not None and current != phase:
            label = PHASE_LABELS.get(current, "")
            if label:
                render_divider(label)
            if current is TurnKind.REBUTTAL and plan_note:
                st.markdown(f"<div class='note'>{esc(plan_note)}</div>", unsafe_allow_html=True)
            phase = current
        if m.speaker is SpeakerType.USER and phase is not None:
            phase = None
        key = None
        if (
            allow_retry
            and m.status is MessageStatus.ERROR
            and m.participant_index in retryable
            and last_error.get(m.participant_index) == m.id
        ):
            key = f"retry-{m.id}"
        if render_message(m, session, colors, retry_key=key, key_suffix=key_suffix):
            retry_index = m.participant_index
    return phase, retry_index
