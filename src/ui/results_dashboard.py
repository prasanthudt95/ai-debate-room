"""Results shown under the chat: peer-evaluation ranking, scores by dimension, feedback and usage."""

from __future__ import annotations

from collections import defaultdict

import streamlit as st

from src.models.schemas import MessageStatus
from src.services.session_manager import DebateSession


def usage_rows(session: DebateSession) -> list[dict]:
    """Per-model turns, tokens and latency from the transcript (reports included)."""
    stats: dict[int, dict] = defaultdict(lambda: {"turns": 0, "failed": 0, "in": 0, "out": 0, "latency": [], "est": False})
    for m in session.transcript:
        if m.participant_index is None:
            continue
        row = stats[m.participant_index]
        if m.status is MessageStatus.ERROR:
            row["failed"] += 1
        elif m.status is MessageStatus.OK:
            row["turns"] += 1
            if m.usage:
                row["in"] += m.usage.input_tokens
                row["out"] += m.usage.output_tokens
                row["est"] = row["est"] or m.usage.estimated
            if m.latency_ms:
                row["latency"].append(m.latency_ms)
    for evaluation in session.evaluations.values():
        if evaluation.usage:
            row = stats[evaluation.evaluator_index]
            row["in"] += evaluation.usage.input_tokens
            row["out"] += evaluation.usage.output_tokens
            row["est"] = row["est"] or evaluation.usage.estimated
    rows = []
    for p in session.participants:
        r = stats[p.index]
        rows.append(
            {
                "Participant": p.display_name,
                "Model": p.model.display_name,
                "Replies": r["turns"],
                "Failed": r["failed"],
                "Chat turns used": session.turn_counter.used[p.index],
                "Input tokens": r["in"],
                "Output tokens": r["out"],
                "Avg latency (s)": round(sum(r["latency"]) / len(r["latency"]) / 1000, 2) if r["latency"] else None,
                "Token counts": "estimated" if r["est"] else "provider-reported",
            }
        )
    return rows


def render_results(session: DebateSession) -> None:
    result = session.evaluation
    tabs = st.tabs(["🏆 Ranking", "📊 Scores by dimension", "📝 Feedback", "⏱️ Usage"])

    with tabs[0]:
        if result is None:
            st.info("Peer evaluation has not run for this debate.")
        else:
            names = {p.index: p.display_name for p in session.participants}
            if result.winner_index is not None:
                st.success(f"Peer-evaluation winner: **{names[result.winner_index]}**")
            elif result.tied_indices:
                st.warning("Tie for first place: " + ", ".join(names[i] for i in result.tied_indices))
            if result.most_valuable_index is not None:
                vote = next(v for v in result.most_valuable_votes if v.target_index == result.most_valuable_index)
                st.markdown(f"**Most valuable contribution:** {names[result.most_valuable_index]}, *{vote.insight}*")
            st.dataframe(
                [
                    {
                        "Rank": s.rank if s.rank is not None else "-",
                        "Participant": s.display_name,
                        "Model": s.model_id,
                        "Average score": s.average_score,
                        "Most-valuable votes": s.most_valuable_votes,
                        "Evaluations received": s.evaluations_received,
                    }
                    for s in result.standings
                ],
                hide_index=True,
                use_container_width=True,
            )
            for index, reason in result.failures.items():
                st.error(f"Evaluation by {names[index]} failed: {reason}")
            st.caption(result.note)

    with tabs[1]:
        if result is None or not any(s.dimension_averages for s in result.standings):
            st.info("No scores yet.")
        else:
            data: dict[str, dict[str, float]] = {}
            for s in result.standings:
                for dim, value in s.dimension_averages.items():
                    data.setdefault(dim.replace("_", " "), {})[s.display_name] = value
            st.bar_chart(data, horizontal=True, stack=False, height=360)

    with tabs[2]:
        if result is None:
            st.info("No feedback yet.")
        else:
            for s in result.standings:
                with st.expander(f"{s.display_name}: strengths and weaknesses"):
                    st.markdown("**Strengths**\n" + "\n".join(f"- {x}" for x in s.strengths or ["None given."]))
                    st.markdown("**Weaknesses**\n" + "\n".join(f"- {x}" for x in s.weaknesses or ["None given."]))
            for evaluation in result.evaluations.values():
                evaluator = session.participants[evaluation.evaluator_index].display_name
                with st.expander(f"Reasoning from {evaluator}"):
                    st.markdown(evaluation.reasoning)

    with tabs[3]:
        st.dataframe(usage_rows(session), hide_index=True, use_container_width=True)
        st.caption(
            f"Total tokens this debate: {session.total_tokens:,} (budget {session.max_total_tokens:,}). "
            "Counts marked 'estimated' were counted locally because the provider did not report usage."
        )
