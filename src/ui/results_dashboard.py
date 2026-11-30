"""Results shown under the chat: peer-evaluation ranking, scores by dimension, feedback and metrics."""

from __future__ import annotations

import streamlit as st

from src.services.metrics import DebateMetrics, compute_metrics, format_cost
from src.services.session_manager import DebateSession


def metrics_rows(metrics: DebateMetrics) -> list[dict]:
    """One row per participant for the metrics table."""
    return [
        {
            "Participant": p.display_name,
            "Model": p.model_name,
            "Est. cost (USD)": None if p.cost_usd is None else round(p.cost_usd, 4),
            "Calls": p.calls,
            "OK": p.succeeded,
            "Failed": p.failed,
            "Skipped": p.skipped,
            "Retries": p.retries,
            "Cut off": p.truncated,
            "Input tokens": p.input_tokens,
            "Output tokens": p.output_tokens,
            "Avg latency (s)": p.avg_latency_s,
            "Slowest (s)": p.max_latency_s,
            "First token (s)": p.avg_first_token_s,
            "Tokens": "estimated" if p.tokens_estimated else "provider-reported",
        }
        for p in metrics.participants
    ]


def render_metrics(session: DebateSession) -> None:
    metrics = compute_metrics(session)
    a, b, c, d = st.columns(4)
    a.metric("Tokens used", f"{metrics.total_tokens:,}",
             help=f"Budget: {metrics.max_total_tokens:,} tokens ({metrics.token_budget_used:.0%} used).")
    cost_help = "Tokens × prices in models.json. Not your provider's bill."
    if metrics.max_cost_usd:
        cost_help += f" Limit: ${metrics.max_cost_usd:.2f} ({metrics.cost_budget_used:.0%} used)."
    if not metrics.cost_complete:
        cost_help += " Some models have no pricing, so this is a lower bound."
    b.metric("Estimated cost", format_cost(metrics.cost_usd) + ("" if metrics.cost_complete else "+"), help=cost_help)
    c.metric("Model calls", metrics.calls, help=f"{metrics.failed_calls} failed, {metrics.retries} automatic retries.")
    d.metric("Duration", f"{metrics.duration_s:.0f}s" if metrics.duration_s is not None else "n/a",
             help="From the first model call to the last.")
    st.progress(metrics.token_budget_used, text=f"Token budget: {metrics.token_budget_used:.0%} used")
    if metrics.cost_budget_used is not None:
        st.progress(metrics.cost_budget_used, text=f"Cost limit: {metrics.cost_budget_used:.0%} used")

    st.dataframe(metrics_rows(metrics), hide_index=True, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Tokens by phase**")
        st.bar_chart(
            {"Phase": [ph.name for ph in metrics.phases],
             "Tokens": [ph.input_tokens + ph.output_tokens for ph in metrics.phases]},
            x="Phase", y="Tokens", horizontal=True, height=240, sort=False,
        )
    with right:
        st.markdown("**Average reply time by model (s)**")
        st.bar_chart(
            {"Participant": [p.display_name for p in metrics.participants],
             "Seconds": [p.avg_latency_s or 0 for p in metrics.participants]},
            x="Participant", y="Seconds", horizontal=True, height=240, sort=False,
        )
    if metrics.errors:
        st.markdown("**Errors**: " + ", ".join(f"{name} × {count}" for name, count in metrics.errors.items()))
    notes = ["Costs are estimates from the prices in `config/models.json`."]
    if metrics.tokens_estimated:
        notes.append("Some token counts were estimated locally because the provider did not report usage.")
    notes.append("Peer evaluation and the consensus report count toward tokens and cost, not the chat limit.")
    st.caption(" ".join(notes))


def render_results(session: DebateSession) -> None:
    result = session.evaluation
    tabs = st.tabs(["🏆 Ranking", "📊 Scores by dimension", "📝 Feedback", "📈 Metrics"])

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
        render_metrics(session)
