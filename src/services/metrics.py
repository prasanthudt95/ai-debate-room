"""Per-call records, cost estimates and debate metrics.

Every model call the engine makes (debate turns, peer evaluations, the consensus
report) is recorded as a :class:`CallRecord`, including calls that failed. Metrics
are computed from those records, so the numbers in the UI, the API and the CLI
always agree.

Costs are estimates: they multiply token counts by the per-million prices in
``models.json``. They are not the provider's bill (prices change, some providers
round or add fees, and some token counts are themselves estimated locally).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from src.models.configuration import Pricing, ReportPhase, TurnKind
from src.models.schemas import MessageStatus, TokenUsage

if TYPE_CHECKING:  # pragma: no cover
    from src.services.session_manager import DebateSession

Phase = TurnKind | ReportPhase

PHASE_NAMES: dict[Phase, str] = {
    TurnKind.OPENING: "Opening",
    TurnKind.REBUTTAL: "Debate rounds",
    TurnKind.FINAL_POSITION: "Final positions",
    TurnKind.FOLLOW_UP: "Follow-ups",
    ReportPhase.PEER_EVALUATION: "Peer evaluation",
    ReportPhase.CONSENSUS: "Consensus report",
}


def estimate_cost(pricing: Pricing | None, usage: TokenUsage | None) -> float | None:
    """Estimated cost in USD, or None when the model has no pricing or no usage is known."""
    if pricing is None or usage is None:
        return None
    return (usage.input_tokens * pricing.input_per_1m_usd + usage.output_tokens * pricing.output_per_1m_usd) / 1_000_000


def format_cost(cost: float | None) -> str:
    if cost is None:
        return "n/a"
    if cost == 0:
        return "$0"
    if cost < 1:
        return f"${cost:.4f}"
    return f"${cost:.2f}"


@dataclass(frozen=True)
class CallRecord:
    """One model call (with its retries and JSON repair requests folded in)."""

    participant_index: int
    model_id: str
    phase: Phase
    ok: bool
    usage: TokenUsage | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None
    first_token_ms: float | None = None  # streaming only: time until the first text arrived
    attempts: int = 1  # requests sent, including retries and repair requests
    error_type: str | None = None
    truncated: bool = False  # the reply stopped at the output-token limit
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# --------------------------------------------------------------------------- #
# Aggregates
# --------------------------------------------------------------------------- #


@dataclass
class ParticipantMetrics:
    index: int
    display_name: str
    model_id: str
    model_name: str
    calls: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    retries: int = 0
    truncated: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_estimated: bool = False
    cost_usd: float | None = None
    has_pricing: bool = True
    latencies_ms: list[float] = field(default_factory=list)
    first_token_ms: list[float] = field(default_factory=list)
    errors: Counter = field(default_factory=Counter)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def avg_latency_s(self) -> float | None:
        return round(sum(self.latencies_ms) / len(self.latencies_ms) / 1000, 2) if self.latencies_ms else None

    @property
    def max_latency_s(self) -> float | None:
        return round(max(self.latencies_ms) / 1000, 2) if self.latencies_ms else None

    @property
    def avg_first_token_s(self) -> float | None:
        return round(sum(self.first_token_ms) / len(self.first_token_ms) / 1000, 2) if self.first_token_ms else None

    @property
    def success_rate(self) -> float | None:
        return round(self.succeeded / self.calls, 3) if self.calls else None


@dataclass
class PhaseMetrics:
    phase: Phase
    calls: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def name(self) -> str:
        return PHASE_NAMES.get(self.phase, str(self.phase.value))


@dataclass
class DebateMetrics:
    participants: list[ParticipantMetrics]
    phases: list[PhaseMetrics]
    total_tokens: int
    max_total_tokens: int
    cost_usd: float
    max_cost_usd: float | None
    cost_complete: bool  # False when some model has no pricing, so the total is a lower bound
    tokens_estimated: bool
    calls: int
    failed_calls: int
    retries: int
    truncated: int
    errors: dict[str, int]
    duration_s: float | None  # first call start to last call end

    @property
    def token_budget_used(self) -> float:
        return min(self.total_tokens / self.max_total_tokens, 1.0) if self.max_total_tokens else 0.0

    @property
    def cost_budget_used(self) -> float | None:
        return min(self.cost_usd / self.max_cost_usd, 1.0) if self.max_cost_usd else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "totals": {
                "calls": self.calls,
                "failed_calls": self.failed_calls,
                "retries": self.retries,
                "truncated_replies": self.truncated,
                "total_tokens": self.total_tokens,
                "tokens_estimated": self.tokens_estimated,
                "max_total_tokens": self.max_total_tokens,
                "token_budget_used": round(self.token_budget_used, 4),
                "estimated_cost_usd": round(self.cost_usd, 6),
                "cost_complete": self.cost_complete,
                "max_cost_usd": self.max_cost_usd,
                "cost_budget_used": None if self.cost_budget_used is None else round(self.cost_budget_used, 4),
                "duration_s": self.duration_s,
                "errors": self.errors,
            },
            "participants": [
                {
                    "index": p.index,
                    "display_name": p.display_name,
                    "model_id": p.model_id,
                    "calls": p.calls,
                    "succeeded": p.succeeded,
                    "failed": p.failed,
                    "skipped": p.skipped,
                    "retries": p.retries,
                    "truncated": p.truncated,
                    "success_rate": p.success_rate,
                    "input_tokens": p.input_tokens,
                    "output_tokens": p.output_tokens,
                    "tokens_estimated": p.tokens_estimated,
                    "estimated_cost_usd": None if p.cost_usd is None else round(p.cost_usd, 6),
                    "avg_latency_s": p.avg_latency_s,
                    "max_latency_s": p.max_latency_s,
                    "avg_first_token_s": p.avg_first_token_s,
                    "errors": dict(p.errors),
                }
                for p in self.participants
            ],
            "phases": [
                {
                    "phase": ph.phase.value,
                    "name": ph.name,
                    "calls": ph.calls,
                    "failed": ph.failed,
                    "input_tokens": ph.input_tokens,
                    "output_tokens": ph.output_tokens,
                    "estimated_cost_usd": round(ph.cost_usd, 6),
                }
                for ph in self.phases
            ],
        }


def compute_metrics(session: DebateSession) -> DebateMetrics:
    people = {
        p.index: ParticipantMetrics(
            p.index, p.display_name, p.model.id, p.model.display_name, has_pricing=p.model.pricing is not None
        )
        for p in session.participants
    }
    phases: dict[Phase, PhaseMetrics] = {}
    errors: Counter = Counter()
    for call in session.calls:
        person = people[call.participant_index]
        phase = phases.setdefault(call.phase, PhaseMetrics(call.phase))
        person.calls += 1
        phase.calls += 1
        person.retries += max(call.attempts - 1, 0)
        if call.ok:
            person.succeeded += 1
        else:
            person.failed += 1
            phase.failed += 1
            if call.error_type:
                person.errors[call.error_type] += 1
                errors[call.error_type] += 1
        if call.truncated:
            person.truncated += 1
        if call.usage is not None:
            person.input_tokens += call.usage.input_tokens
            person.output_tokens += call.usage.output_tokens
            person.tokens_estimated = person.tokens_estimated or call.usage.estimated
            phase.input_tokens += call.usage.input_tokens
            phase.output_tokens += call.usage.output_tokens
        if call.cost_usd is not None:
            person.cost_usd = (person.cost_usd or 0.0) + call.cost_usd
            phase.cost_usd += call.cost_usd
        if call.ok and call.latency_ms is not None:
            person.latencies_ms.append(call.latency_ms)
        if call.first_token_ms is not None:
            person.first_token_ms.append(call.first_token_ms)
    for m in session.transcript:
        if m.status is MessageStatus.SKIPPED and m.participant_index is not None:
            people[m.participant_index].skipped += 1

    duration = None
    if session.calls:
        start = min(c.created_at.timestamp() - (c.latency_ms or 0) / 1000 for c in session.calls)
        end = max(c.created_at.timestamp() for c in session.calls)
        duration = round(end - start, 1)

    order = list(PHASE_NAMES)
    participants = [people[p.index] for p in session.participants]
    used = [p for p in participants if p.calls]
    return DebateMetrics(
        participants=participants,
        phases=sorted(phases.values(), key=lambda ph: order.index(ph.phase)),
        total_tokens=session.total_tokens,
        max_total_tokens=session.max_total_tokens,
        cost_usd=session.total_cost_usd,
        max_cost_usd=session.max_cost_usd,
        cost_complete=all(p.has_pricing for p in used),
        tokens_estimated=any(p.tokens_estimated for p in participants),
        calls=len(session.calls),
        failed_calls=sum(1 for c in session.calls if not c.ok),
        retries=sum(p.retries for p in participants),
        truncated=sum(p.truncated for p in participants),
        errors=dict(errors),
        duration_s=duration,
    )


def summarize_sessions(sessions: list[DebateSession]) -> dict[str, Any]:
    """App-wide totals across debates (used by the API's /metrics)."""
    by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0}
    )
    for session in sessions:
        for call in session.calls:
            row = by_model[call.model_id]
            row["calls"] += 1
            row["failed"] += 0 if call.ok else 1
            if call.usage:
                row["input_tokens"] += call.usage.input_tokens
                row["output_tokens"] += call.usage.output_tokens
            row["estimated_cost_usd"] += call.cost_usd or 0.0
    for row in by_model.values():
        row["estimated_cost_usd"] = round(row["estimated_cost_usd"], 6)
    return {
        "debates": len(sessions),
        "calls": sum(r["calls"] for r in by_model.values()),
        "failed_calls": sum(r["failed"] for r in by_model.values()),
        "total_tokens": sum(s.total_tokens for s in sessions),
        "estimated_cost_usd": round(sum(s.total_cost_usd for s in sessions), 6),
        "by_model": dict(by_model),
    }
