"""Debate sessions: state for one debate, plus a manager that keeps several at once.

Starting a new debate creates a new session; earlier sessions stay available.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from src.models.configuration import ReportPhase, TurnKind
from src.models.reports import ConsensusReport, EvaluationResult, PeerEvaluation
from src.models.schemas import DebateMessage, MessageStatus, Participant, TokenUsage
from src.prompts.prompt_manager import DebateContext
from src.providers.base import BaseProvider
from src.services.metrics import CallRecord, estimate_cost

logger = logging.getLogger(__name__)


class TurnCounter:
    """Enforces the chat limit: at most ``limit`` counted turns per participant.

    ``limit=None`` means no limit. Only turn kinds listed in ``counted`` use up the
    allowance (by default openings, rebuttals, final positions and follow-ups).
    """

    def __init__(self, participants: int, limit: int | None, counted: set[TurnKind]):
        self.limit = limit
        self.counted = set(counted)
        self.used = [0] * participants

    def counts(self, kind: TurnKind) -> bool:
        return kind in self.counted

    def remaining(self, index: int) -> int | None:
        return None if self.limit is None else max(self.limit - self.used[index], 0)

    def can_speak(self, index: int, kind: TurnKind) -> bool:
        if self.limit is None or not self.counts(kind):
            return True
        return self.used[index] < self.limit

    def record(self, index: int, kind: TurnKind) -> None:
        if self.counts(kind):
            self.used[index] += 1


class SessionStatus(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    OPENINGS_DONE = "openings_done"
    ROUNDS_DONE = "rounds_done"
    COMPLETED = "completed"  # final positions given; follow-ups still possible
    STOPPED = "stopped"
    CLOSED = "closed"


@dataclass(frozen=True)
class DebatePlan:
    """How many rounds will actually run, given the chat limit."""

    requested_rounds: int
    rounds: int
    turns_per_model: int | None  # None: no chat limit
    note: str | None = None  # shown to the user when the plan differs from the request


def plan_debate(requested_rounds: int, limit: int | None, counted: set[TurnKind]) -> DebatePlan:
    """Fit the debate into the chat limit.

    Every model gives one opening and one final position, and one rebuttal per
    round. When the chat limit is on, the opening and final position are reserved
    first (if they count) and the remaining turns go to rounds. Example: a limit
    of 5 with all turn kinds counted gives 1 opening + 3 rounds + 1 final position.
    Any turns left over stay available for follow-up questions.
    """
    if limit is None or TurnKind.REBUTTAL not in counted:
        return DebatePlan(requested_rounds, requested_rounds, limit)
    reserved = (TurnKind.OPENING in counted) + (TurnKind.FINAL_POSITION in counted)
    rounds = max(0, min(requested_rounds, limit - reserved))
    note = None
    if rounds < requested_rounds:
        note = (
            f"Chat limit is {limit} turns per model, so the debate runs {rounds} round(s) "
            f"instead of {requested_rounds}, keeping turns for the opening and final position."
        )
    left = limit - reserved - rounds
    if left > 0 and TurnKind.FOLLOW_UP in counted:
        extra = f"Each model has {left} turn(s) left for follow-up questions."
        note = f"{note} {extra}" if note else extra
    elif TurnKind.FOLLOW_UP in counted and rounds == requested_rounds:
        note = f"Chat limit is {limit} turns per model; no turns will be left for follow-up questions."
    return DebatePlan(requested_rounds, rounds, limit, note)


@dataclass
class FailedTurn:
    """What is needed to retry a turn that failed."""

    kind: TurnKind
    history: list[DebateMessage]
    instruction: str
    round: int | None = None
    keep_ids: frozenset[str] = frozenset()


@dataclass
class DebateSession:
    id: str
    context: DebateContext
    participants: list[Participant]
    providers: dict[int, BaseProvider]
    turn_counter: TurnCounter
    max_total_tokens: int
    stream: bool
    rounds: int  # rounds requested by the user
    plan: DebatePlan
    domain_id: str
    template_id: str
    peer_evaluation: bool = True
    final_consensus: bool = True
    synthesis_index: int = 0
    transcript: list[DebateMessage] = field(default_factory=list)
    evaluations: dict[int, PeerEvaluation] = field(default_factory=dict)  # by evaluator index
    evaluation_failures: dict[int, str] = field(default_factory=dict)
    evaluation: EvaluationResult | None = None  # aggregated scores and ranking
    consensus: ConsensusReport | None = None
    calls: list[CallRecord] = field(default_factory=list)  # every model call, failed ones included
    max_cost_usd: float | None = None  # optional estimated-cost limit for this debate
    failed_turns: dict[int, FailedTurn] = field(default_factory=dict)
    status: SessionStatus = SessionStatus.CREATED
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def total_tokens(self) -> int:
        return sum(c.usage.total_tokens for c in self.calls if c.usage)

    @property
    def total_cost_usd(self) -> float:
        """Estimated cost so far (models without pricing count as 0)."""
        return sum(c.cost_usd for c in self.calls if c.cost_usd is not None)

    def budget_problem(self) -> str | None:
        """Why no further model call may start, or None. Checked before each call, so one
        call that is already running can take the total slightly over a limit."""
        if self.total_tokens >= self.max_total_tokens:
            return f"The debate reached its token budget of {self.max_total_tokens:,} tokens."
        if self.max_cost_usd is not None and self.total_cost_usd >= self.max_cost_usd:
            return f"The debate reached its estimated cost limit of ${self.max_cost_usd:.2f}."
        return None

    def record_call(
        self,
        participant: Participant,
        phase: TurnKind | ReportPhase,
        *,
        ok: bool,
        usage: TokenUsage | None = None,
        **details: object,
    ) -> CallRecord:
        record = CallRecord(
            participant_index=participant.index,
            model_id=participant.model.id,
            phase=phase,
            ok=ok,
            usage=usage,
            cost_usd=estimate_cost(participant.model.pricing, usage),
            **details,  # type: ignore[arg-type]
        )
        self.calls.append(record)
        return record

    @property
    def token_budget_left(self) -> int:
        return max(self.max_total_tokens - self.total_tokens, 0)

    def add(self, message: DebateMessage) -> None:
        self.transcript.append(message)

    def messages_by(self, index: int, *, include_failed: bool = False) -> list[DebateMessage]:
        return [
            m
            for m in self.transcript
            if m.participant_index == index and (include_failed or m.status is MessageStatus.OK)
        ]

    async def close(self) -> None:
        for provider in self.providers.values():
            try:
                await provider.aclose()
            except Exception:  # noqa: BLE001 - closing should never crash the app
                logger.exception("error closing provider for %s", provider.model_id)
        self.status = SessionStatus.CLOSED


class SessionManager:
    """Keeps every debate session of the current app run."""

    def __init__(self) -> None:
        self._sessions: dict[str, DebateSession] = {}
        self.active_id: str | None = None

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def add(self, session: DebateSession) -> DebateSession:
        self._sessions[session.id] = session
        self.active_id = session.id
        logger.info("session %s created (%d sessions kept)", session.id, len(self._sessions))
        return session

    def get(self, session_id: str) -> DebateSession:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise KeyError(f"no debate session with id '{session_id}'") from None

    @property
    def active(self) -> DebateSession | None:
        return self._sessions.get(self.active_id) if self.active_id else None

    def list(self) -> list[DebateSession]:
        return sorted(self._sessions.values(), key=lambda s: s.created_at)

    def activate(self, session_id: str) -> DebateSession:
        session = self.get(session_id)
        self.active_id = session_id
        return session

    async def close(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session:
            await session.close()
        if self.active_id == session_id:
            self.active_id = None

    async def close_all(self) -> None:
        for session_id in list(self._sessions):
            await self.close(session_id)
