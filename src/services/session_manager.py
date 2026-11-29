"""Debate sessions: state for one debate, plus a manager that keeps several at once.

Starting a new debate creates a new session; earlier sessions stay available.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from src.models.configuration import TurnKind
from src.models.schemas import DebateMessage, MessageStatus, Participant
from src.prompts.prompt_manager import DebateContext
from src.providers.base import BaseProvider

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
    STOPPED = "stopped"
    CLOSED = "closed"


@dataclass
class FailedTurn:
    """What is needed to retry a turn that failed."""

    kind: TurnKind
    history: list[DebateMessage]
    instruction: str
    round: int | None = None


@dataclass
class DebateSession:
    id: str
    context: DebateContext
    participants: list[Participant]
    providers: dict[int, BaseProvider]
    turn_counter: TurnCounter
    max_total_tokens: int
    stream: bool
    rounds: int
    domain_id: str
    template_id: str
    transcript: list[DebateMessage] = field(default_factory=list)
    failed_turns: dict[int, FailedTurn] = field(default_factory=dict)
    status: SessionStatus = SessionStatus.CREATED
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def total_tokens(self) -> int:
        return sum(m.usage.total_tokens for m in self.transcript if m.usage)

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
