"""Peer evaluation: each participant scores the other two, then scores are aggregated.

Evaluations run concurrently. Each evaluator sees the debate from its own point of
view (all final positions are always kept in context) and must return JSON that
passes :func:`validate_peer_evaluation`. An evaluator that fails is reported as
failed; its scores are left out, never invented.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from src.config.config_loader import AppConfig
from src.models.configuration import Capability, ReportPhase, TurnKind
from src.models.reports import (
    EvaluationResult,
    PeerEvaluation,
    aggregate_evaluations,
    peer_evaluation_format,
    validate_peer_evaluation,
)
from src.models.schemas import (
    DebateEvent,
    EventType,
    LLMRequest,
    LLMResponse,
    Participant,
    TokenUsage,
)
from src.orchestration.conversation_manager import ConversationManager
from src.orchestration.structured_output import (
    StructuredOutputError,
    combine_usage,
    request_structured,
)
from src.prompts.prompt_manager import PromptManager
from src.providers.base import ProviderError
from src.services.session_manager import DebateSession

logger = logging.getLogger(__name__)

PHASE = ReportPhase.PEER_EVALUATION


def report_temperature(participant: Participant, wanted: float | None) -> float | None:
    """A low, model-allowed temperature for structured reports (None if the model takes none)."""
    if wanted is None or not participant.model.supports(Capability.TEMPERATURE):
        return None
    t = participant.model.temperature
    return min(max(wanted, t.min), t.max)


def report_max_tokens(participant: Participant, wanted: int) -> int:
    return min(wanted, participant.model.limits.max_output_tokens_cap)


def record_success(
    session: DebateSession, participant: Participant, phase: ReportPhase, responses: list[LLMResponse]
) -> TokenUsage | None:
    """Record a structured-report call (all its repair requests together); returns the combined usage."""
    usage = combine_usage(responses)
    session.record_call(
        participant, phase, ok=True, usage=usage,
        latency_ms=sum(r.latency_ms for r in responses),
        attempts=sum(r.attempts for r in responses),
        truncated=any(r.truncated for r in responses),
    )
    return usage


def record_failure(session: DebateSession, participant: Participant, phase: ReportPhase, exc: Exception) -> None:
    """Record a failed report call. Tokens spent on unusable replies still count."""
    responses = exc.responses if isinstance(exc, StructuredOutputError) else []
    attempts = sum(r.attempts for r in responses) or getattr(exc, "attempts", 1)
    session.record_call(
        participant, phase, ok=False, usage=combine_usage(responses) if responses else None,
        latency_ms=sum(r.latency_ms for r in responses) or None,
        attempts=attempts, error_type=type(exc).__name__,
    )


class DebateEvaluator:
    def __init__(self, config: AppConfig, prompts: PromptManager, conversation: ConversationManager):
        self.settings = config.debate_settings.evaluation
        self.prompts = prompts
        self.conversation = conversation

    def _instruction(self, session: DebateSession, evaluator: Participant) -> tuple[str, str]:
        others = [p.display_name for p in session.participants if p.index != evaluator.index]
        json_format = peer_evaluation_format(self.settings, others)
        dimensions = "\n".join(
            f"- {d.id}: {d.label}" + (f" ({d.description})" if d.description else "") for d in self.settings.dimensions
        )
        criteria = session.context.evaluation_criteria
        criteria_text = (
            "Also weigh these domain-specific criteria in your scores and reasoning: " + "; ".join(criteria) + ".\n"
            if criteria
            else ""
        )
        template = self.prompts.prompts.reports.peer_evaluation
        values = {
            **self.prompts.participant_values(evaluator, session.participants, session.context),
            "topic": session.context.topic,
            "others": " and ".join(others),
            "dimensions": dimensions,
            "criteria": criteria_text,
            "score_min": self.settings.score_min,
            "score_max": self.settings.score_max,
            "json_format": json_format,
        }
        return template.format(**values), json_format

    async def _evaluate_one(self, session: DebateSession, evaluator: Participant) -> AsyncIterator[DebateEvent]:
        def event(type_: EventType, **kw: object) -> DebateEvent:
            return DebateEvent(type=type_, session_id=session.id, phase=PHASE, participant_index=evaluator.index, **kw)

        problem = session.budget_problem()
        if problem:
            session.evaluation_failures[evaluator.index] = f"Not run: {problem}"
            yield event(EventType.TURN_SKIPPED, detail=problem)
            return

        yield event(EventType.TURN_STARTED)
        instruction, json_format = self._instruction(session, evaluator)
        finals = frozenset(m.id for m in session.transcript if m.kind is TurnKind.FINAL_POSITION and m.is_model_text)
        request = LLMRequest(
            messages=self.conversation.build_messages(
                evaluator, session.participants, session.context, session.transcript, instruction, finals
            ),
            max_output_tokens=report_max_tokens(evaluator, self.settings.max_output_tokens),
            temperature=report_temperature(evaluator, self.settings.temperature),
            json_mode=True,
        )

        def parse(raw: dict) -> PeerEvaluation:
            return validate_peer_evaluation(raw, evaluator, session.participants, self.settings)

        try:
            result, responses = await request_structured(
                session.providers[evaluator.index],
                request,
                parse,
                repair_template=self.prompts.prompts.reports.json_repair,
                json_format=json_format,
                repair_attempts=self.settings.json_repair_attempts,
            )
        except Exception as exc:  # noqa: BLE001 - reported as a failed evaluation, never invented
            record_failure(session, evaluator, PHASE, exc)
            if isinstance(exc, ProviderError):
                session.evaluation_failures[evaluator.index] = f"{exc.user_message} ({exc})"
                logger.warning("session=%s evaluation by %s failed: %s", session.id, evaluator.display_name, exc)
                detail = exc.user_message
            else:
                logger.exception("session=%s evaluation by %s: unexpected error", session.id, evaluator.display_name)
                session.evaluation_failures[evaluator.index] = "Unexpected error; details are in the log."
                detail = session.evaluation_failures[evaluator.index]
            yield event(EventType.TURN_FAILED, detail=detail)
            return

        usage = record_success(session, evaluator, PHASE, responses)
        evaluation = result.model_copy(update={"usage": usage, "attempts": len(responses)})
        session.evaluations[evaluator.index] = evaluation
        session.evaluation_failures.pop(evaluator.index, None)
        names = {p.index: p.display_name for p in session.participants}
        summary = ", ".join(
            f"{names[i]} {a.average:.1f}" for i, a in sorted(evaluation.assessments.items())
        )
        yield event(EventType.TURN_COMPLETED, detail=f"{evaluator.display_name} scored: {summary}")

    def jobs(self, session: DebateSession, indexes: list[int]) -> list[AsyncIterator[DebateEvent]]:
        return [self._evaluate_one(session, session.participants[i]) for i in indexes]

    def aggregate(self, session: DebateSession) -> EvaluationResult:
        result = aggregate_evaluations(
            dict(session.evaluations), dict(session.evaluation_failures), session.participants, self.settings
        )
        session.evaluation = result
        return result
