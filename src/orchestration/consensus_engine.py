"""The final consensus report, written by the chosen synthesis participant acting as moderator.

The synthesis model gets the debate transcript (the topic and every final position
are always included) but not the peer scores, so the recommended solution is judged
on its merits rather than on who debated best. The report must say whether the
participants genuinely agreed or whether the recommendation is the moderator's own.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from src.config.config_loader import AppConfig
from src.models.configuration import ReportPhase, TurnKind
from src.models.reports import ConsensusReport, consensus_format, validate_consensus
from src.models.schemas import (
    ChatMessage,
    DebateEvent,
    DebateMessage,
    EventType,
    LLMRequest,
    MessageStatus,
    Role,
    SpeakerType,
    estimate_tokens,
)
from src.orchestration.conversation_manager import ConversationManager
from src.orchestration.debate_evaluator import (
    record_failure,
    record_success,
    report_max_tokens,
    report_temperature,
)
from src.orchestration.structured_output import request_structured
from src.prompts.prompt_manager import PromptManager
from src.providers.base import ProviderError
from src.services.session_manager import DebateSession

logger = logging.getLogger(__name__)

PHASE = ReportPhase.CONSENSUS


class ConsensusEngine:
    def __init__(self, config: AppConfig, prompts: PromptManager, conversation: ConversationManager):
        self.settings = config.debate_settings.evaluation
        self.prompts = prompts
        self.conversation = conversation

    def build_request(self, session: DebateSession) -> tuple[LLMRequest, str]:
        synthesis = session.participants[session.synthesis_index]
        roster = ", ".join(self.prompts.participant_label(p) for p in session.participants)
        names = [p.display_name for p in session.participants]
        json_format = consensus_format(names)
        criteria = session.context.evaluation_criteria
        criteria_text = ("Domain criteria to consider: " + "; ".join(criteria) + ".\n") if criteria else ""
        reports = self.prompts.prompts.reports

        system = reports.consensus_system.format(
            display_name=synthesis.display_name,
            model_name=synthesis.model.display_name,
            domain_name=session.context.domain_name,
            roster=roster,
        )
        values = {"topic": session.context.topic, "roster": roster, "criteria": criteria_text, "json_format": json_format}
        skeleton = reports.consensus.format(transcript="", **values)
        budget = synthesis.settings.max_input_tokens - estimate_tokens(system) - estimate_tokens(skeleton) - 50
        finals = frozenset(m.id for m in session.transcript if m.kind is TurnKind.FINAL_POSITION and m.is_model_text)
        transcript = self.conversation.render_transcript(session.participants, session.transcript, budget, finals)
        request = LLMRequest(
            messages=[
                ChatMessage(role=Role.SYSTEM, content=system),
                ChatMessage(role=Role.USER, content=reports.consensus.format(transcript=transcript, **values)),
            ],
            max_output_tokens=report_max_tokens(synthesis, self.settings.consensus_max_output_tokens),
            temperature=report_temperature(synthesis, self.settings.temperature),
            json_mode=True,
        )
        return request, json_format

    async def run(self, session: DebateSession) -> AsyncIterator[DebateEvent]:
        synthesis = session.participants[session.synthesis_index]

        def event(type_: EventType, **kw: object) -> DebateEvent:
            return DebateEvent(type=type_, session_id=session.id, phase=PHASE, participant_index=synthesis.index, **kw)

        problem = session.budget_problem()
        if problem:
            message = DebateMessage(
                speaker=SpeakerType.PARTICIPANT,
                display_name=synthesis.display_name,
                content=f"The consensus report was not written: {problem}",
                participant_index=synthesis.index,
                model_id=synthesis.model.id,
                kind=PHASE,
                status=MessageStatus.SKIPPED,
            )
            session.add(message)
            yield event(EventType.TURN_SKIPPED, message=message, detail=problem)
            return

        yield event(EventType.TURN_STARTED)
        request, json_format = self.build_request(session)

        def parse(raw: dict) -> ConsensusReport:
            return validate_consensus(raw, session.context.topic, synthesis, session.participants)

        try:
            report, responses = await request_structured(
                session.providers[synthesis.index],
                request,
                parse,
                repair_template=self.prompts.prompts.reports.json_repair,
                json_format=json_format,
                repair_attempts=self.settings.json_repair_attempts,
            )
        except Exception as exc:  # noqa: BLE001 - shown as a failed report, never invented
            record_failure(session, synthesis, PHASE, exc)
            if isinstance(exc, ProviderError):
                logger.warning("session=%s consensus by %s failed: %s", session.id, synthesis.display_name, exc)
                reason = exc.user_message
            else:
                logger.exception("session=%s consensus by %s: unexpected error", session.id, synthesis.display_name)
                reason = "something unexpected went wrong; details are in the log."
            message = DebateMessage(
                speaker=SpeakerType.PARTICIPANT,
                display_name=synthesis.display_name,
                content=f"The consensus report could not be written: {reason}",
                participant_index=synthesis.index,
                model_id=synthesis.model.id,
                kind=PHASE,
                status=MessageStatus.ERROR,
                error_type=type(exc).__name__,
            )
            session.add(message)
            yield event(EventType.TURN_FAILED, message=message, detail=str(exc) or type(exc).__name__)
            return

        usage = record_success(session, synthesis, PHASE, responses)
        report = report.model_copy(update={"usage": usage, "attempts": len(responses)})
        session.consensus = report
        names = {p.index: p.display_name for p in session.participants}
        message = DebateMessage(
            speaker=SpeakerType.PARTICIPANT,
            display_name=synthesis.display_name,
            content=report.to_markdown(names),
            participant_index=synthesis.index,
            model_id=synthesis.model.id,
            kind=PHASE,
            usage=usage,
            latency_ms=sum(r.latency_ms for r in responses),
        )
        session.add(message)
        yield event(EventType.TURN_COMPLETED, message=message)
