"""The debate engine: setup, opening arguments, debate rounds, final positions and follow-ups.

The engine is UI-agnostic: it yields :class:`DebateEvent` objects that a Streamlit
page, a FastAPI endpoint or a CLI can render as they arrive.

- Opening arguments run concurrently on the same snapshot (the topic only), so no
  model sees another's opening before writing its own.
- Debate rounds are sequential in a fixed speaking order; each model sees the
  transcript as it stands when its turn starts.
- Final positions run concurrently on the transcript as it stands after the last
  round, so no model's final position anchors another's. Each model's own opening
  is always kept in its context so it can say what changed.
- Follow-up messages from the user go to all three models in speaking order.

Every phase is bounded (rounds, chat limit, token budget), so a debate cannot loop.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing

from pydantic import BaseModel, ConfigDict, Field

from src.config.config_loader import AppConfig, resolve_generation_settings
from src.models.configuration import (
    CustomDomainInput,
    ParticipantOverrides,
    ReportPhase,
    TurnKind,
)
from src.models.schemas import (
    DebateEvent,
    DebateMessage,
    EventType,
    LLMRequest,
    LLMResponse,
    MessageStatus,
    Participant,
    SpeakerType,
)
from src.orchestration.consensus_engine import ConsensusEngine
from src.orchestration.conversation_manager import ConversationManager
from src.orchestration.debate_evaluator import DebateEvaluator
from src.prompts.prompt_manager import DebateContext, PromptManager
from src.providers.base import BaseProvider, ProviderError
from src.providers.provider_factory import build_provider
from src.services.session_manager import (
    DebateSession,
    FailedTurn,
    SessionManager,
    SessionStatus,
    TurnCounter,
    plan_debate,
)

logger = logging.getLogger(__name__)

ProviderBuilder = Callable[[AppConfig, str], BaseProvider]


class DebateSetupError(ValueError):
    """The user's debate choices are invalid. The message is safe to show in the UI."""


class DebateSetup(BaseModel):
    """Everything the user chooses before a debate starts."""

    model_config = ConfigDict(extra="forbid")

    domain_id: str
    template_id: str | None = None  # None: the domain's first template
    custom_domain: CustomDomainInput | None = None
    model_ids: list[str]
    personality_ids: list[str] | None = None  # None: default assignment from personalities.json
    participant_overrides: list[ParticipantOverrides] | None = None
    rounds: int | None = None
    turn_limit_enabled: bool | None = None  # None: use debate_settings.json
    max_turns_per_model: int | None = None
    stream: bool | None = None
    peer_evaluation: bool | None = None  # None: use debate_settings.json
    final_consensus: bool | None = None
    synthesis_participant: int | None = Field(default=None, ge=0, le=2)  # which participant writes the report
    max_cost_usd: float | None = Field(default=None, gt=0)  # None: use debate_settings.json (may be no limit)


class DebateEngine:
    def __init__(
        self,
        config: AppConfig,
        sessions: SessionManager | None = None,
        provider_builder: ProviderBuilder | None = None,
    ):
        self.config = config
        self.sessions = sessions or SessionManager()
        self._build_provider = provider_builder or (lambda cfg, model_id: build_provider(cfg, model_id))
        self.prompts = PromptManager(config.prompts)
        self.conversation = ConversationManager(self.prompts)
        self.evaluator = DebateEvaluator(config, self.prompts, self.conversation)
        self.consensus = ConsensusEngine(config, self.prompts, self.conversation)

    # =================================================================== #
    # Initialisation
    # =================================================================== #
    def start_debate(self, setup: DebateSetup, topic: str) -> DebateSession:
        """Validate the setup and create a session. Makes no model calls.

        Raises :class:`DebateSetupError` for invalid choices and ``ConfigError`` when a
        selected model's API key is missing.
        """
        settings = self.config.debate_settings
        topic = topic.strip()
        if not topic:
            raise DebateSetupError("Please enter a topic or question.")

        context, template_id = self._resolve_context(setup, topic)

        try:
            models = self.config.validate_participants(setup.model_ids)
        except ValueError as exc:
            raise DebateSetupError(str(exc)) from exc

        personality_ids = setup.personality_ids or list(self.config.personalities_file.default_assignment)
        if len(personality_ids) != len(models):
            raise DebateSetupError(f"assign exactly {len(models)} personalities")
        try:
            personalities = [self.config.get_personality(pid) for pid in personality_ids]
        except KeyError as exc:
            raise DebateSetupError(exc.args[0]) from exc

        overrides = setup.participant_overrides or [ParticipantOverrides() for _ in models]
        if len(overrides) != len(models):
            raise DebateSetupError(f"give settings for exactly {len(models)} participants")

        rounds = setup.rounds if setup.rounds is not None else settings.rounds.default
        if not settings.rounds.min <= rounds <= settings.rounds.max:
            raise DebateSetupError(f"rounds must be between {settings.rounds.min} and {settings.rounds.max}")

        limit_cfg = settings.turn_limit
        limit_on = setup.turn_limit_enabled if setup.turn_limit_enabled is not None else limit_cfg.enabled
        limit = setup.max_turns_per_model if setup.max_turns_per_model is not None else limit_cfg.max_turns_per_model
        if limit_on and not limit_cfg.min <= limit <= limit_cfg.max:
            raise DebateSetupError(f"chat limit must be between {limit_cfg.min} and {limit_cfg.max}")

        participants = [
            Participant(
                index=i,
                display_name=settings.participants.display_names[i],
                model=model,
                personality=personalities[i],
                settings=resolve_generation_settings(model, settings.generation_overrides, overrides[i]),
            )
            for i, model in enumerate(models)
        ]

        # Build providers last: this is where missing API keys are reported.
        providers = {p.index: self._build_provider(self.config, p.model.id) for p in participants}

        counter = TurnCounter(len(participants), limit if limit_on else None, set(limit_cfg.counts))
        session = DebateSession(
            id=self.sessions.new_id(),
            context=context,
            participants=participants,
            providers=providers,
            turn_counter=counter,
            max_total_tokens=settings.reliability.max_total_tokens_per_debate,
            max_cost_usd=(
                setup.max_cost_usd if setup.max_cost_usd is not None
                else settings.reliability.max_estimated_cost_usd_per_debate
            ),
            stream=setup.stream if setup.stream is not None else settings.streaming.enabled,
            rounds=rounds,
            plan=plan_debate(rounds, counter.limit, counter.counted),
            domain_id=setup.domain_id,
            template_id=template_id,
            peer_evaluation=setup.peer_evaluation if setup.peer_evaluation is not None else settings.phases.peer_evaluation,
            final_consensus=setup.final_consensus if setup.final_consensus is not None else settings.phases.final_consensus,
            synthesis_index=(
                setup.synthesis_participant
                if setup.synthesis_participant is not None
                else settings.phases.synthesis_participant
            ),
        )
        session.add(DebateMessage(speaker=SpeakerType.USER, display_name=self.prompts.user_label, content=topic))
        for p in participants:
            for note in p.settings.adjustments:
                logger.info("session=%s %s: %s", session.id, p.display_name, note)
        logger.info(
            "session=%s started: domain=%s template=%s models=%s rounds=%d chat_limit=%s",
            session.id,
            setup.domain_id,
            template_id,
            [p.model.id for p in participants],
            rounds,
            limit if limit_on else "off",
        )
        return self.sessions.add(session)

    def _resolve_context(self, setup: DebateSetup, topic: str) -> tuple[DebateContext, str]:
        try:
            domain = self.config.get_domain(setup.domain_id)
        except KeyError as exc:
            raise DebateSetupError(exc.args[0]) from exc
        template_id = setup.template_id or domain.prompt_templates[0].id
        try:
            template = domain.get_template(template_id)
        except KeyError as exc:
            raise DebateSetupError(exc.args[0]) from exc

        if domain.is_custom:
            if setup.custom_domain is None:
                raise DebateSetupError("enter a name and instructions for your custom domain")
            custom = setup.custom_domain
            return (
                DebateContext(
                    domain_name=custom.name,
                    domain_instructions=custom.instructions,
                    template_name=template.name,
                    template_instructions=template.instructions,
                    topic=topic,
                    evaluation_criteria=list(custom.evaluation_criteria),
                ),
                template_id,
            )
        return (
            DebateContext(
                domain_name=domain.display_name,
                domain_instructions=domain.default_instructions,
                template_name=template.name,
                template_instructions=template.instructions,
                topic=topic,
                evaluation_criteria=list(domain.evaluation_criteria),
            ),
            template_id,
        )

    # =================================================================== #
    # Whole debate
    # =================================================================== #
    async def run_debate(self, session: DebateSession) -> AsyncIterator[DebateEvent]:
        """Openings, rounds, final positions, then (if enabled) peer evaluation and the consensus report."""
        async with aclosing(self.run_openings(session)) as events:
            async for event in events:
                yield event
        if session.status is not SessionStatus.OPENINGS_DONE:
            return
        async with aclosing(self.run_rounds(session)) as events:
            async for event in events:
                yield event
        if session.status is not SessionStatus.ROUNDS_DONE:
            return
        async with aclosing(self.run_final_positions(session)) as events:
            async for event in events:
                yield event
        if session.status is not SessionStatus.COMPLETED:
            return
        if session.peer_evaluation:
            async with aclosing(self.run_peer_evaluation(session)) as events:
                async for event in events:
                    yield event
        if session.final_consensus and session.status is SessionStatus.COMPLETED:
            async with aclosing(self.run_consensus(session)) as events:
                async for event in events:
                    yield event

    # =================================================================== #
    # Phases
    # =================================================================== #
    async def run_openings(self, session: DebateSession) -> AsyncIterator[DebateEvent]:
        """Run all opening arguments concurrently and yield events as they happen.

        If the caller stops iterating (for example a Stop button), unfinished
        requests are cancelled and the session is marked stopped.
        """
        self._require_status(session, SessionStatus.CREATED)
        async with aclosing(self._concurrent_phase(session, TurnKind.OPENING, SessionStatus.OPENINGS_DONE)) as events:
            async for event in events:
                yield event

    async def run_rounds(self, session: DebateSession) -> AsyncIterator[DebateEvent]:
        """Run the planned debate rounds, one participant at a time in speaking order."""
        self._require_status(session, SessionStatus.OPENINGS_DONE)
        total = session.plan.rounds
        session.status = SessionStatus.RUNNING
        finished = False
        try:
            yield DebateEvent(
                type=EventType.PHASE_STARTED, session_id=session.id, phase=TurnKind.REBUTTAL, detail=session.plan.note
            )
            for round_number in range(1, total + 1):
                spoke = False
                for participant in session.participants:
                    instruction = self.prompts.phase_instruction(
                        TurnKind.REBUTTAL,
                        participant,
                        session.participants,
                        session.context,
                        round=round_number,
                        total_rounds=total,
                    )
                    turn = self._run_turn(
                        session, participant, TurnKind.REBUTTAL, list(session.transcript), instruction, round_number
                    )
                    async with aclosing(turn) as events:
                        async for event in events:
                            spoke = spoke or event.type is EventType.TURN_COMPLETED
                            yield event
                if not spoke:
                    logger.warning("session=%s round %d produced no replies; ending rounds early", session.id, round_number)
                    break
            finished = True
        finally:
            session.status = SessionStatus.ROUNDS_DONE if finished else SessionStatus.STOPPED
        yield DebateEvent(type=EventType.PHASE_COMPLETED, session_id=session.id, phase=TurnKind.REBUTTAL)

    async def run_final_positions(self, session: DebateSession) -> AsyncIterator[DebateEvent]:
        """Ask every model for its final position, concurrently, on the same transcript."""
        self._require_status(session, SessionStatus.ROUNDS_DONE)
        async with aclosing(self._concurrent_phase(session, TurnKind.FINAL_POSITION, SessionStatus.COMPLETED)) as events:
            async for event in events:
                yield event

    async def run_peer_evaluation(
        self, session: DebateSession, only: list[int] | None = None
    ) -> AsyncIterator[DebateEvent]:
        """Each participant scores the other two (concurrently); then scores are aggregated.

        ``only`` re-runs just those evaluators (used to retry a failed evaluation).
        Evaluation calls do not count toward the chat limit.
        """
        self._require_status(session, SessionStatus.COMPLETED)
        indexes = only if only is not None else [p.index for p in session.participants]
        session.status = SessionStatus.RUNNING
        finished = False
        try:
            yield DebateEvent(type=EventType.PHASE_STARTED, session_id=session.id, phase=ReportPhase.PEER_EVALUATION)
            async with aclosing(_merge(self.evaluator.jobs(session, indexes))) as events:
                async for event in events:
                    yield event
            result = self.evaluator.aggregate(session)
            finished = True
        finally:
            session.status = SessionStatus.COMPLETED if finished else SessionStatus.STOPPED
        winner = (
            session.participants[result.winner_index].display_name
            if result.winner_index is not None
            else ("tie: " + ", ".join(session.participants[i].display_name for i in result.tied_indices))
            if result.tied_indices
            else "none (no evaluations succeeded)"
        )
        yield DebateEvent(
            type=EventType.PHASE_COMPLETED,
            session_id=session.id,
            phase=ReportPhase.PEER_EVALUATION,
            detail=f"Peer evaluation winner: {winner}",
        )

    async def retry_evaluation(self, session: DebateSession, evaluator_index: int) -> AsyncIterator[DebateEvent]:
        if evaluator_index not in session.evaluation_failures:
            raise DebateSetupError(f"participant {evaluator_index} has no failed evaluation to retry")
        async with aclosing(self.run_peer_evaluation(session, only=[evaluator_index])) as events:
            async for event in events:
                yield event

    async def run_consensus(self, session: DebateSession) -> AsyncIterator[DebateEvent]:
        """Have the synthesis participant write the final report. Can be re-run if it failed."""
        self._require_status(session, SessionStatus.COMPLETED)
        session.status = SessionStatus.RUNNING
        finished = False
        try:
            yield DebateEvent(type=EventType.PHASE_STARTED, session_id=session.id, phase=ReportPhase.CONSENSUS)
            async with aclosing(self.consensus.run(session)) as events:
                async for event in events:
                    yield event
            finished = True
        finally:
            session.status = SessionStatus.COMPLETED if finished else SessionStatus.STOPPED
        yield DebateEvent(type=EventType.PHASE_COMPLETED, session_id=session.id, phase=ReportPhase.CONSENSUS)

    async def send_message(self, session: DebateSession, text: str) -> AsyncIterator[DebateEvent]:
        """Add a user message (follow-up, extra context, a challenge) and let each model reply in turn."""
        text = text.strip()
        if not text:
            raise DebateSetupError("Please enter a message.")
        if session.status in (SessionStatus.RUNNING, SessionStatus.CLOSED):
            raise DebateSetupError(f"cannot send a message while the debate is {session.status.value}")
        previous = session.status
        session.add(DebateMessage(speaker=SpeakerType.USER, display_name=self.prompts.user_label, content=text))
        session.status = SessionStatus.RUNNING
        finished = False
        try:
            yield DebateEvent(type=EventType.PHASE_STARTED, session_id=session.id, phase=TurnKind.FOLLOW_UP)
            for participant in session.participants:
                instruction = self.prompts.phase_instruction(
                    TurnKind.FOLLOW_UP, participant, session.participants, session.context
                )
                turn = self._run_turn(session, participant, TurnKind.FOLLOW_UP, list(session.transcript), instruction)
                async with aclosing(turn) as events:
                    async for event in events:
                        yield event
            finished = True
        finally:
            session.status = previous if finished else SessionStatus.STOPPED
        yield DebateEvent(type=EventType.PHASE_COMPLETED, session_id=session.id, phase=TurnKind.FOLLOW_UP)

    async def retry_turn(self, session: DebateSession, participant_index: int) -> AsyncIterator[DebateEvent]:
        """Retry a participant's last failed turn with exactly the context it had before."""
        if session.status is SessionStatus.RUNNING:
            raise DebateSetupError("wait for the current step to finish before retrying")
        failed = session.failed_turns.pop(participant_index, None)
        if failed is None:
            raise DebateSetupError(f"participant {participant_index} has no failed turn to retry")
        participant = session.participants[participant_index]
        turn = self._run_turn(
            session, participant, failed.kind, failed.history, failed.instruction, failed.round, failed.keep_ids
        )
        async with aclosing(turn) as events:
            async for event in events:
                yield event

    # =================================================================== #
    # Helpers
    # =================================================================== #
    @staticmethod
    def _require_status(session: DebateSession, expected: SessionStatus) -> None:
        if session.status is not expected:
            raise DebateSetupError(
                f"this step needs the debate to be '{expected.value}', but it is '{session.status.value}'"
            )

    async def _concurrent_phase(
        self, session: DebateSession, kind: TurnKind, done_status: SessionStatus
    ) -> AsyncIterator[DebateEvent]:
        session.status = SessionStatus.RUNNING
        snapshot = list(session.transcript)  # everyone answers the same transcript
        yield DebateEvent(type=EventType.PHASE_STARTED, session_id=session.id, phase=kind)

        jobs = []
        for participant in session.participants:
            instruction = self.prompts.phase_instruction(kind, participant, session.participants, session.context)
            keep = frozenset(m.id for m in session.messages_by(participant.index) if m.kind is TurnKind.OPENING)
            jobs.append(self._run_turn(session, participant, kind, snapshot, instruction, keep_ids=keep))

        finished = False
        try:
            async with aclosing(_merge(jobs)) as events:
                async for event in events:
                    yield event
            finished = True
        finally:
            session.status = done_status if finished else SessionStatus.STOPPED
        yield DebateEvent(type=EventType.PHASE_COMPLETED, session_id=session.id, phase=kind)

    # =================================================================== #
    # One turn
    # =================================================================== #
    async def _run_turn(
        self,
        session: DebateSession,
        participant: Participant,
        kind: TurnKind,
        history: list[DebateMessage],
        instruction: str,
        round_number: int | None = None,
        keep_ids: frozenset[str] = frozenset(),
    ) -> AsyncIterator[DebateEvent]:
        index = participant.index

        def event(type_: EventType, **kw: object) -> DebateEvent:
            return DebateEvent(type=type_, session_id=session.id, phase=kind, participant_index=index, **kw)

        skip_reason = None
        if not session.turn_counter.can_speak(index, kind):
            skip_reason = f"{participant.display_name} has used all {session.turn_counter.limit} turns allowed by the chat limit."
        else:
            skip_reason = session.budget_problem()
        if skip_reason:
            message = self._notice(participant, kind, round_number, MessageStatus.SKIPPED, skip_reason)
            session.add(message)
            yield event(EventType.TURN_SKIPPED, message=message, detail=skip_reason)
            return

        yield event(EventType.TURN_STARTED)
        request = LLMRequest(
            messages=self.conversation.build_messages(
                participant, session.participants, session.context, history, instruction, keep_ids
            ),
            max_output_tokens=participant.settings.max_output_tokens,
            temperature=participant.settings.temperature,
        )
        provider = session.providers[index]
        started = time.perf_counter()
        first_token_ms: float | None = None
        try:
            response: LLMResponse | None = None
            if session.stream:
                async for chunk in provider.stream(request):
                    if chunk.delta:
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - started) * 1000
                        yield event(EventType.TOKEN, delta=chunk.delta)
                    if chunk.done:
                        response = chunk.response
            else:
                response = await provider.generate(request)
            if response is None:
                raise ProviderError("the stream ended without a final response", model_id=participant.model.id)
        except Exception as exc:  # noqa: BLE001 - one failing model must not stop the others
            if not isinstance(exc, ProviderError):
                logger.exception("session=%s %s %s: unexpected error", session.id, participant.display_name, kind.value)
                text, attempts = "Something unexpected went wrong with this reply. Details are in the log.", 1
            else:
                text, attempts = exc.user_message, exc.attempts
                if attempts > 1:
                    text += f" (gave up after {attempts} attempts)"
                logger.warning("session=%s %s %s failed: %s", session.id, participant.display_name, kind.value, exc)
            session.failed_turns[index] = FailedTurn(kind, history, instruction, round_number, keep_ids)
            session.record_call(
                participant, kind, ok=False, attempts=attempts, error_type=type(exc).__name__,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
            message = self._notice(participant, kind, round_number, MessageStatus.ERROR, text, error_type=type(exc).__name__)
            session.add(message)
            yield event(EventType.TURN_FAILED, message=message, detail=str(exc) or type(exc).__name__)
            return

        session.turn_counter.record(index, kind)
        record = session.record_call(
            participant, kind, ok=True, usage=response.usage, latency_ms=response.latency_ms,
            first_token_ms=first_token_ms, attempts=response.attempts, truncated=response.truncated,
        )
        logger.info(
            "session=%s %s %s ok: tokens_in=%d tokens_out=%d cost_usd=%s latency_ms=%.0f attempts=%d%s",
            session.id, participant.display_name, kind.value, response.usage.input_tokens,
            response.usage.output_tokens, "n/a" if record.cost_usd is None else f"{record.cost_usd:.6f}",
            response.latency_ms, response.attempts, " truncated" if response.truncated else "",
        )
        message = DebateMessage(
            speaker=SpeakerType.PARTICIPANT,
            display_name=participant.display_name,
            content=response.text,
            participant_index=index,
            model_id=participant.model.id,
            kind=kind,
            round=round_number,
            usage=response.usage,
            latency_ms=response.latency_ms,
            truncated=response.truncated,
        )
        session.add(message)
        yield event(EventType.TURN_COMPLETED, message=message)

    @staticmethod
    def _notice(
        participant: Participant,
        kind: TurnKind,
        round_number: int | None,
        status: MessageStatus,
        text: str,
        error_type: str | None = None,
    ) -> DebateMessage:
        return DebateMessage(
            speaker=SpeakerType.PARTICIPANT,
            display_name=participant.display_name,
            content=text,
            participant_index=participant.index,
            model_id=participant.model.id,
            kind=kind,
            round=round_number,
            status=status,
            error_type=error_type,
        )


_DONE = object()


async def _merge(generators: list[AsyncIterator[DebateEvent]]) -> AsyncIterator[DebateEvent]:
    """Run several event generators concurrently and yield their events as they arrive."""
    queue: asyncio.Queue[object] = asyncio.Queue()

    async def pump(gen: AsyncIterator[DebateEvent]) -> None:
        try:
            async for item in gen:
                await queue.put(item)
        finally:
            await queue.put(_DONE)

    tasks = [asyncio.create_task(pump(g)) for g in generators]
    remaining = len(tasks)
    try:
        while remaining:
            item = await queue.get()
            if item is _DONE:
                remaining -= 1
                continue
            yield item  # type: ignore[misc]
        for task in tasks:
            task.result()  # surface unexpected (non-provider) errors
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
