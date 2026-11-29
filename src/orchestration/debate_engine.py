"""The debate engine. Phase 2 covers initialisation and opening arguments.

The engine is UI-agnostic: it yields :class:`DebateEvent` objects that a Streamlit
page, a FastAPI endpoint or a CLI can render as they arrive.

Opening arguments run concurrently, and every model is given the same snapshot of
the transcript (the topic only), so no model can see another's opening before
writing its own. Each reply is added to the shared transcript as soon as it
completes.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable

from pydantic import BaseModel, ConfigDict, Field

from src.config.config_loader import AppConfig, resolve_generation_settings
from src.models.configuration import CustomDomainInput, ParticipantOverrides, TurnKind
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
from src.orchestration.conversation_manager import ConversationManager
from src.prompts.prompt_manager import DebateContext, PromptManager
from src.providers.base import BaseProvider, ProviderError
from src.providers.provider_factory import build_provider
from src.services.session_manager import DebateSession, FailedTurn, SessionManager, SessionStatus, TurnCounter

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

        session = DebateSession(
            id=self.sessions.new_id(),
            context=context,
            participants=participants,
            providers=providers,
            turn_counter=TurnCounter(len(participants), limit if limit_on else None, set(limit_cfg.counts)),
            max_total_tokens=settings.reliability.max_total_tokens_per_debate,
            stream=setup.stream if setup.stream is not None else settings.streaming.enabled,
            rounds=rounds,
            domain_id=setup.domain_id,
            template_id=template_id,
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
    # Opening arguments
    # =================================================================== #
    async def run_openings(self, session: DebateSession) -> AsyncIterator[DebateEvent]:
        """Run all opening arguments concurrently and yield events as they happen.

        If the caller stops iterating (for example a Stop button), unfinished
        requests are cancelled.
        """
        session.status = SessionStatus.RUNNING
        snapshot = list(session.transcript)  # topic only: openings are independent
        yield DebateEvent(type=EventType.PHASE_STARTED, session_id=session.id, phase=TurnKind.OPENING)

        jobs = []
        for participant in session.participants:
            instruction = self.prompts.phase_instruction(
                TurnKind.OPENING, participant, session.participants, session.context
            )
            jobs.append(self._run_turn(session, participant, TurnKind.OPENING, snapshot, instruction))

        stopped = True
        try:
            async for event in _merge(jobs):
                yield event
            stopped = False
        finally:
            session.status = SessionStatus.STOPPED if stopped else SessionStatus.OPENINGS_DONE
        yield DebateEvent(type=EventType.PHASE_COMPLETED, session_id=session.id, phase=TurnKind.OPENING)

    async def retry_turn(self, session: DebateSession, participant_index: int) -> AsyncIterator[DebateEvent]:
        """Retry a participant's last failed turn with exactly the context it had before."""
        failed = session.failed_turns.pop(participant_index, None)
        if failed is None:
            raise DebateSetupError(f"participant {participant_index} has no failed turn to retry")
        participant = session.participants[participant_index]
        async for event in self._run_turn(
            session, participant, failed.kind, failed.history, failed.instruction, failed.round
        ):
            yield event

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
    ) -> AsyncIterator[DebateEvent]:
        index = participant.index

        def event(type_: EventType, **kw: object) -> DebateEvent:
            return DebateEvent(type=type_, session_id=session.id, phase=kind, participant_index=index, **kw)

        skip_reason = None
        if not session.turn_counter.can_speak(index, kind):
            skip_reason = f"{participant.display_name} has used all {session.turn_counter.limit} turns allowed by the chat limit."
        elif session.token_budget_left <= 0:
            skip_reason = f"The debate reached its token budget of {session.max_total_tokens}."
        if skip_reason:
            message = self._notice(participant, kind, round_number, MessageStatus.SKIPPED, skip_reason)
            session.add(message)
            yield event(EventType.TURN_SKIPPED, message=message, detail=skip_reason)
            return

        yield event(EventType.TURN_STARTED)
        request = LLMRequest(
            messages=self.conversation.build_messages(
                participant, session.participants, session.context, history, instruction
            ),
            max_output_tokens=participant.settings.max_output_tokens,
            temperature=participant.settings.temperature,
        )
        provider = session.providers[index]
        try:
            response: LLMResponse | None = None
            if session.stream:
                async for chunk in provider.stream(request):
                    if chunk.delta:
                        yield event(EventType.TOKEN, delta=chunk.delta)
                    if chunk.done:
                        response = chunk.response
            else:
                response = await provider.generate(request)
            if response is None:
                raise ProviderError("the stream ended without a final response", model_id=participant.model.id)
        except ProviderError as exc:
            session.failed_turns[index] = FailedTurn(kind, history, instruction, round_number)
            message = self._notice(
                participant, kind, round_number, MessageStatus.ERROR, exc.user_message, error_type=type(exc).__name__
            )
            session.add(message)
            logger.warning("session=%s %s %s failed: %s", session.id, participant.display_name, kind.value, exc)
            yield event(EventType.TURN_FAILED, message=message, detail=str(exc))
            return

        session.turn_counter.record(index, kind)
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
