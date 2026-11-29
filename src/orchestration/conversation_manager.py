"""Build each participant's view of the shared transcript.

All participants share one chronological transcript. Each model sees it from its
own point of view: its own past replies as ``assistant`` turns, and everyone
else's (the user and the other two models) as labelled ``user`` turns. Failed or
skipped turns are never shown to models, so no model reacts to an error notice
as if it were an argument.

Each request is kept within the participant's ``max_input_tokens``: the system
prompt, the opening topic and the current instruction are always kept, and the
oldest messages in between are dropped first, replaced by a one-line notice.
"""

from __future__ import annotations

import logging

from src.models.schemas import ChatMessage, DebateMessage, Participant, Role, SpeakerType, estimate_tokens
from src.prompts.prompt_manager import DebateContext, PromptManager

logger = logging.getLogger(__name__)

# Per-message overhead providers add for role markers etc. (rough, for budgeting only).
MESSAGE_OVERHEAD_TOKENS = 4


def _cost(message: ChatMessage) -> int:
    return estimate_tokens(message.content) + MESSAGE_OVERHEAD_TOKENS


class ConversationManager:
    def __init__(self, prompts: PromptManager):
        self.prompts = prompts

    def _as_chat(self, message: DebateMessage, viewer: Participant, roster: list[Participant]) -> ChatMessage:
        if message.speaker is SpeakerType.USER:
            return ChatMessage(role=Role.USER, content=f"{self.prompts.user_label}: {message.content}")
        if message.participant_index == viewer.index:
            return ChatMessage(role=Role.ASSISTANT, content=message.content)
        speaker = roster[message.participant_index]  # type: ignore[index]
        return ChatMessage(role=Role.USER, content=f"{self.prompts.participant_label(speaker)}: {message.content}")

    def build_messages(
        self,
        viewer: Participant,
        roster: list[Participant],
        context: DebateContext,
        history: list[DebateMessage],
        instruction: str,
    ) -> list[ChatMessage]:
        """Return the chat messages to send to ``viewer`` for its next turn."""
        system = ChatMessage(role=Role.SYSTEM, content=self.prompts.system_prompt(viewer, roster, context))
        final = ChatMessage(role=Role.USER, content=instruction)

        visible = [m for m in history if m.speaker is SpeakerType.USER or m.is_model_text]
        body = [self._as_chat(m, viewer, roster) for m in visible]

        # The first user message is the debate topic; always keep it.
        pinned: list[ChatMessage] = []
        if visible and visible[0].speaker is SpeakerType.USER:
            pinned, body = body[:1], body[1:]

        budget = viewer.settings.max_input_tokens
        fixed = _cost(system) + _cost(final) + sum(_cost(m) for m in pinned)
        remaining = budget - fixed

        # Keep the newest messages that fit.
        kept: list[ChatMessage] = []
        for message in reversed(body):
            cost = _cost(message)
            if cost > remaining:
                break
            kept.append(message)
            remaining -= cost
        kept.reverse()

        dropped = len(body) - len(kept)
        notice: list[ChatMessage] = []
        if dropped:
            notice = [ChatMessage(role=Role.USER, content=self.prompts.trimmed_notice(dropped, viewer))]
            logger.info(
                "participant=%s dropped %d older message(s) to fit max_input_tokens=%d",
                viewer.display_name,
                dropped,
                budget,
            )
        if fixed > budget:
            logger.warning(
                "participant=%s: system prompt, topic and instruction alone (~%d tokens) exceed max_input_tokens=%d",
                viewer.display_name,
                fixed,
                budget,
            )
        return [system, *pinned, *notice, *kept, final]
