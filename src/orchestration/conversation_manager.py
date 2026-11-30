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

from src.models.schemas import (
    ChatMessage,
    DebateMessage,
    Participant,
    Role,
    SpeakerType,
    estimate_tokens,
)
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
        keep_ids: set[str] | frozenset[str] = frozenset(),
    ) -> list[ChatMessage]:
        """Return the chat messages to send to ``viewer`` for its next turn.

        Messages whose id is in ``keep_ids`` are never trimmed (for example a model's
        own opening, which it needs when explaining how its position changed).
        """
        system = ChatMessage(role=Role.SYSTEM, content=self.prompts.system_prompt(viewer, roster, context))
        final = ChatMessage(role=Role.USER, content=instruction)

        visible = [m for m in history if m.speaker is SpeakerType.USER or m.is_model_text]
        chats = [self._as_chat(m, viewer, roster) for m in visible]

        # The first user message is the debate topic; always keep it.
        pinned_index = {0} if visible and visible[0].speaker is SpeakerType.USER else set()
        pinned_index |= {i for i, m in enumerate(visible) if m.id in keep_ids}

        budget = viewer.settings.max_input_tokens
        fixed = _cost(system) + _cost(final) + sum(_cost(chats[i]) for i in pinned_index)
        remaining = budget - fixed

        # Fill the rest of the budget with the newest messages that fit.
        selected = set(pinned_index)
        for i in range(len(chats) - 1, -1, -1):
            if i in selected:
                continue
            cost = _cost(chats[i])
            if cost > remaining:
                break
            selected.add(i)
            remaining -= cost

        dropped = len(chats) - len(selected)
        body = [chats[i] for i in sorted(selected)]
        if dropped:
            notice = ChatMessage(role=Role.USER, content=self.prompts.trimmed_notice(dropped, viewer))
            insert_at = 1 if 0 in pinned_index else 0
            body.insert(insert_at, notice)
            logger.info(
                "participant=%s dropped %d older message(s) to fit max_input_tokens=%d",
                viewer.display_name,
                dropped,
                budget,
            )
        if fixed > budget:
            logger.warning(
                "participant=%s: system prompt, pinned messages and instruction alone (~%d tokens) exceed "
                "max_input_tokens=%d",
                viewer.display_name,
                fixed,
                budget,
            )
        return [system, *body, final]

    def render_transcript(
        self,
        roster: list[Participant],
        history: list[DebateMessage],
        budget_tokens: int,
        keep_ids: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Render the debate as labelled plain text for a moderator (used for the consensus report).

        The topic and messages in ``keep_ids`` (the final positions) are always included;
        the newest of the remaining messages fill the rest of the budget.
        """
        visible = [m for m in history if m.speaker is SpeakerType.USER or m.is_model_text]

        def line(m: DebateMessage) -> str:
            if m.speaker is SpeakerType.USER:
                return f"[{self.prompts.user_label}]\n{m.content}"
            tag = m.kind.value.replace("_", " ") if m.kind else "message"
            if m.round:
                tag = f"round {m.round}"
            return f"[{self.prompts.participant_label(roster[m.participant_index])}, {tag}]\n{m.content}"  # type: ignore[index]

        lines = [line(m) for m in visible]
        pinned = {i for i, m in enumerate(visible) if m.id in keep_ids}
        if visible and visible[0].speaker is SpeakerType.USER:
            pinned.add(0)
        remaining = budget_tokens - sum(estimate_tokens(lines[i]) for i in pinned)
        selected = set(pinned)
        for i in range(len(lines) - 1, -1, -1):
            if i in selected:
                continue
            cost = estimate_tokens(lines[i])
            if cost > remaining:
                break
            selected.add(i)
            remaining -= cost
        dropped = len(lines) - len(selected)
        body = [lines[i] for i in sorted(selected)]
        if dropped:
            body.insert(1 if 0 in pinned else 0, f"[{dropped} earlier message(s) omitted to fit the input limit]")
        return "\n\n".join(body)
