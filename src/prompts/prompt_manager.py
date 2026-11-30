"""Render prompts from ``config/prompts.json``. No prompt wording lives in Python code."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.models.configuration import PromptsFile, TurnKind
from src.models.schemas import Participant


@dataclass(frozen=True)
class DebateContext:
    """The domain, template and topic a debate runs under."""

    domain_name: str
    domain_instructions: str
    template_name: str
    template_instructions: str
    topic: str
    evaluation_criteria: list[str] = field(default_factory=list)


class PromptManager:
    def __init__(self, prompts: PromptsFile):
        self.prompts = prompts

    def participant_label(self, participant: Participant) -> str:
        return self.prompts.transcript.participant_label.format(
            display_name=participant.display_name,
            personality_name=participant.personality.name,
            model_name=participant.model.display_name,
        )

    @property
    def user_label(self) -> str:
        return self.prompts.transcript.user_label

    def trimmed_notice(self, count: int, participant: Participant) -> str:
        return self.prompts.transcript.trimmed_notice.format(count=count, display_name=participant.display_name)

    def participant_values(
        self, participant: Participant, roster: list[Participant], context: DebateContext
    ) -> dict[str, object]:
        return {
            "display_name": participant.display_name,
            "model_name": participant.model.display_name,
            "personality_name": participant.personality.name,
            "personality_instructions": self.personality_text(participant),
            "domain_name": context.domain_name,
            "domain_instructions": context.domain_instructions or "None given.",
            "template_name": context.template_name,
            "template_instructions": context.template_instructions or "None given.",
            "roster": ", ".join(self.participant_label(p) for p in roster),
            "max_output_tokens": participant.settings.max_output_tokens,
        }

    def personality_text(self, participant: Participant) -> str:
        """The personality's instructions plus any behaviour rules it switches on."""
        text = participant.personality.instructions
        if participant.personality.behaviour.agreement_requires_justification:
            text = f"{text} {self.prompts.behaviour.agreement_requires_justification}"
        return text

    def system_prompt(self, participant: Participant, roster: list[Participant], context: DebateContext) -> str:
        return self.prompts.system.format(**self.participant_values(participant, roster, context))

    def has_phase(self, kind: TurnKind) -> bool:
        return kind in self.prompts.phases

    def phase_instruction(
        self,
        kind: TurnKind,
        participant: Participant,
        roster: list[Participant],
        context: DebateContext,
        **extra: object,
    ) -> str:
        if kind not in self.prompts.phases:
            raise KeyError(f"prompts.json has no template for phase '{kind.value}'")
        values = {
            **self.participant_values(participant, roster, context),
            "topic": context.topic,
            "round": "",
            "total_rounds": "",
            "turns_left": "",
            **extra,
        }
        return self.prompts.phases[kind].format(**values)
