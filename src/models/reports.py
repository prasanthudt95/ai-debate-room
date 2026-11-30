"""Structured outputs for peer evaluation and the final consensus report.

Two layers:
- ``*Output`` models describe the JSON a model must return. They are validated
  strictly; invalid output is sent back to the model for repair, never patched up.
- Result models (``PeerEvaluation``, ``EvaluationResult``, ``ConsensusReport``) are
  what the rest of the app uses, keyed by participant index rather than by name.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.models.configuration import EvaluationSettings
from src.models.schemas import Participant, TokenUsage


def resolve_participant(name: str, participants: list[Participant]) -> int | None:
    """Match a name a model wrote ("Model Beta", "model beta (Critical Challenger)") to a participant."""
    wanted = " ".join(name.lower().split())
    for p in participants:
        if wanted == p.display_name.lower():
            return p.index
    matches = [p.index for p in participants if p.display_name.lower() in wanted]
    return matches[0] if len(matches) == 1 else None


# =========================================================================== #
# Peer evaluation
# =========================================================================== #


class PeerAssessmentOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    participant: str = Field(min_length=1)
    scores: dict[str, float]
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)


class PeerEvaluationOutput(BaseModel):
    """The JSON one evaluator must return."""

    model_config = ConfigDict(extra="ignore")

    evaluations: list[PeerAssessmentOutput] = Field(min_length=1)
    most_valuable_participant: str = Field(min_length=1)
    most_valuable_insight: str = Field(min_length=1)
    reasoning: str = Field(min_length=1)


class PeerAssessment(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_index: int
    scores: dict[str, float]
    strengths: list[str]
    weaknesses: list[str]

    @property
    def average(self) -> float:
        return sum(self.scores.values()) / len(self.scores)


class PeerEvaluation(BaseModel):
    """One evaluator's validated scores for the other two participants."""

    model_config = ConfigDict(frozen=True)

    evaluator_index: int
    assessments: dict[int, PeerAssessment]
    most_valuable_index: int
    most_valuable_insight: str
    reasoning: str
    usage: TokenUsage | None = None
    attempts: int = 1


def peer_evaluation_format(settings: EvaluationSettings, others: list[str]) -> str:
    """An example of the exact JSON an evaluator must return."""
    example = {
        "evaluations": [
            {
                "participant": name,
                "scores": {d.id: f"<{settings.score_min}-{settings.score_max}>" for d in settings.dimensions},
                "strengths": ["<specific strength>"],
                "weaknesses": ["<specific weakness>"],
            }
            for name in others
        ],
        "most_valuable_participant": f"<one of: {', '.join(others)}>",
        "most_valuable_insight": "<the single most valuable insight they contributed>",
        "reasoning": "<why you scored them this way>",
    }
    return json.dumps(example, indent=2).replace('"<' + str(settings.score_min), "<" + str(settings.score_min)).replace(
        f'{settings.score_max}>"', f"{settings.score_max}>"
    )


def validate_peer_evaluation(
    raw: dict,
    evaluator: Participant,
    participants: list[Participant],
    settings: EvaluationSettings,
) -> PeerEvaluation:
    """Check an evaluator's JSON. Raises ValueError with a message the model can act on."""
    output = PeerEvaluationOutput.model_validate(raw)
    expected = {p.index for p in participants if p.index != evaluator.index}
    names = {p.index: p.display_name for p in participants}
    dimension_ids = [d.id for d in settings.dimensions]

    assessments: dict[int, PeerAssessment] = {}
    for item in output.evaluations:
        index = resolve_participant(item.participant, participants)
        if index is None:
            raise ValueError(f"unknown participant '{item.participant}'; use one of: {', '.join(names[i] for i in sorted(expected))}")
        if index == evaluator.index:
            raise ValueError(f"you ({evaluator.display_name}) must not score yourself")
        if index in assessments:
            raise ValueError(f"{names[index]} was evaluated more than once")
        missing = [d for d in dimension_ids if d not in item.scores]
        if missing:
            raise ValueError(f"scores for {names[index]} are missing: {', '.join(missing)}")
        scores = {d: item.scores[d] for d in dimension_ids}
        bad = {d: v for d, v in scores.items() if not settings.score_min <= v <= settings.score_max}
        if bad:
            raise ValueError(
                f"scores for {names[index]} must be between {settings.score_min} and {settings.score_max}: {bad}"
            )
        assessments[index] = PeerAssessment(
            target_index=index, scores=scores, strengths=item.strengths, weaknesses=item.weaknesses
        )
    if set(assessments) != expected:
        missing_names = [names[i] for i in sorted(expected - set(assessments))]
        raise ValueError(f"evaluate exactly these participants: {', '.join(missing_names)} is missing")

    mvp = resolve_participant(output.most_valuable_participant, participants)
    if mvp is None or mvp == evaluator.index:
        raise ValueError("most_valuable_participant must be one of the two participants you evaluated")
    return PeerEvaluation(
        evaluator_index=evaluator.index,
        assessments=assessments,
        most_valuable_index=mvp,
        most_valuable_insight=output.most_valuable_insight,
        reasoning=output.reasoning,
    )


class ParticipantStanding(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int
    display_name: str
    model_id: str
    average_score: float | None  # None when no evaluation of this participant succeeded
    dimension_averages: dict[str, float]
    evaluations_received: int
    most_valuable_votes: int
    rank: int | None
    strengths: list[str]
    weaknesses: list[str]


class MostValuableVote(BaseModel):
    model_config = ConfigDict(frozen=True)

    evaluator_index: int
    target_index: int
    insight: str


class EvaluationResult(BaseModel):
    evaluations: dict[int, PeerEvaluation] = Field(default_factory=dict)
    failures: dict[int, str] = Field(default_factory=dict)  # evaluator index -> reason
    standings: list[ParticipantStanding] = Field(default_factory=list)  # best first
    winner_index: int | None = None
    tied_indices: list[int] = Field(default_factory=list)
    most_valuable_votes: list[MostValuableVote] = Field(default_factory=list)
    most_valuable_index: int | None = None
    note: str = (
        "Peer scores rate debate performance only. The highest-scoring participant is not "
        "necessarily right; the recommended solution is assessed separately in the consensus report."
    )

    @property
    def complete(self) -> bool:
        return not self.failures


def aggregate_evaluations(
    evaluations: dict[int, PeerEvaluation],
    failures: dict[int, str],
    participants: list[Participant],
    settings: EvaluationSettings,
) -> EvaluationResult:
    """Average the peer scores, rank participants and pick a winner.

    Every evaluator's opinion carries equal weight: a participant's average is the
    mean of the per-evaluator averages it received. Ranks use standard competition
    ranking (1, 1, 3). The winner is the top average; a tie is broken by most-valuable
    votes, and a tie that remains is reported as a tie rather than decided arbitrarily.
    """
    votes = [
        MostValuableVote(evaluator_index=e.evaluator_index, target_index=e.most_valuable_index, insight=e.most_valuable_insight)
        for e in sorted(evaluations.values(), key=lambda e: e.evaluator_index)
    ]
    vote_count = {p.index: sum(v.target_index == p.index for v in votes) for p in participants}

    rows = []
    for p in participants:
        received = [e.assessments[p.index] for e in evaluations.values() if p.index in e.assessments]
        average = round(sum(a.average for a in received) / len(received), 2) if received else None
        dims = {
            d.id: round(sum(a.scores[d.id] for a in received) / len(received), 2) for d in settings.dimensions
        } if received else {}
        rows.append(
            dict(
                index=p.index,
                display_name=p.display_name,
                model_id=p.model.id,
                average_score=average,
                dimension_averages=dims,
                evaluations_received=len(received),
                most_valuable_votes=vote_count[p.index],
                strengths=[s for a in received for s in a.strengths],
                weaknesses=[w for a in received for w in a.weaknesses],
            )
        )

    scored = sorted(
        (r for r in rows if r["average_score"] is not None),
        key=lambda r: (-r["average_score"], -r["most_valuable_votes"], r["index"]),
    )
    rank_of: dict[int, int] = {}
    for position, row in enumerate(scored, start=1):
        previous = scored[position - 2] if position > 1 else None
        same = previous is not None and previous["average_score"] == row["average_score"]
        rank_of[row["index"]] = rank_of[previous["index"]] if same else position
    unscored = [r for r in rows if r["average_score"] is None]
    standings = [ParticipantStanding(**r, rank=rank_of.get(r["index"])) for r in scored + unscored]

    winner, tied = None, []
    if scored:
        top = scored[0]["average_score"]
        leaders = [r for r in scored if r["average_score"] == top]
        best_votes = max(r["most_valuable_votes"] for r in leaders)
        finalists = [r["index"] for r in leaders if r["most_valuable_votes"] == best_votes]
        if len(finalists) == 1:
            winner = finalists[0]
        else:
            tied = finalists

    most_voted = max(vote_count.values(), default=0)
    top_voted = [i for i, n in vote_count.items() if n == most_voted and n > 0]
    return EvaluationResult(
        evaluations=evaluations,
        failures=failures,
        standings=standings,
        winner_index=winner,
        tied_indices=tied,
        most_valuable_votes=votes,
        most_valuable_index=top_voted[0] if len(top_voted) == 1 else None,
    )


# =========================================================================== #
# Consensus report
# =========================================================================== #


class NamedText(BaseModel):
    model_config = ConfigDict(extra="ignore")

    participant: str = Field(min_length=1)
    summary: str = Field(min_length=1)


class NamedIdeas(BaseModel):
    model_config = ConfigDict(extra="ignore")

    participant: str = Field(min_length=1)
    ideas: list[str] = Field(default_factory=list)


class ConsensusOutput(BaseModel):
    """The JSON the synthesis model must return."""

    model_config = ConfigDict(extra="ignore")

    position_summaries: list[NamedText] = Field(min_length=1)
    strongest_arguments: list[str] = Field(default_factory=list)
    key_disagreements: list[str] = Field(default_factory=list)
    contributions: list[NamedIdeas] = Field(min_length=1)
    agreed_points: list[str] = Field(default_factory=list)
    consensus_status: Literal["full", "partial", "none"]
    recommended_solution: str = Field(min_length=1)
    recommendation_basis: Literal["consensus", "synthesis_judgement"]
    alternative_solutions: list[str] = Field(default_factory=list)
    risks_and_limitations: list[str] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"]
    unresolved_uncertainties: list[str] = Field(default_factory=list)

    @field_validator("consensus_status", "recommendation_basis", "confidence", mode="before")
    @classmethod
    def _lower(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value


def consensus_format(participant_names: list[str]) -> str:
    example = {
        "position_summaries": [{"participant": n, "summary": "<their final position in 1-3 sentences>"} for n in participant_names],
        "strongest_arguments": ["<argument, with who made it>"],
        "key_disagreements": ["<point of disagreement and who holds which side>"],
        "contributions": [{"participant": n, "ideas": ["<idea they contributed>"]} for n in participant_names],
        "agreed_points": ["<point all participants accepted>"],
        "consensus_status": "<full | partial | none>",
        "recommended_solution": "<the recommended solution>",
        "recommendation_basis": "<consensus | synthesis_judgement>",
        "alternative_solutions": ["<alternative worth considering>"],
        "risks_and_limitations": ["<risk or limitation>"],
        "confidence": "<low | medium | high>",
        "unresolved_uncertainties": ["<open question>"],
    }
    return json.dumps(example, indent=2)


class ConsensusReport(BaseModel):
    """The validated report, with participants resolved to indexes."""

    topic: str
    synthesis_index: int
    synthesis_name: str
    position_summaries: dict[int, str]
    contributions: dict[int, list[str]]
    strongest_arguments: list[str]
    key_disagreements: list[str]
    agreed_points: list[str]
    consensus_status: Literal["full", "partial", "none"]
    recommended_solution: str
    recommendation_basis: Literal["consensus", "synthesis_judgement"]
    alternative_solutions: list[str]
    risks_and_limitations: list[str]
    confidence: Literal["low", "medium", "high"]
    unresolved_uncertainties: list[str]
    usage: TokenUsage | None = None
    attempts: int = 1

    @property
    def is_genuine_consensus(self) -> bool:
        return self.consensus_status == "full" and self.recommendation_basis == "consensus"

    def to_markdown(self, names: dict[int, str]) -> str:
        def bullets(items: list[str]) -> str:
            return "\n".join(f"- {item}" for item in items) if items else "- None identified."

        if self.is_genuine_consensus:
            verdict = "**Genuine consensus:** all three participants agreed on this recommendation."
        else:
            label = "partly agreed" if self.consensus_status == "partial" else "did not agree"
            verdict = (
                f"**No full consensus.** The participants {label}, so this is {self.synthesis_name}'s "
                "recommendation as moderator, not a group agreement."
            )
        positions = "\n".join(f"- **{names[i]}:** {text}" for i, text in sorted(self.position_summaries.items()))
        ideas = "\n".join(
            f"- **{names[i]}:** {'; '.join(items) if items else 'none listed'}"
            for i, items in sorted(self.contributions.items())
        )
        sections = [
            "## Final consensus report",
            f"Written by {self.synthesis_name} acting as moderator.",
            f"### 1. Original question\n{self.topic}",
            f"### 2. Each participant's position\n{positions}",
            f"### 3. Strongest arguments\n{bullets(self.strongest_arguments)}",
            f"### 4. Key disagreements\n{bullets(self.key_disagreements)}",
            f"### 5. Ideas contributed by each participant\n{ideas}",
            f"### 6. Agreed points\n{bullets(self.agreed_points)}",
            f"### 7. Recommended solution\n{verdict}\n\n{self.recommended_solution}",
            f"### 8. Alternative solutions\n{bullets(self.alternative_solutions)}",
            f"### 9. Risks and limitations\n{bullets(self.risks_and_limitations)}",
            f"### 10. Confidence and unresolved uncertainties\nConfidence: **{self.confidence}**\n\n"
            f"{bullets(self.unresolved_uncertainties)}",
        ]
        return "\n\n".join(sections)


def validate_consensus(
    raw: dict, topic: str, synthesis: Participant, participants: list[Participant]
) -> ConsensusReport:
    output = ConsensusOutput.model_validate(raw)
    names = {p.index: p.display_name for p in participants}

    def by_participant(items: list, field: str, what: str) -> dict[int, object]:
        result: dict[int, object] = {}
        for item in items:
            index = resolve_participant(item.participant, participants)
            if index is None:
                raise ValueError(f"{what}: unknown participant '{item.participant}'")
            result[index] = getattr(item, field)
        missing = [names[i] for i in names if i not in result]
        if missing:
            raise ValueError(f"{what} must cover every participant; missing: {', '.join(missing)}")
        return result

    summaries = by_participant(output.position_summaries, "summary", "position_summaries")
    contributions = by_participant(output.contributions, "ideas", "contributions")
    if output.recommendation_basis == "consensus" and output.consensus_status != "full":
        raise ValueError(
            "recommendation_basis can be 'consensus' only when consensus_status is 'full'; "
            "otherwise use 'synthesis_judgement'"
        )
    return ConsensusReport(
        topic=topic,
        synthesis_index=synthesis.index,
        synthesis_name=synthesis.display_name,
        position_summaries=summaries,  # type: ignore[arg-type]
        contributions=contributions,  # type: ignore[arg-type]
        **output.model_dump(exclude={"position_summaries", "contributions"}),
    )
