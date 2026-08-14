"""Existing public reply wire contract, shared by chat and analysis result views."""

from pydantic import Field

from backend.context.contracts import ContextEdit, HistoricalBrief, QuestionSelection
from backend.validation import Contract, ReplyNumber


class Reply(Contract):
    text: str = Field(min_length=1, max_length=12000)
    context_keys: list[str] = Field(default_factory=list, max_length=20)
    analysis_references: list[str] = Field(
        default_factory=list,
        max_length=100,
        description="Exact references from supplied analysis_references, separate from context-pack keys. These bind saved analysis decisions or numerical evidence to this turn.",
    )
    numbers: list[ReplyNumber] = Field(default_factory=list, max_length=100)
    context_edits: list[ContextEdit] = Field(default_factory=list, max_length=10)
    analysis_brief: QuestionSelection | HistoricalBrief | None = Field(default=None, exclude_if=lambda value: value is None)
    proposal_passage: str = Field(default="", max_length=8000)


class ProposedReply(Reply):
    analysis_brief: QuestionSelection | None = Field(
        exclude_if=lambda value: value is None,
        description="The exact question and references. Do not repeat this selection in context_edits.",
    )


