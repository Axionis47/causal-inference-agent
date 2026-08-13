"""Structured column-review leads and their bounded working view."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from backend.analysis_run.contracts import Contract, EvidenceKey, Fingerprint, canonical_bytes
from backend.analysis_run.policy import ColumnID, Name

SYNTHESIS_VIEW_BYTES = 8192
SYNTHESIS_VIEW_FINDINGS = 12


class SynthesisUpdate(Contract):
    topic: Literal["units", "assignment", "timing", "outcome", "comparison", "adjustment", "inference", "scope"]
    kind: Literal["lead", "open_question"]
    statement: Annotated[str, Field(
        min_length=1, max_length=280, description="One short lead or open question, at most 280 characters.",
    )]
    column_ids: Annotated[list[ColumnID], Field(min_length=1, max_length=3)]
    related_finding: Name | None = None
    relationship: Literal["supports", "qualifies", "challenges", "resolves"] | None = None

    @model_validator(mode="after")
    def linked_update(self) -> "SynthesisUpdate":
        if (self.related_finding is None) != (self.relationship is None):
            raise ValueError("Provide both related_finding and relationship when updating a prior finding.")
        return self


class SynthesisFinding(SynthesisUpdate):
    id: Name
    inventory_sha256: Fingerprint
    evidence_keys: list[EvidenceKey]

    def preview(self) -> dict[str, object]:
        return self.model_dump(mode="json", exclude={"inventory_sha256"}, exclude_none=True)


def synthesis_view(findings: list[SynthesisFinding]) -> list[SynthesisFinding]:
    """Keep an entry per active topic and pair related changes with their premise."""
    by_id = {entry.id: entry for entry in findings}
    latest_by_topic = {entry.topic: entry for entry in findings}
    selected: dict[str, SynthesisFinding] = {}
    for entry in [*latest_by_topic.values(), *reversed(findings)]:
        if len(selected) == SYNTHESIS_VIEW_FINDINGS:
            break
        if entry.id in selected:
            continue
        prior = by_id.get(entry.related_finding) if entry.related_finding else None
        candidate = {**selected, **{item.id: item for item in (prior, entry) if item is not None}}
        if (len(candidate) <= SYNTHESIS_VIEW_FINDINGS
                and len(canonical_bytes([item.preview() for item in candidate.values()])) <= SYNTHESIS_VIEW_BYTES):
            selected = candidate
    return list(selected.values())
