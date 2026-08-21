"""Typed launch and evidence contracts for the Analysis Run boundary."""

import hashlib
import json
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from backend.context.contracts import Participant, SourceReference, Status

MAX_KEYS = 32
MAX_BYTES = 8192
MAX_CURSOR_BYTES = 1024
SELECTION_CONTRACT = "selection-2"
POLICY_CONTRACT = "experiment-policy-2"
CAPABILITY_SCOPE = "frozen-evidence"
DESIGN_SCOPE = "design-handoff-1"
LIVE_SCOPE = "live-experiment-1"
DESIGN_SCOPES = frozenset({DESIGN_SCOPE, LIVE_SCOPE})
UtcTime = Annotated[datetime, AfterValidator(lambda value: value.astimezone(UTC))]
Fingerprint = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
EvidenceKey = Annotated[str, Field(min_length=1, max_length=250, pattern=r"^[^\s*?]+$")]
AnchorKind = Literal["column", "concept", "event", "source"]
ReaderPurpose = Literal["inspector", "design"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


def canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def fingerprint(value: object) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


class StartInput(Contract):
    conversation_id: UUID
    submission_id: UUID
    expected_selection_fingerprint: Fingerprint


class SelectionPreview(Contract):
    question_id: UUID | None = None
    question_revision: int | None = None
    question: str
    dataset_id: UUID
    version_id: UUID
    dataset_version_number: int
    context_revision_id: UUID
    context_revision_number: int
    live_execution: bool
    fingerprint: Fingerprint


class RunSummary(Contract):
    question_id: UUID | None = None
    model_config = ConfigDict(from_attributes=True, extra="forbid")
    id: UUID
    context_revision_id: UUID
    created_at: UtcTime
    state: Literal["evidence_ready"] = "evidence_ready"


class RunList(Contract):
    selection: SelectionPreview | None
    runs: list[RunSummary]
    next_offset: int | None


class RunBinding(RunSummary):
    question_revision: int | None = None
    owner_id: UUID
    conversation_id: UUID
    version_id: UUID
    dataset_id: UUID
    dataset_version_number: int
    dataset_sha256: Fingerprint
    context_pack_id: UUID
    context_revision_number: int
    context_sha256: Fingerprint
    question: str
    question_sha256: Fingerprint
    column_count: int
    column_roster_sha256: Fingerprint
    selection_sha256: Fingerprint
    selection_contract: str
    policy_contract: str
    capability_scope: str


class RunEvent(Contract):
    model_config = ConfigDict(from_attributes=True, extra="forbid")
    run_id: UUID
    sequence: int
    actor_id: UUID
    stage: str
    operation_id: UUID
    context_revision_id: UUID
    summary: str
    created_at: UtcTime


class EvidenceQuery(Contract):
    mode: Literal["inventory", "links", "exact"]
    anchor_kind: AnchorKind | None = None
    anchor_id: EvidenceKey | None = None
    keys: Annotated[list[EvidenceKey], Field(max_length=MAX_KEYS)] = Field(default_factory=list)
    cursor: Annotated[str, Field(max_length=MAX_CURSOR_BYTES)] | None = None

    @model_validator(mode="after")
    def scope(self) -> "EvidenceQuery":
        if len(canonical_bytes(self.model_dump(mode="json", exclude_none=True))) > MAX_BYTES:
            raise ValueError("The evidence request exceeds its byte limit.")
        if self.cursor is not None and not (self.cursor.isascii() and self.cursor):
            raise ValueError("Invalid evidence cursor.")
        if self.mode == "exact":
            if not self.keys or len(set(self.keys)) != len(self.keys) or self.anchor_kind or self.anchor_id:
                raise ValueError("Choose distinct exact evidence keys without an anchor.")
        elif self.mode == "links":
            if not self.anchor_kind or not self.anchor_id or self.keys:
                raise ValueError("Choose one exact anchor without evidence keys.")
        elif self.anchor_id or self.keys:
            raise ValueError("Inventory accepts only an anchor kind.")
        return self


class InventoryItem(Contract):
    kind: AnchorKind
    id: str
    key: str
    label: str
    position: int | None = None


class LinkItem(Contract):
    key: str
    kind: Literal["statement", "relationship"]
    status: Status


class SourceSpan(Contract):
    source_id: UUID
    source_title: str
    source_sha256: Fingerprint
    line: int
    start: int
    end: int
    quote: str


class EvidenceRecord(Contract):
    kind: Literal["statement", "column", "source"]
    key: str
    value: str
    status: Status | None = None
    basis: str | None = None
    qualifications: str = ""
    timing: str = ""
    conditions: str = ""
    classification: str | None = None
    directness: str | None = None
    absence_scope: str | None = None
    participants: list[Participant] = Field(default_factory=list)
    column_ids: list[str] = Field(default_factory=list)
    provenance: SourceReference | None = None
    review: SourceReference | None = None
    replaces: str | None = None
    conflicts_with: list[str] = Field(default_factory=list)
    reason: str = ""
    spans: list[SourceSpan] = Field(default_factory=list)
    source_sha256: Fingerprint | None = None


class RecordSpan(Contract):
    start_byte: int
    end_byte: int
    text: str


class EvidenceHit(Contract):
    key: str
    role: Literal["requested", "dependency"]
    sha256: Fingerprint
    size_bytes: int
    record: EvidenceRecord | None = None
    span: RecordSpan | None = None


class EvidencePage(Contract):
    mode: Literal["inventory", "links", "exact"]
    inventory: list[InventoryItem] = Field(default_factory=list)
    links: list[LinkItem] = Field(default_factory=list)
    evidence: list[EvidenceHit] = Field(default_factory=list)
    next_cursor: str | None = None
    scope_exhausted: bool
    delivery_complete: bool
    applicability: Literal["not_evaluated"] = "not_evaluated"
