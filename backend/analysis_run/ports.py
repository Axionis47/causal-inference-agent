"""Application-owned records and the single transaction interface needed to start a Run."""

from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from typing import Protocol
from uuid import UUID

from backend.analysis_run.contracts import (
    CAPABILITY_SCOPE,
    POLICY_CONTRACT,
    SELECTION_CONTRACT,
    RunEvent,
    RunSummary,
    fingerprint,
)
from backend.context.contracts import ColumnIdentity, ContextContent, HistoricalBrief, QuestionSelection
from backend.handoffs import ConversationScope, QuestionRevision


class RunNotFound(Exception):
    pass


class LaunchConflict(Exception):
    pass


class EvidenceInvalid(Exception):
    pass


@dataclass(frozen=True)
class DatasetRef:
    id: UUID
    dataset_id: UUID
    number: int
    sha256: str
    column_names: tuple[str, ...]


@dataclass(frozen=True)
class ContextRef:
    id: UUID
    pack_id: UUID
    number: int
    schema: str


@dataclass(frozen=True)
class SourceRef:
    id: UUID
    title: str
    sha256: str


@dataclass(frozen=True)
class FrozenInputs:
    version: DatasetRef
    revision: ContextRef
    content: ContextContent
    sources: dict[UUID, SourceRef]

    task: QuestionRevision | None = None

    @property
    def brief(self) -> HistoricalBrief | QuestionSelection | None:
        return self.task.selection if self.task else self.content.analysis_brief

    @property
    def question(self) -> str:
        brief = self.brief
        return brief.question if brief else ""

    @cached_property
    def column_roster(self) -> list[ColumnIdentity]:
        columns = sorted((column.identity for column in self.content.columns.values()), key=lambda item: item.position)
        if [(item.position, item.name) for item in columns] != list(enumerate(self.version.column_names)):
            raise OSError("Frozen Context column identities disagree with the Dataset version.")
        return columns

    @cached_property
    def context_sha256(self) -> str:
        return fingerprint({
            "schema": self.revision.schema,
            "content": self.content.model_dump(mode="json"),
            "sources": sorted((str(source.id), source.sha256) for source in self.sources.values()),
        })

    @cached_property
    def question_sha256(self) -> str:
        return fingerprint(self.question)

    @cached_property
    def column_roster_sha256(self) -> str:
        return fingerprint([item.model_dump(mode="json") for item in self.column_roster])

    def selection_sha256(self, owner: UUID, conversation_id: UUID, scope: str = CAPABILITY_SCOPE) -> str:
        return fingerprint({
            "owner": str(owner),
            "conversation": str(conversation_id),
            "version": str(self.version.id),
            "dataset_sha256": self.version.sha256,
            "revision": str(self.revision.id),
            "context_sha256": self.context_sha256,
            "question_sha256": self.question_sha256,
            "question_id": str(self.task.id) if self.task else None,
            "question_selection": self.task.selection.model_dump(mode="json") if self.task else None,
            "column_roster_sha256": self.column_roster_sha256,
            "selection_contract": SELECTION_CONTRACT,
            "policy_contract": POLICY_CONTRACT,
            "capability_scope": scope,
        })


@dataclass(frozen=True)
class RunRecord:
    id: UUID
    owner_id: UUID
    conversation_id: UUID
    version_id: UUID
    context_revision_id: UUID
    submission_id: UUID
    selection_sha256: str
    dataset_sha256: str
    context_sha256: str
    question_sha256: str
    column_roster_sha256: str
    column_count: int
    selection_contract: str
    policy_contract: str
    capability_scope: str
    cursor_key: str
    created_at: datetime
    question_id: UUID | None = None


class RunTransaction(Protocol):
    def conversation(self, owner: UUID, identity: UUID, *, lock: bool = False) -> ConversationScope: ...
    def frozen(self, owner: UUID, version_id: UUID, revision_id: UUID) -> FrozenInputs: ...
    def question(self, conversation: UUID, identity: UUID) -> QuestionRevision | None: ...
    def source_text(self, inputs: FrozenInputs, source_id: UUID) -> str: ...
    def submission(self, owner: UUID, conversation_id: UUID, submission_id: UUID) -> RunRecord | None: ...
    def owned_run(self, owner: UUID, identity: UUID) -> RunRecord | None: ...
    def recent(self, owner: UUID, conversation_id: UUID, offset: int, limit: int) -> list[RunSummary]: ...
    def append_launch(self, run: RunRecord, event: RunEvent) -> None: ...
    def events(self, run_id: UUID, after: int, limit: int) -> list[RunEvent]: ...
