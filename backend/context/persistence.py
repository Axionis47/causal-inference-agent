"""The persistence and file operations used by Context use cases."""

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID

from pydantic import JsonValue

from backend.context.contracts import (
    ContextStatus,
    PreparationView,
    RevisionState,
    RevisionSummary,
    SourceView,
)


def now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Pack:
    id: UUID
    version_id: UUID
    current_revision_id: UUID | None


@dataclass(frozen=True)
class StoredSource:
    view: SourceView
    storage_key: str


@dataclass(frozen=True)
class StoredRevision:
    summary: RevisionSummary
    version_id: UUID
    schema_version: str
    request_hash: str
    content: dict[str, JsonValue]


@dataclass(frozen=True)
class NewRevision:
    id: UUID
    submission_id: UUID
    request_hash: str
    author_id: UUID
    content: dict[str, JsonValue]
    source_ids: list[UUID]
    state: RevisionState


@dataclass
class Preparation:
    id: UUID
    pack_id: UUID
    base_revision_id: UUID | None
    submission_id: UUID
    request_hash: str
    author_id: UUID
    trace_id: UUID
    inputs: dict[str, Any]
    steps: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"
    stage: str = "extract"
    calls: int = 0
    error: str | None = None
    job_id: int | None = None
    result_revision_id: UUID | None = None
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)

    def view(self) -> PreparationView:
        return PreparationView.model_validate(self)


class ContextSourceStore(Protocol):
    def put(self, key: str, content: bytes) -> None: ...
    def read(self, key: str, checksum: str) -> bytes: ...


class ContextPreparationQueue(Protocol):
    def enqueue(self, operation_id: UUID) -> int: ...


class ContextRepository(Protocol):
    def status(self, version_id: UUID) -> ContextStatus: ...
    def current_revision_id(self, version_id: UUID) -> UUID | None: ...
    def lock_pack(self, version_id: UUID) -> Pack: ...
    def sources(self, version_id: UUID, source_ids: list[UUID]) -> dict[UUID, StoredSource]: ...
    def workspace_sources(
        self, version_id: UUID, revision_id: UUID | None
    ) -> tuple[list[SourceView], list[UUID]]: ...
    def source_count(self, version_id: UUID) -> int: ...
    def add_source(self, source: StoredSource, submission_id: UUID) -> None: ...
    def revision(self, version_id: UUID, revision_id: UUID) -> StoredRevision | None: ...
    def revision_by_submission(self, pack_id: UUID, submission_id: UUID) -> StoredRevision | None: ...
    def revision_sources(self, revision_id: UUID) -> list[StoredSource]: ...
    def revisions(self, version_id: UUID) -> list[RevisionSummary]: ...
    def append_revision(
        self, pack: Pack, parent: StoredRevision | None, revision: NewRevision
    ) -> StoredRevision: ...
    def preparation(self, operation_id: UUID, *, version_id: UUID | None = None) -> Preparation | None: ...
    def preparations(self, version_id: UUID) -> list[PreparationView]: ...
    def has_active_preparation(self, pack_id: UUID) -> bool: ...
    def add_preparation(self, operation: Preparation) -> None: ...
    def update_preparation(self, operation: Preparation) -> None: ...
    def try_preparation_lock(self, operation_id: UUID) -> AbstractContextManager[bool]: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
