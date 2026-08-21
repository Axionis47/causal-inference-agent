"""Map Context records and locks onto the caller's PostgreSQL session."""

from contextlib import AbstractContextManager
from typing import cast
from uuid import UUID, uuid5

from pydantic import JsonValue
from sqlalchemy import Select, Subquery, func, select, text, update
from sqlalchemy.orm import Session, load_only

from backend.context.contracts import ContextStatus, PreparationView, RevisionSummary, SourceView
from backend.context.persistence import NewRevision, Pack, Preparation, StoredRevision, StoredSource, now
from backend.db import try_worker_lock
from backend.models import ContextPack, ContextPreparation, ContextRevision, RevisionSource, SourceMaterial

_PREPARATION_SUMMARY = load_only(
    *(getattr(ContextPreparation, field) for field in PreparationView.model_fields), raiseload=True,
)
_RECENT = (ContextPreparation.updated_at.desc(), ContextPreparation.id.desc())


def question_titles() -> Subquery:
    """Project the question attached to each frozen revision, without the context pack."""
    title = ContextRevision.content["analysis_brief"]["question"].astext
    return select(ContextRevision.id, title.label("title")).subquery()


def _stored_source(row: SourceMaterial) -> StoredSource:
    return StoredSource(SourceView.model_validate(row), row.storage_key)


def _stored_revision(row: ContextRevision) -> StoredRevision:
    return StoredRevision(
        RevisionSummary.model_validate(row),
        row.version_id,
        row.schema_version,
        row.request_hash,
        cast(dict[str, JsonValue], row.content),
    )


class PostgresContext:
    def __init__(self, db: Session):
        self.db = db

    def status(self, version_id: UUID) -> ContextStatus:
        source_count = (
            select(func.count()).select_from(SourceMaterial)
            .where(SourceMaterial.version_id == version_id).scalar_subquery()
        )
        row = self.db.execute(
            select(ContextPack.current_revision_id, source_count, ContextPreparation)
            .select_from(ContextPack)
            .outerjoin(ContextPreparation, ContextPreparation.pack_id == ContextPack.id)
            .where(ContextPack.version_id == version_id)
            .options(_PREPARATION_SUMMARY)
            .order_by(*_RECENT)
            .limit(1)
        ).one_or_none()
        revision, count, operation = row or (None, 0, None)
        return ContextStatus(
            current_revision_id=revision,
            source_count=count,
            preparation=PreparationView.model_validate(operation) if operation else None,
        )

    def current_revision_id(self, version_id: UUID) -> UUID | None:
        return self.db.scalar(
            select(ContextPack.current_revision_id).where(ContextPack.version_id == version_id)
        )

    def lock_pack(self, version_id: UUID) -> Pack:
        self.db.execute(
            text("SELECT pg_advisory_xact_lock(:key)"),
            {"key": int.from_bytes(version_id.bytes[:8], "big", signed=True)},
        )
        row = self.db.scalar(
            select(ContextPack)
            .where(ContextPack.version_id == version_id)
            .execution_options(populate_existing=True)
        )
        if row is None:
            row = ContextPack(id=uuid5(version_id, "context"), version_id=version_id)
            self.db.add(row)
            self.db.flush()
        return Pack(row.id, version_id, row.current_revision_id)

    def sources(self, version_id: UUID, source_ids: list[UUID]) -> dict[UUID, StoredSource]:
        return {
            row.id: _stored_source(row)
            for row in self.db.scalars(
                select(SourceMaterial).where(
                    SourceMaterial.version_id == version_id, SourceMaterial.id.in_(source_ids)
                )
            )
        }

    def workspace_sources(
        self, version_id: UUID, revision_id: UUID | None
    ) -> tuple[list[SourceView], list[UUID]]:
        rows = self.db.execute(
            select(SourceMaterial, RevisionSource.source_id)
            .outerjoin(
                RevisionSource,
                (RevisionSource.source_id == SourceMaterial.id) & (RevisionSource.revision_id == revision_id),
            )
            .where(SourceMaterial.version_id == version_id)
            .order_by(SourceMaterial.created_at, SourceMaterial.id)
        ).all()
        return (
            [SourceView.model_validate(source) for source, _ in rows],
            [source_id for _, source_id in rows if source_id is not None],
        )

    def source_count(self, version_id: UUID) -> int:
        return (
            self.db.scalar(
                select(func.count())
                .select_from(SourceMaterial)
                .where(SourceMaterial.version_id == version_id)
            )
            or 0
        )

    def add_source(self, source: StoredSource, submission_id: UUID) -> None:
        self.db.add(
            SourceMaterial(
                **source.view.model_dump(), submission_id=submission_id, storage_key=source.storage_key
            )
        )
        self.db.flush()

    def revision(self, version_id: UUID, revision_id: UUID) -> StoredRevision | None:
        row = self.db.scalar(
            select(ContextRevision).where(
                ContextRevision.id == revision_id, ContextRevision.version_id == version_id
            )
        )
        return _stored_revision(row) if row else None

    def revision_by_submission(self, pack_id: UUID, submission_id: UUID) -> StoredRevision | None:
        row = self.db.scalar(
            select(ContextRevision).where(
                ContextRevision.pack_id == pack_id, ContextRevision.submission_id == submission_id
            )
        )
        return _stored_revision(row) if row else None

    def revision_sources(self, revision_id: UUID) -> list[StoredSource]:
        return [
            _stored_source(row)
            for row in self.db.scalars(
                select(SourceMaterial)
                .join(RevisionSource, RevisionSource.source_id == SourceMaterial.id)
                .where(RevisionSource.revision_id == revision_id)
                .order_by(SourceMaterial.created_at, SourceMaterial.id)
            )
        ]

    def revisions(self, version_id: UUID) -> list[RevisionSummary]:
        return [
            RevisionSummary.model_validate(row)
            for row in self.db.scalars(
                select(ContextRevision)
                .options(load_only(*(getattr(ContextRevision, field) for field in RevisionSummary.model_fields), raiseload=True))
                .where(ContextRevision.version_id == version_id)
                .order_by(ContextRevision.number.desc())
            )
        ]

    def append_revision(
        self, pack: Pack, parent: StoredRevision | None, revision: NewRevision
    ) -> StoredRevision:
        row = ContextRevision(
            id=revision.id,
            pack_id=pack.id,
            version_id=pack.version_id,
            parent_id=parent.summary.id if parent else None,
            number=parent.summary.number + 1 if parent else 1,
            submission_id=revision.submission_id,
            request_hash=revision.request_hash,
            author_id=revision.author_id,
            state=revision.state,
            content=revision.content,
        )
        self.db.add(row)
        self.db.flush()
        self.db.add_all(
            [
                RevisionSource(revision_id=row.id, source_id=source_id, version_id=pack.version_id)
                for source_id in revision.source_ids
            ]
        )
        self.db.flush()
        self.db.execute(
            update(ContextPack).where(ContextPack.id == pack.id).values(current_revision_id=row.id)
        )
        return _stored_revision(row)

    def preparation(self, operation_id: UUID, *, version_id: UUID | None = None) -> Preparation | None:
        if version_id is None:
            row = self.db.get(ContextPreparation, operation_id, populate_existing=True)
        else:
            row = self.db.scalar(
                select(ContextPreparation)
                .join(ContextPack)
                .where(ContextPreparation.id == operation_id, ContextPack.version_id == version_id)
            )
        if row is None:
            return None
        return Preparation(**{name: getattr(row, name) for name in Preparation.__dataclass_fields__})

    def preparations(self, version_id: UUID) -> list[PreparationView]:
        return [
            PreparationView.model_validate(row)
            for row in self.db.scalars(
                select(ContextPreparation)
                .join(ContextPack)
                .where(ContextPack.version_id == version_id)
                .options(_PREPARATION_SUMMARY)
                .order_by(*_RECENT)
                .limit(20)
            )
        ]

    def has_active_preparation(self, pack_id: UUID) -> bool:
        return (
            self.db.scalar(
                select(ContextPreparation.id)
                .where(
                    ContextPreparation.pack_id == pack_id,
                    ContextPreparation.status.in_(["queued", "running"]),
                )
                .limit(1)
            )
            is not None
        )

    def add_preparation(self, operation: Preparation) -> None:
        self.db.add(ContextPreparation(**vars(operation)))
        self.db.flush()

    def update_preparation(self, operation: Preparation) -> None:
        self.db.execute(
            update(ContextPreparation)
            .where(ContextPreparation.id == operation.id)
            .values(
                status=operation.status,
                stage=operation.stage,
                calls=operation.calls,
                steps=operation.steps,
                error=operation.error,
                job_id=operation.job_id,
                result_revision_id=operation.result_revision_id,
                updated_at=operation.updated_at,
            )
        )

    def mark_failed_deliveries(self, job_ids: Select[int]) -> None:
        self.db.execute(
            update(ContextPreparation)
            .where(
                ContextPreparation.job_id.in_(job_ids),
                ContextPreparation.status.in_(["queued", "running"]),
            )
            .values(
                status="failed",
                error="The worker delivery failed before reporting its result. Saved context is retained. Retry this preparation.",
                updated_at=now(),
            )
        )

    def try_preparation_lock(self, operation_id: UUID) -> AbstractContextManager[bool]:
        return try_worker_lock(self.db, operation_id)

    def commit(self) -> None:
        self.db.commit()

    def rollback(self) -> None:
        self.db.rollback()
