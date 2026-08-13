"""SQLAlchemy and upstream adapters for the Analysis Run transaction."""

from dataclasses import asdict, fields
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.analysis_run.contracts import DESIGN_SCOPES, LIVE_SCOPE, RunEvent, RunSummary
from backend.analysis_run.design_contracts import DesignCheckpoint
from backend.analysis_run.ports import (
    ContextRef,
    ConversationRef,
    DatasetRef,
    FrozenInputs,
    RunNotFound,
    RunRecord,
    SourceRef,
)
from backend.chat.service import active_revision, owned
from backend.context.contracts import ContextContent
from backend.context.service import owned_version, revision_record, revision_sources
from backend.integration.experiment_delivery import enqueue_design
from backend.models import (
    Conversation,
    ExperimentDesignState,
    ExperimentEvent,
    ExperimentRun,
    RevisionSource,
    SourceMaterial,
)
from backend.storage import LocalFiles


def _record(run: ExperimentRun | None) -> RunRecord | None:
    if run is None:
        return None
    return RunRecord(**{field.name: getattr(run, field.name) for field in fields(RunRecord)})


class ExperimentTransaction:
    def __init__(self, db: Session, storage: LocalFiles) -> None:
        self.db = db
        self.storage = storage

    def conversation(self, owner: UUID, identity: UUID, *, lock: bool = False) -> ConversationRef:
        try:
            conversation = owned(self.db, owner, identity, lock=lock)
        except HTTPException as error:
            if error.status_code == 404:
                raise RunNotFound("Conversation not found.") from None
            raise
        return ConversationRef(conversation.id, conversation.version_id)

    def applied(self, owner: UUID, conversation: ConversationRef) -> FrozenInputs | None:
        row = self.db.get(Conversation, conversation.id)
        assert row is not None
        revision = active_revision(self.db, row)
        return None if revision is None else self.frozen(owner, conversation.version_id, revision)

    def frozen(self, owner: UUID, version_id: UUID, revision_id: UUID) -> FrozenInputs:
        try:
            version = owned_version(self.db, owner, version_id)
            revision = revision_record(self.db, version_id, revision_id)
        except HTTPException as error:
            if error.status_code == 404:
                raise RunNotFound("Frozen inputs not found.") from None
            raise
        sources = {
            source.id: SourceRef(source.id, source.title, source.sha256)
            for source in revision_sources(self.db, revision)
        }
        return FrozenInputs(
            DatasetRef(version.id, version.dataset_id, version.number, version.sha256, tuple(version.columns)),
            ContextRef(revision.id, revision.pack_id, revision.number, revision.schema_version),
            ContextContent.model_validate(revision.content),
            sources,
        )

    def source_text(self, version_id: UUID, revision_id: UUID, source_id: UUID) -> str:
        source = self.db.scalar(
            select(SourceMaterial)
            .join(RevisionSource, RevisionSource.source_id == SourceMaterial.id)
            .where(
                RevisionSource.revision_id == revision_id,
                SourceMaterial.version_id == version_id,
                SourceMaterial.id == source_id,
            )
        )
        if source is None:
            raise OSError("Frozen evidence refers to a source outside its Context Pack.")
        return self.storage.read(source.storage_key, source.sha256).decode("utf-8")

    def submission(self, owner: UUID, conversation_id: UUID, submission_id: UUID) -> RunRecord | None:
        return _record(self.db.scalar(select(ExperimentRun).where(
            ExperimentRun.owner_id == owner,
            ExperimentRun.conversation_id == conversation_id,
            ExperimentRun.submission_id == submission_id,
        )))

    def owned_run(self, owner: UUID, identity: UUID) -> RunRecord | None:
        return _record(self.db.scalar(select(ExperimentRun).where(
            ExperimentRun.id == identity, ExperimentRun.owner_id == owner,
        )))

    def recent(self, owner: UUID, conversation_id: UUID, offset: int, limit: int) -> list[RunSummary]:
        return [RunSummary.model_validate(run) for run in self.db.scalars(
            select(ExperimentRun)
            .where(ExperimentRun.owner_id == owner, ExperimentRun.conversation_id == conversation_id)
            .order_by(ExperimentRun.created_at.desc(), ExperimentRun.id)
            .offset(offset)
            .limit(limit)
        )]

    def append_launch(self, run: RunRecord, event: RunEvent) -> None:
        self.db.add(ExperimentRun(**asdict(run)))
        self.db.flush()
        self.db.add(ExperimentEvent(**event.model_dump()))
        if run.capability_scope in DESIGN_SCOPES:
            checkpoint = DesignCheckpoint(active_delivery_id=enqueue_design(self.db, run.id))
            self.db.add(ExperimentDesignState(run_id=run.id, version=0, checkpoint=checkpoint.model_dump(mode="json")))
        if run.capability_scope == LIVE_SCOPE:
            self._record_prior_admission(run, event)
        self.db.commit()

    def _record_prior_admission(self, run: RunRecord, launch: RunEvent) -> None:
        predecessor = self.db.scalar(
            select(ExperimentRun.id)
            .join(ExperimentEvent, ExperimentEvent.run_id == ExperimentRun.id)
            .where(
                ExperimentRun.owner_id == run.owner_id, ExperimentRun.conversation_id == run.conversation_id,
                ExperimentRun.version_id == run.version_id, ExperimentRun.question_sha256 == run.question_sha256,
                ExperimentRun.capability_scope == LIVE_SCOPE, ExperimentRun.id != run.id,
                ExperimentEvent.stage == "live_admitted",
            )
            .order_by(ExperimentEvent.created_at.desc(), ExperimentRun.id)
            .limit(1)
        )
        if predecessor is not None:
            self.db.add(ExperimentEvent(**launch.model_copy(update={
                "sequence": launch.sequence + 1,
                "operation_id": predecessor,
                "stage": "prior_live_admission",
                "summary": "Linked a prior live admission for this exact dataset version and question.",
            }).model_dump()))

    def events(self, run_id: UUID, after: int, limit: int) -> list[RunEvent]:
        return [RunEvent.model_validate(event) for event in self.db.scalars(
            select(ExperimentEvent)
            .where(ExperimentEvent.run_id == run_id, ExperimentEvent.sequence > after)
            .order_by(ExperimentEvent.sequence)
            .limit(limit)
        )]
