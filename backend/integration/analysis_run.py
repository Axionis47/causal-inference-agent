"""SQLAlchemy and upstream adapters for the Analysis Run transaction."""

from dataclasses import asdict, fields
from uuid import UUID

from sqlalchemy import Subquery, func, select
from sqlalchemy.orm import Session

from backend.analysis_run.contracts import DESIGN_SCOPES, LIVE_SCOPE, RunEvent, RunSummary
from backend.analysis_run.design_contracts import DesignCheckpoint
from backend.analysis_run.ports import (
    ContextRef,
    DatasetRef,
    FrozenInputs,
    RunNotFound,
    RunRecord,
    SourceRef,
)
from backend.chat.ports import ChatNotFound
from backend.context.ports import ContextNotFound
from backend.handoffs import ConversationScope, QuestionRevision
from backend.integration.context import context_library, question_titles
from backend.integration.datasets import dataset_reader
from backend.integration.experiment_delivery import enqueue_design
from backend.models import (
    ExperimentDesignState,
    ExperimentEvent,
    ExperimentRun,
)
from backend.storage import LocalFiles


def _record(run: ExperimentRun | None) -> RunRecord | None:
    if run is None:
        return None
    return RunRecord(**{field.name: getattr(run, field.name) for field in fields(RunRecord)})


def run_titles() -> Subquery:
    from backend.integration.chat import applied_titles

    legacy, tasks = question_titles(), applied_titles()
    return (
        select(ExperimentRun.id, func.coalesce(tasks.c.title, legacy.c.title).label("title"))
        .join(legacy, legacy.c.id == ExperimentRun.context_revision_id)
        .outerjoin(tasks, tasks.c.id == ExperimentRun.question_id).subquery()
    )


class ExperimentTransaction:
    def __init__(self, db: Session, storage: LocalFiles) -> None:
        self.db = db
        self.storage = storage

    def conversation(self, owner: UUID, identity: UUID, *, lock: bool = False) -> ConversationScope:
        from backend.integration.chat import conversation_scope_reader

        try:
            return conversation_scope_reader(self.db).read(owner, identity, lock=lock)
        except ChatNotFound:
            raise RunNotFound("Conversation not found.") from None

    def question(self, conversation: UUID, identity: UUID) -> QuestionRevision | None:
        from backend.integration.chat import frozen_question

        return frozen_question(self.db, conversation, identity)

    def frozen(self, owner: UUID, version_id: UUID, revision_id: UUID) -> FrozenInputs:
        version = dataset_reader(self.db).find_owned_version(owner, version_id)
        if version is None or version.version_number is None:
            raise RunNotFound("Frozen inputs not found.")
        try:
            revision = context_library(self.db, self.storage).revision(version_id, revision_id)
        except ContextNotFound:
            raise RunNotFound("Frozen inputs not found.") from None
        return FrozenInputs(
            DatasetRef(version.id, version.dataset_id, version.version_number, version.sha256, version.columns),
            ContextRef(revision.id, revision.pack_id, revision.number, revision.schema_version),
            revision.content,
            {source.id: SourceRef(source.id, source.title, source.sha256) for source in revision.sources.values()},
        )

    def source_text(self, inputs: FrozenInputs, source_id: UUID) -> str:
        if source_id not in inputs.sources:
            raise OSError("Frozen evidence refers to a source outside its Context Pack.")
        source = context_library(self.db, self.storage).source_text(inputs.version.id, source_id)
        if source.source.sha256 != inputs.sources[source_id].sha256:
            raise OSError("Frozen evidence source does not match its pinned digest.")
        return source.text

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
