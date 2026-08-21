"""PostgreSQL adapter for durable Design state and exact handoff revisions."""

from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.analysis_run.design_contracts import (
    DesignCheckpoint,
    PolicyRecord,
    PolicySummary,
)
from backend.analysis_run.design_ports import DesignConflict
from backend.analysis_run.ports import RunRecord
from backend.config import settings
from backend.integration.experiment_delivery import enqueue_coding, enqueue_design
from backend.models import (
    EXPERIMENT_EVENT_SUMMARY_LIMIT,
    ExperimentDesignState,
    ExperimentEvent,
    ExperimentLiveIntent,
    ExperimentPolicy,
)


class ExperimentDesignStore:
    def __init__(self, db: Session) -> None:
        self.db = db

    def checkpoint(self, run_id: UUID) -> tuple[int, DesignCheckpoint] | None:
        row = self.db.get(ExperimentDesignState, run_id, populate_existing=True)
        return (row.version, DesignCheckpoint.model_validate(row.checkpoint)) if row else None

    def policies(self, run_id: UUID, current: int | None = None) -> list[PolicySummary]:
        summaries = select(
            ExperimentPolicy.revision, ExperimentPolicy.digest, ExperimentPolicy.record["created_at"].astext,
        ).where(ExperimentPolicy.run_id == run_id).order_by(ExperimentPolicy.revision.desc())
        return [
            PolicySummary(revision=revision, digest=digest, created_at=created_at, is_current=revision == current)
            for revision, digest, created_at in self.db.execute(summaries)
        ]

    def policy(self, run_id: UUID, revision: int) -> PolicyRecord | None:
        row = self.db.get(ExperimentPolicy, (run_id, revision))
        return PolicyRecord.model_validate(row.record) if row else None

    def _lock(self, run: RunRecord, expected_version: int) -> ExperimentDesignState:
        row = self.db.get(ExperimentDesignState, run.id, with_for_update=True, populate_existing=True)
        if row is None or row.version != expected_version:
            self.db.rollback()
            raise DesignConflict("The Design checkpoint changed before the operation committed.")
        return row

    def append_event(self, run: RunRecord, stage: str, summary: str) -> None:
        sequence = self.db.scalar(select(func.max(ExperimentEvent.sequence)).where(ExperimentEvent.run_id == run.id))
        if len(summary) > EXPERIMENT_EVENT_SUMMARY_LIMIT:
            summary = summary[:EXPERIMENT_EVENT_SUMMARY_LIMIT - 1].rstrip() + "…"
        self.db.add(ExperimentEvent(
            run_id=run.id, sequence=(sequence or 0) + 1, actor_id=run.owner_id, stage=stage,
            operation_id=uuid4(), context_revision_id=run.context_revision_id, summary=summary,
        ))

    def save(
        self, run: RunRecord, expected_version: int, state: DesignCheckpoint, summary: str,
        policy: PolicyRecord | None = None, *, resume: bool = False, publish: bool = True,
    ) -> int:
        row = self._lock(run, expected_version)
        if resume and self.db.scalar(select(ExperimentLiveIntent.id).where(
            ExperimentLiveIntent.run_id == run.id, ExperimentLiveIntent.projection_sha256.is_not(None),
        ).limit(1)) is not None:
            self.db.rollback()
            raise DesignConflict("A live execution was admitted. A scientific change requires a new Analysis Run.")
        row.version += 1
        if resume:
            state.active_delivery_id = None if state.phase == "stopped" else enqueue_design(self.db, run.id)
        row.checkpoint = state.model_dump(mode="json")
        if policy is not None:
            self.db.add(ExperimentPolicy(
                run_id=run.id, revision=policy.revision, digest=policy.digest, record=policy.model_dump(mode="json"),
            ))
            if settings().experiment_coding_enabled:
                self.db.flush()
                enqueue_coding(self.db, run.id, policy.revision, policy.digest)
        if publish:
            self.append_event(run, state.phase, summary)
        if policy is not None and settings().experiment_coding_enabled:
            self.db.flush()
            self.append_event(run, "coding_queued", "Queued synthetic Coding for the accepted policy.")
        version = row.version
        self.db.commit()
        return version
