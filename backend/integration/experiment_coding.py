"""Durable synthetic Coding delivery and its exact-policy publication boundary."""

from dataclasses import dataclass
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import Integer, Select, and_, cast, select
from sqlalchemy.orm import Session

from backend.analysis_run.application import AnalysisRuns
from backend.analysis_run.coding_contracts import CodingBlocker, CodingCandidate, CodingView
from backend.analysis_run.contracts import DESIGN_SCOPES
from backend.analysis_run.design_contracts import CodingHandoff, DesignCheckpoint, PolicyRecord
from backend.analysis_run.design_ports import DesignConflict
from backend.analysis_run.handoffs import Handoffs
from backend.analysis_run.model import AnalysisModel, AnalysisProviderUnavailable
from backend.analysis_run.ports import RunRecord
from backend.analysis_run.program_contracts import ProgramInvalid
from backend.config import settings
from backend.db import engine
from backend.integration import experiment_live, experiment_program_candidate
from backend.integration.analysis_run import ExperimentTransaction
from backend.integration.experiment_delivery import enqueue_coding
from backend.integration.experiment_design import read_coding_handoff
from backend.integration.experiment_design_store import ExperimentDesignStore
from backend.models import (
    ExperimentCandidate,
    ExperimentCoding,
    ExperimentDesignState,
    ExperimentPolicy,
    ExperimentRun,
    ExperimentVerification,
)
from backend.storage import files


@dataclass(frozen=True)
class CodingJob:
    run_id: UUID
    revision: int
    digest: str


def _latest(job: CodingJob) -> Select[ExperimentCandidate]:
    return select(ExperimentCandidate).where(
        ExperimentCandidate.run_id == job.run_id, ExperimentCandidate.policy_revision == job.revision,
    ).order_by(ExperimentCandidate.attempt.desc()).limit(1)


def _run(db: Session, stored: ExperimentRun) -> RunRecord:
    return AnalysisRuns().owned_record(ExperimentTransaction(db, files()), stored.owner_id, stored.id)


def _locked(db: Session, job: CodingJob) -> tuple[ExperimentCoding, RunRecord, PolicyRecord] | None:
    # read_handoff reopens and validates the active revision under this lock.
    row = db.scalar(
        select(ExperimentRun).join(ExperimentDesignState)
        .where(ExperimentRun.id == job.run_id).with_for_update(of=ExperimentDesignState)
    )
    if row is None:
        return None
    attempt = db.get(ExperimentCoding, (job.run_id, job.revision), populate_existing=True)
    if attempt is None or attempt.state in {"blocked", "verified"}:
        return None
    run = _run(db, row)
    try:
        policy = Handoffs().read_handoff(
            ExperimentDesignStore(db), run, expected_revision=job.revision, expected_digest=job.digest,
        )
    except DesignConflict:
        return None
    return attempt, run, policy


def view(db: Session, run: RunRecord) -> CodingView:
    enabled = settings().experiment_coding_enabled
    empty = CodingView(
        state="waiting_for_policy" if enabled else "not_enabled",
        policy_revision=None, policy_digest=None, candidate=None, receipt=None, blocker=None,
    )
    design = db.get(ExperimentDesignState, run.id, with_for_update={"read": True})
    if run.capability_scope not in DESIGN_SCOPES or design is None:
        return empty
    checkpoint = DesignCheckpoint.model_validate(design.checkpoint)
    revision = checkpoint.active_policy_revision
    if checkpoint.phase != "accepted" or revision is None:
        return empty
    latest = db.execute(
        select(ExperimentPolicy.digest, ExperimentCoding, ExperimentCandidate.record, ExperimentVerification.record)
        .select_from(ExperimentPolicy)
        .outerjoin(ExperimentCoding).outerjoin(ExperimentCandidate).outerjoin(ExperimentVerification)
        .where(ExperimentPolicy.run_id == run.id, ExperimentPolicy.revision == revision)
        .order_by(ExperimentCandidate.attempt.desc()).limit(1)
    ).one_or_none()
    if latest is None:
        return empty
    digest, attempt, candidate, receipt = latest
    if attempt is None or (not enabled and attempt.state not in {"blocked", "verified"}):
        return CodingView(
            state="queued" if enabled else "not_enabled", policy_revision=revision,
            policy_digest=digest, candidate=None, receipt=None, blocker=None,
        )
    try:
        return CodingView.model_validate({
            "state": attempt.state, "policy_revision": revision, "policy_digest": digest,
            "candidate": candidate, "receipt": receipt, "blocker": attempt.blocker if attempt.state == "blocked" else None,
        })
    except ValidationError:
        return CodingView(
            state="blocked", policy_revision=revision, policy_digest=digest, candidate=None, receipt=None,
            blocker=CodingBlocker(code="candidate_binding_mismatch", detail="The saved implementation is incompatible. Start a new run."),
        )


def enqueue_existing() -> None:
    """Give existing current, accepted policies the same atomic handoff as a new seal."""
    if not settings().experiment_coding_enabled:
        return
    with Session(engine()) as db:
        revision = cast(ExperimentDesignState.checkpoint["active_policy_revision"].astext, Integer)
        records = db.execute(
            select(ExperimentRun, ExperimentPolicy.revision, ExperimentPolicy.digest)
            .join(ExperimentDesignState)
            .join(ExperimentPolicy, and_(
                ExperimentPolicy.run_id == ExperimentRun.id, ExperimentPolicy.revision == revision,
            ))
            .outerjoin(ExperimentCoding)
            .where(
                ExperimentRun.capability_scope.in_(DESIGN_SCOPES),
                ExperimentDesignState.checkpoint["phase"].astext == "accepted",
                ExperimentPolicy.record["coding_review"].astext.is_not(None),
                ExperimentCoding.run_id.is_(None),
            )
            .order_by(ExperimentRun.created_at, ExperimentRun.id)
            .limit(8)
            .with_for_update(of=ExperimentDesignState, skip_locked=True)
        )
        for run, policy_revision, digest in records:
            if db.get(ExperimentCoding, (run.id, policy_revision)) is not None:
                continue
            enqueue_coding(db, run.id, policy_revision, digest)
            ExperimentDesignStore(db).append_event(_run(db, run), "coding_queued", "Queued synthetic Coding for the accepted policy.")
        db.commit()


def _begin(job: CodingJob) -> tuple[UUID, CodingCandidate | None, str | None] | None:
    with Session(engine()) as db:
        current = _locked(db, job)
        if current is None:
            return None
        attempt, run, _policy = current
        saved = db.scalar(_latest(job))
        try:
            candidate = CodingCandidate.model_validate(saved.record) if saved is not None else None
        except ValidationError as error:
            raise experiment_program_candidate.CandidateChanged("The saved implementation is incompatible. Start a new run.") from error
        if attempt.state == "queued":
            attempt.state = "coding"
            ExperimentDesignStore(db).append_event(run, "coding", "Started implementing the accepted policy.")
        finding = (
            CodingBlocker.model_validate(attempt.blocker).detail
            if attempt.state == "coding" and candidate is not None and attempt.blocker is not None else None
        )
        db.commit()
        return run.owner_id, candidate, finding


def _record_candidate(job: CodingJob, candidate: CodingCandidate) -> bool:
    with Session(engine()) as db:
        current = _locked(db, job)
        if current is None:
            return False
        attempt, run, _policy = current
        if attempt.state != "coding":
            return False
        previous = db.scalar(_latest(job).with_only_columns(ExperimentCandidate.attempt))
        if candidate.attempt != (previous or 0) + 1:
            return False
        if db.get(ExperimentCandidate, candidate.id) is not None:
            raise ProgramInvalid("This implementation was already submitted for the same policy.")
        db.add(ExperimentCandidate(
            id=candidate.id, run_id=run.id, policy_revision=job.revision, attempt=candidate.attempt,
            record=candidate.model_dump(mode="json"),
        ))
        attempt.state = "verifying"
        attempt.blocker = None
        ExperimentDesignStore(db).append_event(run, "coding_verifying", "Committed the immutable typed candidate for independent synthetic checks.")
        db.commit()
        return True


def _finish(job: CodingJob, handoff: CodingHandoff, candidate: CodingCandidate, model: AnalysisModel) -> None:
    receipt = experiment_program_candidate.verify(handoff, candidate, model=model)
    with Session(engine()) as db:
        current = _locked(db, job)
        if current is None:
            return
        attempt, run, exact_policy = current
        if attempt.state != "verifying":
            return
        saved = db.scalar(_latest(job))
        if (
            saved is None or saved.id != candidate.id or CodingCandidate.model_validate(saved.record) != candidate
            or exact_policy != handoff.policy or not receipt.verifies(candidate, exact_policy)
        ):
            raise experiment_program_candidate.CandidateChanged("The verification receipt is not valid for the exact saved candidate.")
        db.add(ExperimentVerification(candidate_id=saved.id, record=receipt.model_dump(mode="json")))
        attempt.state = "verified"
        attempt.blocker = None
        ExperimentDesignStore(db).append_event(run, "coding_verified", "Stored the independent synthetic verification receipt.")
        db.flush()
        experiment_live.stage_verified(db, run, handoff, candidate, receipt)
        db.commit()


def _fail(job: CodingJob, code: str, detail: str, *, retry: bool = False) -> None:
    with Session(engine()) as db:
        current = _locked(db, job)
        if current is None:
            return
        attempt, run, _policy = current
        attempt.blocker = CodingBlocker(code=code, detail=detail).model_dump(mode="json")
        if not retry:
            attempt.state = "blocked"
            ExperimentDesignStore(db).append_event(run, "coding_blocked", "Recorded a Coding or synthetic verification blocker.")
        db.commit()


def _reopen_implementation(job: CodingJob, candidate: CodingCandidate, detail: str) -> bool:
    with Session(engine()) as db:
        current = _locked(db, job)
        if current is None:
            return False
        attempt, run, _policy = current
        if attempt.state != "verifying" or db.scalar(_latest(job).with_only_columns(ExperimentCandidate.id)) != candidate.id:
            return False
        attempt.blocker = CodingBlocker(code="independent_check_failed", detail=detail).model_dump(mode="json")
        can_retry = candidate.attempt < experiment_program_candidate.MAX_IMPLEMENTATIONS
        attempt.state = "coding" if can_retry else "blocked"
        ExperimentDesignStore(db).append_event(
            run, "coding_repair" if can_retry else "coding_blocked",
            "The independent suite rejected the immutable implementation: " + detail,
        )
        db.commit()
        return can_retry


def process(run_id: UUID, revision: int, digest: str, *, model: AnalysisModel) -> None:
    if not settings().experiment_coding_enabled:
        return
    job = CodingJob(run_id, revision, digest)
    try:
        begun = _begin(job)
        if begun is None:
            return
        owner, candidate, finding = begun
        while True:
            handoff = read_coding_handoff(owner, run_id, expected_revision=revision, expected_digest=digest)
            if candidate is None or finding is not None:
                candidate = experiment_program_candidate.author(handoff, model=model, previous=candidate, finding=finding)
                if not _record_candidate(job, candidate):
                    return
                handoff = read_coding_handoff(owner, run_id, expected_revision=revision, expected_digest=digest)
            try:
                _finish(job, handoff, candidate, model)
            except ProgramInvalid as error:
                finding = str(error)
                if _reopen_implementation(job, candidate, finding):
                    continue
            return
    except DesignConflict:
        return
    except AnalysisProviderUnavailable:
        _fail(job, "coding_provider_unavailable", "The Coding or verification provider could not return usable Python.", retry=True)
        raise
    except experiment_program_candidate.RuntimeUnavailable as error:
        _fail(job, "fixed_runtime_unavailable", str(error), retry=True)
        raise
    except experiment_program_candidate.CandidateChanged as error:
        _fail(job, "candidate_binding_mismatch", str(error))
    except experiment_program_candidate.VerifierUnavailable as error:
        _fail(job, "independent_verifier_unavailable", str(error))
    except ProgramInvalid as error:
        _fail(job, "invalid_implementation", str(error))


def mark_failed(delivery_ids: Select[int]) -> None:
    if not settings().experiment_coding_enabled:
        return
    with Session(engine()) as db:
        records = db.execute(
            select(ExperimentCoding, ExperimentPolicy.digest).join(ExperimentPolicy)
            .where(
                ExperimentCoding.delivery_id.in_(delivery_ids), ExperimentCoding.state.in_(["queued", "coding", "verifying"]),
            )
        ).all()
    for attempt, digest in records:
        blocker = CodingBlocker.model_validate(attempt.blocker) if attempt.blocker else CodingBlocker(
            code="coding_delivery_failed", detail="The durable Coding delivery exhausted its retry and recovery attempts.",
        )
        _fail(CodingJob(attempt.run_id, attempt.policy_revision, digest), blocker.code, blocker.detail)
