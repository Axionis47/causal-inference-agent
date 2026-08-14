"""Fence private live admission, trusted application, completion, and Chat publication."""

from dataclasses import dataclass
from uuid import UUID, uuid5

from pydantic import TypeAdapter
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.analysis_run.application import AnalysisRuns
from backend.analysis_run.coding_contracts import CodingBlocker, CodingCandidate, VerificationReceipt
from backend.analysis_run.coding_plan import CodingRejected
from backend.analysis_run.contracts import LIVE_SCOPE, canonical_bytes, fingerprint
from backend.analysis_run.design_contracts import CodingHandoff, DesignCheckpoint, PolicyRecord
from backend.analysis_run.design_ports import DesignConflict
from backend.analysis_run.handoffs import Handoffs, validate_saved_execution_contract
from backend.analysis_run.live_contracts import (
    ARTIFACT_KIND,
    ArtifactDiscovery,
    ArtifactLocator,
    ExecutionView,
    LiveCompletion,
    LiveGrant,
    PolicyAggregate,
    RunArtifactLocator,
    VerifiedArtifact,
    VerifiedResult,
)
from backend.analysis_run.live_projection import LiveRejected, Projection, pinned_roster, project
from backend.analysis_run.policy import PolicyRejected
from backend.analysis_run.ports import FrozenInputs, RunNotFound, RunRecord
from backend.analysis_run.program_inputs import BoundTable, project_program_input
from backend.config import settings
from backend.db import engine
from backend.execution import runner
from backend.integration import experiment_live_runtime as runtime
from backend.integration.analysis_run import ExperimentTransaction
from backend.integration.context import revision_questions
from backend.integration.datasets import dataset_reader
from backend.integration.experiment_delivery import enqueue_live
from backend.integration.experiment_design import fixed_environment
from backend.integration.experiment_design_store import ExperimentDesignStore
from backend.models import (
    ExperimentArtifact,
    ExperimentCandidate,
    ExperimentCoding,
    ExperimentDesignState,
    ExperimentLiveCompletion,
    ExperimentLiveIntent,
    ExperimentLiveRevocation,
    ExperimentRun,
    ExperimentVerification,
    User,
    now,
)
from backend.storage import files

_AGGREGATE = TypeAdapter(VerifiedResult | PolicyAggregate)


def _event(db: Session, run: RunRecord, stage: str, summary: str) -> None:
    ExperimentDesignStore(db).append_event(run, stage, summary)


def _source(db: Session, run: RunRecord) -> tuple[ExperimentTransaction, FrozenInputs]:
    transaction = ExperimentTransaction(db, files())
    if db.get(User, run.owner_id) is None:
        raise RunNotFound("Analysis Run not found.")
    return transaction, AnalysisRuns().frozen_inputs(transaction, run.owner_id, run)


def _blocker(code: str, detail: str) -> dict[str, object]:
    return CodingBlocker(code=code, detail=detail).model_dump(mode="json")


def _require_current_design(handoff: CodingHandoff, checkpoint: DesignCheckpoint | None) -> None:
    try:
        if checkpoint is None:
            raise PolicyRejected("The accepted Design checkpoint could not be reopened.")
        validate_saved_execution_contract(handoff.policy, checkpoint, set(handoff.column_names))
    except PolicyRejected as error:
        raise LiveRejected("design_verification_stale", str(error)) from error


def stage_verified(
    db: Session, run: RunRecord, handoff: CodingHandoff, candidate: CodingCandidate, receipt: VerificationReceipt,
) -> None:
    """Grant and enqueue on the same transaction that records exact synthetic verification."""
    if run.capability_scope != LIVE_SCOPE or not settings().experiment_live_enabled:
        return
    if db.get(ExperimentLiveRevocation, run.id) is not None:
        return
    identity = uuid5(run.id, f"live:{candidate.id}")
    if db.get(ExperimentLiveIntent, identity) is not None:
        return
    try:
        dispatch = runtime.exact_dispatch(handoff, candidate, receipt)
        roster = None
        if isinstance(dispatch, runtime.ProgramDispatch):
            checkpoint = ExperimentDesignStore(db).checkpoint(run.id)
            _require_current_design(handoff, checkpoint[1] if checkpoint is not None else None)
        else:
            transaction, frozen = _source(db, run)
            roster = pinned_roster(frozen, lambda key: transaction.source_text(run.version_id, run.context_revision_id, key))
        grant = LiveGrant(
            run_id=run.id, candidate_id=candidate.id,
            policy_revision=handoff.policy.revision, policy_digest=handoff.policy.digest,
            selection_sha256=run.selection_sha256, plan_sha256=candidate.plan_sha256,
            dispatch_sha256=candidate.dispatch_sha256, requirements_sha256=candidate.requirements_sha256,
            runtime_sha256=receipt.runtime_sha256, verification_sha256=fingerprint(receipt.model_dump(mode="json")),
            roster=roster,
        )
    except LiveRejected as error:
        db.add(ExperimentLiveIntent(
            id=identity, run_id=run.id, candidate_id=candidate.id, state="blocked",
            blocker=_blocker(error.code, str(error)),
        ))
        _event(db, run, "live_blocked", "The accepted candidate could not receive a private execution grant.")
        return
    delivery = enqueue_live(db, run.id, identity)
    db.add(ExperimentLiveIntent(
        id=identity, run_id=run.id, candidate_id=candidate.id, delivery_id=delivery,
        grant=grant.model_dump(mode="json"), state="queued",
    ))
    _event(db, run, "live_queued", "Granted and queued the exact verified private execution.")


@dataclass(frozen=True)
class CurrentIntent:
    row: ExperimentLiveIntent
    run: RunRecord
    grant: LiveGrant
    policy: PolicyRecord
    candidate: CodingCandidate
    receipt: VerificationReceipt
    checkpoint: DesignCheckpoint


def _current(db: Session, identity: UUID) -> CurrentIntent | None:
    """Acquire the same fence as Design, Coding, revocation, and publication."""
    initial = db.get(ExperimentLiveIntent, identity)
    if initial is None:
        return None
    design = db.get(ExperimentDesignState, initial.run_id, with_for_update=True, populate_existing=True)
    row = db.get(ExperimentLiveIntent, identity, populate_existing=True)
    stored = db.get(ExperimentRun, initial.run_id)
    if (
        design is None or row is None or stored is None or stored.capability_scope != LIVE_SCOPE
        or row.state in {"blocked", "published"} or db.get(ExperimentLiveRevocation, initial.run_id) is not None
    ):
        return None
    checkpoint = DesignCheckpoint.model_validate(design.checkpoint)
    if checkpoint.phase != "accepted" or row.grant is None:
        return None
    grant = LiveGrant.model_validate(row.grant)
    if grant.policy_revision != checkpoint.active_policy_revision:
        return None
    transaction = ExperimentTransaction(db, files())
    try:
        run = AnalysisRuns().owned_record(transaction, stored.owner_id, stored.id)
        _source(db, run)
        policy = Handoffs().read_handoff(
            ExperimentDesignStore(db), run, expected_revision=grant.policy_revision, expected_digest=grant.policy_digest,
        )
    except (RunNotFound, DesignConflict):
        return None
    candidate_row = db.get(ExperimentCandidate, row.candidate_id)
    verification_row = db.get(ExperimentVerification, row.candidate_id)
    if candidate_row is None or verification_row is None:
        raise LiveRejected("verification_missing", "The original candidate and its verification are required.")
    candidate = CodingCandidate.model_validate(candidate_row.record)
    receipt = VerificationReceipt.model_validate(verification_row.record)
    if (
        grant.run_id != run.id or grant.selection_sha256 != run.selection_sha256
        or candidate_row.run_id != run.id or candidate_row.policy_revision != grant.policy_revision
        or db.get(User, run.owner_id) is None or candidate.id != grant.candidate_id
        or candidate.policy_digest != grant.policy_digest or candidate.plan_sha256 != grant.plan_sha256
        or candidate.dispatch_sha256 != grant.dispatch_sha256 or candidate.requirements_sha256 != grant.requirements_sha256
        or receipt.runtime_sha256 != grant.runtime_sha256
        or fingerprint(receipt.model_dump(mode="json")) != grant.verification_sha256
    ):
        raise LiveRejected("grant_mismatch", "The original live authority does not match this candidate and receipt.")
    return CurrentIntent(row, run, grant, policy, candidate, receipt, checkpoint)


def _result_key(intent: UUID) -> str:
    return f"experiment-live/{intent}/aggregate.json"


def _admit(identity: UUID) -> tuple[LiveGrant, PolicyRecord, runtime.Dispatch, Projection | BoundTable] | None:
    with Session(engine()) as db:
        current = _current(db, identity)
        if current is None or current.row.state == "completed":
            return None
        transaction, frozen = _source(db, current.run)
        handoff = CodingHandoff(
            policy=current.policy, environment=fixed_environment(),
            column_names={item.column_id: item.name for item in frozen.column_roster},
        )
        try:
            dispatch = runtime.exact_dispatch(handoff, current.candidate, current.receipt)
        except CodingRejected as error:
            raise LiveRejected("dispatch_changed", "The typed execution binding no longer matches the verified candidate.") from error
        if isinstance(dispatch, runtime.ProgramDispatch):
            _require_current_design(handoff, current.checkpoint)
        if runner.ready()["runtime_hash"] != current.receipt.runtime_sha256:
            raise LiveRejected("verification_runtime_stale", "The runtime no longer matches the independent verification receipt.")
        datasets = dataset_reader(db)
        version = datasets.find_bound_version(current.run.version_id)
        assert version is not None
        try:
            raw = datasets.read_bound_csv(version.id, current.run.dataset_sha256)
            projection: Projection | BoundTable
            if isinstance(dispatch, runtime.ProgramDispatch):
                projection = project_program_input(raw, frozen, current.policy.scientific_policy)
            else:
                roster = pinned_roster(
                    frozen, lambda key: transaction.source_text(current.run.version_id, current.run.context_revision_id, key),
                )
                if roster != current.grant.roster:
                    raise LiveRejected("changed_roster", "The immutable reviewed roster no longer matches the live grant.")
                projection = project(raw, frozen, dispatch, roster.manifest)
        except OSError as error:
            raise LiveRejected("source_integrity", "The frozen dataset bytes are missing or their checksum changed.") from error
        if projection.source_rows != version.row_count or (
            current.row.projection_sha256 is not None and current.row.projection_sha256 != projection.sha256
        ):
            raise LiveRejected("projection_changed", "The exact realized projection differs from its prior admission.")
        if current.row.state == "queued":
            current.row.projection_sha256 = projection.sha256
            current.row.state = "admitted"
            _event(db, current.run, "live_admitted", "Admitted the policy-bound data projection and verified execution.")
        db.commit()
        return current.grant, current.policy, dispatch, projection


def _submit(
    identity: UUID, grant: LiveGrant, dispatch: runtime.Dispatch, projection: Projection | BoundTable,
) -> tuple[runner.PreparedRun, str, str] | None:
    with Session(engine()) as db:
        current = _current(db, identity)
        if current is None or current.row.state not in {"admitted", "accepted"}:
            return None
        if current.grant != grant or current.row.projection_sha256 != projection.sha256:
            raise LiveRejected("projection_changed", "The admitted projection cannot be replaced before dispatch.")
        return runtime.submit(identity, grant, dispatch, projection)


def _accept(identity: UUID, ticket: runner.PreparedRun) -> bool:
    with Session(engine()) as db:
        current = _current(db, identity)
        if current is None or current.row.state not in {"admitted", "accepted"}:
            return False
        if current.row.state == "admitted":
            current.row.state = "accepted"
            _event(db, current.run, "live_accepted", "The trusted worker accepted the exact request before application.")
        db.commit()
    with Session(engine()) as db:
        current = _current(db, identity)
        if current is None or current.row.state != "accepted":
            return False
        runner.release(ticket)
    return True


def _complete(
    identity: UUID, grant: LiveGrant, projection: Projection | BoundTable,
    result: VerifiedResult | PolicyAggregate, request_sha256: str,
) -> None:
    with Session(engine()) as db:
        current = _current(db, identity)
        if current is None or current.row.state != "accepted":
            return
        if current.grant != grant or current.row.projection_sha256 != projection.sha256:
            raise LiveRejected("projection_changed", "The completed receipt no longer matches its admitted projection.")
        aggregate = canonical_bytes(result.model_dump(mode="json"))
        files().put(_result_key(identity), aggregate)
        completed = LiveCompletion(
            grant_sha256=fingerprint(grant.model_dump(mode="json")),
            request_sha256=request_sha256, runtime_sha256=grant.runtime_sha256,
            projection_sha256=projection.sha256, result_sha256=runner.digest(aggregate), completed_at=now(),
        )
        db.add(ExperimentLiveCompletion(intent_id=identity, record=completed.model_dump(mode="json")))
        current.row.state = "completed"
        _event(db, current.run, "live_completed", "Stored the exact private completion receipt and aggregate bytes.")
        db.commit()


def _publish(identity: UUID) -> None:
    with Session(engine()) as db:
        current = _current(db, identity)
        if current is None or current.row.state != "completed":
            return
        stored = db.get(ExperimentLiveCompletion, identity)
        if stored is None:
            raise LiveRejected("completion_missing", "The private completion receipt is missing.")
        receipt = LiveCompletion.model_validate(stored.record)
        if (
            receipt.grant_sha256 != fingerprint(current.grant.model_dump(mode="json"))
            or receipt.projection_sha256 != current.row.projection_sha256
            or receipt.runtime_sha256 != current.grant.runtime_sha256
        ):
            raise LiveRejected("completion_changed", "The private completion receipt differs from the original grant.")
        try:
            _AGGREGATE.validate_json(files().read(_result_key(identity), receipt.result_sha256))
        except (ValueError, OSError) as error:
            raise LiveRejected("completion_corrupt", "The saved aggregate bytes failed their integrity check.") from error
        db.add(ExperimentArtifact(
            id=uuid5(identity, ARTIFACT_KIND), run_id=current.run.id, intent_id=identity,
            version=1, sha256=receipt.result_sha256,
        ))
        current.row.state = "published"
        _event(db, current.run, "live_published", "Published one verified result for the original Chat.")
        db.commit()


def _block(identity: UUID, code: str, detail: str) -> None:
    with Session(engine()) as db:
        existing = db.get(ExperimentLiveIntent, identity)
        if existing is None:
            return
        design = db.get(ExperimentDesignState, existing.run_id, with_for_update=True, populate_existing=True)
        row = db.get(ExperimentLiveIntent, identity, populate_existing=True)
        if design is None or row is None or row.state in {"blocked", "published"}:
            return
        if db.get(ExperimentLiveRevocation, row.run_id) is not None:
            return
        stored = db.get(ExperimentRun, row.run_id)
        if stored is None:
            return
        try:
            run = AnalysisRuns().owned_record(ExperimentTransaction(db, files()), stored.owner_id, stored.id)
        except RunNotFound:
            return
        row.state = "blocked"
        row.blocker = _blocker(code, detail)
        _event(db, run, "live_blocked", "Recorded a private execution or publication blocker.")
        db.commit()


def process(identity: UUID) -> None:
    try:
        admitted = _admit(identity)
        if admitted is not None:
            grant, policy, dispatch, projection = admitted
            staged = _submit(identity, grant, dispatch, projection)
            if staged is not None:
                ticket, code, request_sha256 = staged
                runner.await_acceptance(ticket)
                if _accept(identity, ticket):
                    receipt = (
                        runner.collect(ticket, code, gated=True, aggregate_only=runtime.PROGRAM_RESULT_NAME)
                        if isinstance(projection, BoundTable) else runner.collect(ticket, code, gated=True)
                    )
                    result = runtime.result_from_receipt(receipt, policy, grant, projection, request_sha256)
                    _complete(identity, grant, projection, result, request_sha256)
        _publish(identity)
    except LiveRejected as error:
        _block(identity, error.code, str(error))


def mark_failed(delivery_ids: list[int]) -> None:
    if not delivery_ids:
        return
    with Session(engine()) as db:
        pending = list(db.execute(
            select(ExperimentLiveIntent.id, ExperimentLiveIntent.state)
            .where(ExperimentLiveIntent.delivery_id.in_(delivery_ids), ExperimentLiveIntent.state.notin_(["published", "blocked"]))
        ))
    for identity, state in pending:
        if state == "completed":
            process(identity)
        else:
            _block(identity, "live_delivery_failed", "The trusted computation did not complete its bounded delivery retry.")


def can_retry(identity: UUID) -> bool:
    with Session(engine()) as db:
        return _current(db, identity) is not None


def _locator(row: ExperimentArtifact) -> ArtifactLocator:
    return ArtifactLocator(id=row.id, version=1, kind=ARTIFACT_KIND, sha256=row.sha256)


def view(db: Session, run: RunRecord) -> ExecutionView:
    if run.capability_scope != LIVE_SCOPE:
        return ExecutionView(state="not_authorized")
    design = db.get(ExperimentDesignState, run.id, with_for_update={"read": True})
    if db.get(ExperimentLiveRevocation, run.id) is not None:
        return ExecutionView(state="revoked")
    if design is None:
        return ExecutionView(state="waiting_for_verification")
    checkpoint = DesignCheckpoint.model_validate(design.checkpoint)
    if checkpoint.phase == "stopped" and checkpoint.disposition is not None:
        return ExecutionView(
            state="blocked",
            blocker=CodingBlocker(code=f"design_{checkpoint.disposition.kind}", detail=checkpoint.disposition.reason),
        )
    active = checkpoint.active_policy_revision
    candidate = db.scalar(select(ExperimentCandidate).where(
        ExperimentCandidate.run_id == run.id, ExperimentCandidate.policy_revision == active,
    ).order_by(ExperimentCandidate.attempt.desc()).limit(1))
    intent = db.scalar(select(ExperimentLiveIntent).where(
        ExperimentLiveIntent.candidate_id == candidate.id,
    )) if candidate else None
    if intent is None:
        coding = db.get(ExperimentCoding, (run.id, active)) if active is not None else None
        if coding is not None and coding.state == "blocked" and coding.blocker is not None:
            return ExecutionView(state="blocked", blocker=CodingBlocker.model_validate(coding.blocker))
        return ExecutionView(state="waiting_for_verification")
    artifact = db.scalar(select(ExperimentArtifact).where(
        ExperimentArtifact.intent_id == intent.id,
    )) if intent.state == "published" else None
    return ExecutionView.model_validate({
        "state": intent.state, "artifact": _locator(artifact) if artifact else None, "blocker": intent.blocker,
    })


def revoke(db: Session, run: RunRecord) -> ExecutionView:
    if run.capability_scope != LIVE_SCOPE:
        raise RunNotFound("Live Analysis Run not found.")
    db.get(ExperimentDesignState, run.id, with_for_update=True, populate_existing=True)
    if db.get(ExperimentLiveRevocation, run.id) is None:
        db.add(ExperimentLiveRevocation(run_id=run.id))
        _event(db, run, "live_revoked", "Revoked authorization for the private Analysis Run.")
        intents = db.scalars(select(ExperimentLiveIntent.id).where(ExperimentLiveIntent.run_id == run.id))
        for intent in intents:
            try:
                runner.cancel(intent)
            except OSError:
                # The committed revocation still fences release and publication.
                continue
        db.commit()
    return ExecutionView(state="revoked")


def discover(transaction: ExperimentTransaction, owner: UUID, conversation: UUID, offset: int) -> ArtifactDiscovery:
    transaction.conversation(owner, conversation)
    page_size = 20
    rows = list(transaction.db.execute(
        select(ExperimentArtifact, ExperimentRun.context_revision_id)
        .join(ExperimentRun, ExperimentRun.id == ExperimentArtifact.run_id)
        .outerjoin(ExperimentLiveRevocation, ExperimentLiveRevocation.run_id == ExperimentRun.id)
        .where(
            ExperimentRun.owner_id == owner, ExperimentRun.conversation_id == conversation,
            ExperimentLiveRevocation.run_id.is_(None),
        )
        .order_by(ExperimentArtifact.published_at.desc(), ExperimentArtifact.id)
        .offset(offset).limit(page_size + 1)
    ))
    page = rows[:page_size]
    questions = revision_questions(transaction.db, {revision for _, revision in page})
    return ArtifactDiscovery(
        artifacts=[
            RunArtifactLocator(**_locator(artifact).model_dump(), run_id=artifact.run_id, title=questions[revision])
            for artifact, revision in page
        ],
        next_offset=offset + page_size if len(rows) > page_size else None,
    )


def open_artifact(
    transaction: ExperimentTransaction, owner: UUID, conversation: UUID, run_id: UUID, artifact_id: UUID,
    version: int, kind: str,
) -> VerifiedArtifact:
    missing = "Verified Analysis Run artifact not found."
    if kind != ARTIFACT_KIND or version != 1:
        raise RunNotFound(missing)
    run = AnalysisRuns().owned_record(transaction, owner, run_id)
    transaction.db.get(ExperimentDesignState, run_id, with_for_update={"read": True})
    if run.conversation_id != conversation or transaction.db.get(ExperimentLiveRevocation, run_id) is not None:
        raise RunNotFound(missing)
    row = transaction.db.get(ExperimentArtifact, artifact_id)
    if row is None or row.run_id != run_id or row.version != version:
        raise RunNotFound(missing)
    result = _AGGREGATE.validate_json(transaction.storage.read(_result_key(row.intent_id), row.sha256))
    return VerifiedArtifact(artifact=_locator(row), result=result)
