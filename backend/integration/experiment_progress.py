"""Small live projection of the same saved states exposed by the Run Inspector."""

from sqlalchemy import select

from backend.analysis_run.contracts import RunEvent
from backend.analysis_run.handoffs import Handoffs
from backend.analysis_run.live_contracts import RunProgress, RunTransition
from backend.analysis_run.ports import RunRecord
from backend.integration import experiment_coding, experiment_live
from backend.integration.analysis_run import ExperimentTransaction
from backend.integration.experiment_design_store import ExperimentDesignStore
from backend.models import ExperimentEvent


def run_progress(
    transaction: ExperimentTransaction, run: RunRecord, previous: RunProgress | None,
) -> RunProgress:
    db = transaction.db
    # Each public transition appends an event in the same transaction. Avoid
    # loading the full policy and candidate while the worker is still busy.
    after = previous.events[0].sequence if previous and previous.events else 0
    changes = select(ExperimentEvent.sequence, ExperimentEvent.stage, ExperimentEvent.summary, ExperimentEvent.created_at).where(
        ExperimentEvent.run_id == run.id, ExperimentEvent.sequence > after,
    )
    if previous and db.scalar(changes.limit(1)) is None:
        return previous

    # Coding takes the shared Design lock so all views refer to the same revision.
    coding = experiment_coding.view(db, run)
    design = Handoffs().view(ExperimentDesignStore(db), run)
    execution = experiment_live.view(db, run)
    recent = db.scalars(
        select(ExperimentEvent).where(ExperimentEvent.run_id == run.id)
        .order_by(ExperimentEvent.sequence.desc()).limit(3)
    )
    events = [RunEvent.model_validate(item) for item in recent]
    trajectory = previous.trajectory.copy() if previous else []
    if events:
        # Stop at the same journal entry as the recent events, even across a concurrent commit.
        changes = changes.where(ExperimentEvent.sequence <= events[0].sequence).order_by(ExperimentEvent.sequence)
        for sequence, stage, summary, created_at in db.execute(changes):
            if not trajectory or trajectory[-1].stage != stage:
                trajectory.append(RunTransition(sequence=sequence, stage=stage, created_at=created_at, summary=summary))
    problem = execution.blocker or coding.blocker
    return RunProgress(
        run_id=run.id, design=design.state, phase=design.phase, coverage=design.coverage,
        coding=coding.state, attempt=coding.candidate.attempt if coding.candidate else None,
        execution=execution,
        reason=design.disposition.reason if design.disposition else problem.detail if problem else None,
        trajectory=trajectory, events=events,
        # Revoking live execution alone does not stop Design or synthetic checks.
        terminal=(
            design.state in {"evidence_only", "disposition"}
            or (design.state == "policy_accepted" and coding.state in {"not_enabled", "blocked"})
            or (coding.state == "verified" and execution.state not in {"queued", "admitted", "accepted", "completed"})
        ),
    )
