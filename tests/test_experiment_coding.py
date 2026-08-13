"""Exercise the durable Coding boundary with no access to the dataset artifact."""

import asyncio
import json
from uuid import UUID, uuid5

import pytest
from conftest import PASSWORD
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session
from test_analysis_run import RELATION, ROOT, independent, make_study, start
from test_experiment_handoff import draft, get_design, scripted

from backend import model_access
from backend.analysis_run.coding_contracts import (
    CodingCandidate,
    CodingProposal,
    VerificationCheck,
    VerificationReceipt,
)
from backend.analysis_run.coding_plan import OPERATIONS, materialize
from backend.analysis_run.contracts import fingerprint
from backend.analysis_run.design_contracts import CoverageReview, ScientificObjection
from backend.analysis_run.design_ports import DesignConflict
from backend.analysis_run.handoffs import decision_frontier
from backend.analysis_run.program_contracts import ProgramInvalid, ProgramSubmission
from backend.config import settings
from backend.db import engine
from backend.integration import experiment_coding as coding
from backend.integration import experiment_coding_runtime as runtime
from backend.integration import experiment_program_author, experiment_program_candidate
from backend.integration.experiment_design import process as run_design
from backend.integration.experiment_design import read_coding_handoff, register_material_finding
from backend.integration.experiment_design_store import ExperimentDesignStore
from backend.jobs import app
from backend.models import ExperimentCandidate, ExperimentCoding, ExperimentEvent, ExperimentVerification, now

PINS = "a" * 64


@pytest.fixture(autouse=True)
def settings_for_coding(monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "storage_dir", tmp_path)
    monkeypatch.setattr(settings(), "experiment_design_enabled", True)
    monkeypatch.setattr(settings(), "experiment_coding_enabled", True)


def _proposal(study):
    proposal = draft(study, "cluster.uniform_fixed_count")
    policy = proposal.policy
    eligibility = policy.data.bindings[0].model_copy(update={
        "id": "roster_flag", "column_id": study.columns[5], "meaning": "Eligibility flag.",
    })
    policy.data.bindings.append(eligibility)
    policy.data.eligible_records = "extra_2 = 1"
    policy.checks[0].valid_outcomes = ["true"]
    policy.checks[0].adverse_outcomes = []
    return proposal


def _seal(owner, monkeypatch, *, supported=True, study=None, balance_outcomes=None):
    if study is None:
        study = make_study(owner, width=8)
    proposed = _proposal(study) if supported else draft(study)
    if balance_outcomes is not None:
        proposed.policy.checks[0].valid_outcomes = balance_outcomes
        proposed.policy.checks[0].adverse_outcomes = [name for name in balance_outcomes if name == "balance_caution"]
    scripted(monkeypatch, proposed)
    original = model_access.structured

    def structured(request):
        output = original(request)
        if isinstance(output, CoverageReview):
            extra = study.columns[5]
            unused = next(group for group in output.groups if group.disposition == "unused")
            relevant = next(group for group in output.groups if group.disposition == "relevant")
            if extra in unused.column_ids:
                unused.column_ids.remove(extra)
                relevant.column_ids.append(extra)
        return output

    monkeypatch.setattr(model_access, "structured", structured)
    run = start(owner, study)
    run_design(UUID(run["id"]))
    ready = get_design(owner, run)
    assert ready["state"] == "policy_accepted", ready
    return study, UUID(run["id"]), ready["policy"]["digest"]


def _view(owner, run_id):
    read = owner.get(f"{ROOT}/{run_id}/coding")
    assert read.status_code == 200, read.text
    return read.json()


def _author(monkeypatch, calls):
    def propose(self, schema, instruction, payload, **options):
        assert schema is ProgramSubmission
        assert "never-expose-rows" not in json.dumps(payload)
        assert payload["fixed_environment"]["packages"]["statsmodels"]
        bindings = payload["policy"]["data"]["bindings"]
        assert payload["fixture_columns"] == [item["id"] for item in bindings]
        assert all("column_id" not in item for item in bindings)
        calls.append(payload["policy_digest"])
        suffix = "return {}" if "previous_source" not in payload else "return dict()"
        return ProgramSubmission(source="def run_step(step_id, inputs, parameters):\n    " + suffix)

    monkeypatch.setattr(experiment_program_author.VertexDesign, "ask", propose)


def _historical_candidate(handoff, **kwargs):
    policy = handoff.policy.scientific_policy
    plan = materialize(policy, CodingProposal(operations=[
        {"step_id": step.id, "operation": OPERATIONS[step.method.id]} for step in policy.steps
    ]))
    candidate = CodingCandidate(
        id=uuid5(handoff.policy.snapshot.run_id, handoff.policy.digest), policy_digest=handoff.policy.digest,
        plan_sha256=fingerprint(plan.model_dump(mode="json")), dispatch_sha256="0" * 64,
        requirements_sha256=handoff.environment.requirements_sha256, plan=plan,
    )
    return candidate.model_copy(update={"dispatch_sha256": fingerprint(runtime.dispatch_for(handoff, candidate))})


def _receipt(handoff, candidate):
    return VerificationReceipt(
        candidate_id=candidate.id, policy_digest=candidate.policy_digest, plan_sha256=candidate.plan_sha256,
        dispatch_sha256=candidate.dispatch_sha256, requirements_sha256=candidate.requirements_sha256,
        runtime_sha256=PINS, fixture_sha256=PINS, verifier_sha256=PINS, verified_at=now(),
        profile=(
            experiment_program_candidate.experiment_program_runtime.verification_profile()
            if candidate.program_sha256 is not None else runtime.verification_profile()
        ),
        frozen_inputs_sha256=fingerprint(handoff.policy.snapshot.model_dump(mode="json")),
        checks=[VerificationCheck(name="test_verifier", passed=True, detail="Substituted in the storage test.")],
    )


def test_active_coding_restarts_on_saved_candidate_and_owner_can_reopen_receipt(owner, monkeypatch):
    study, identity, digest = _seal(owner, monkeypatch)
    author_calls = []
    _author(monkeypatch, author_calls)
    assert _view(owner, identity)["state"] == "queued"
    with Session(engine()) as db:
        queued = db.get(ExperimentCoding, (identity, 1))
        assert db.scalar(text("select lock from procrastinate_jobs where id = :id"), {"id": queued.delivery_id}) == (
            f"experiment:{identity}"
        )
        assert db.scalar(text("select count(*) from procrastinate_jobs where task_name = 'experiment.coding'")) == 1

    def unavailable(*args):
        raise runtime.RuntimeUnavailable("The test runtime is paused.")

    monkeypatch.setattr(experiment_program_candidate, "verify", unavailable)
    with pytest.raises(runtime.RuntimeUnavailable):
        coding.process(identity, 1, digest)
    first = _view(owner, identity)
    assert first["state"] == "verifying" and first["receipt"] is None

    monkeypatch.setattr(experiment_program_candidate, "verify", _receipt)
    coding.process(identity, 1, digest)
    coding.process(identity, 1, digest)
    verified = _view(owner, identity)
    assert verified["state"] == "verified"
    assert verified["candidate"] == first["candidate"]
    assert verified["receipt"]["candidate_id"] == first["candidate"]["id"]
    assert author_calls == [digest]

    with Session(engine()) as db:
        assert db.scalar(select(func.count()).select_from(ExperimentCandidate)) == 1
        assert db.scalar(select(func.count()).select_from(ExperimentVerification)) == 1
        with pytest.raises(DBAPIError, match="immutable"):
            db.execute(text("update experiment_candidates set record = record"))
    with independent(owner) as second:
        assert _view(second, identity) == verified
        second.post("/api/auth/logout")
        assert second.post("/api/auth/login", json={"email": "other@example.com", "password": PASSWORD}).status_code == 200
        assert second.get(f"{ROOT}/{identity}/coding").status_code == 404

    with pytest.raises(DesignConflict):
        read_coding_handoff(study.owner, identity, expected_revision=1, expected_digest=PINS)


def test_coding_attempts_unregistered_method_and_preserves_original_policy(owner, monkeypatch):
    _study, identity, digest = _seal(owner, monkeypatch, supported=False)
    author_calls = []
    _author(monkeypatch, author_calls)
    verified_attempts = []
    finding = "Independent synthetic check disagreed on the declared estimate. " + "Input types " * 30

    def challenge(handoff, candidate):
        verified_attempts.append(candidate.id)
        if candidate.attempt == 1:
            raise ProgramInvalid(finding)
        return _receipt(handoff, candidate)

    monkeypatch.setattr(experiment_program_candidate, "verify", challenge)
    coding.process(identity, 1, digest)
    coding.process(identity, 1, digest)
    verified = _view(owner, identity)
    assert verified["state"] == "verified"
    assert verified["candidate"]["attempt"] == 2
    assert verified["candidate"]["plan"]["steps"][0]["operation"] == "panel.difference_in_differences"
    assert get_design(owner, {"id": identity})["policy"]["digest"] == digest
    assert author_calls == [digest, digest]
    assert len(set(verified_attempts)) == 2
    with Session(engine()) as db:
        attempts = list(db.scalars(select(ExperimentCandidate).order_by(ExperimentCandidate.attempt)))
        assert [attempt.attempt for attempt in attempts] == [1, 2]
        assert db.get(ExperimentVerification, attempts[0].id) is None
        assert db.get(ExperimentVerification, attempts[1].id) is not None
        event = db.scalar(select(ExperimentEvent).where(
            ExperimentEvent.run_id == identity, ExperimentEvent.stage == "coding_repair",
        ))
        assert event is not None and "disagreed on the declared estimate" in event.summary
        assert len(event.summary) <= 200 and event.summary.endswith("…")


def test_invalidated_policy_cannot_publish_a_stale_synthetic_receipt(owner, monkeypatch):
    _study, identity, digest = _seal(owner, monkeypatch)
    _author(monkeypatch, [])

    def reopen_typed(handoff, candidate):
        with Session(engine()) as db:
            version, state = ExperimentDesignStore(db).checkpoint(identity)
        assert register_material_finding(identity, version, decision_frontier(state), ScientificObjection(
            evidence_key=RELATION, decision_ids=["eligibility"], explanation="Revisit timing.",
        ))
        return _receipt(handoff, candidate)

    monkeypatch.setattr(experiment_program_candidate, "verify", reopen_typed)
    coding.process(identity, 1, digest)
    active = _view(owner, identity)
    assert active["state"] == "waiting_for_policy" and active["candidate"] is None
    with Session(engine()) as db:
        assert db.scalar(select(func.count()).select_from(ExperimentCandidate)) == 1
        assert db.scalar(select(func.count()).select_from(ExperimentVerification)) == 0


def test_existing_accepted_policy_enqueues_once_when_private_coding_enabled(owner, monkeypatch):
    monkeypatch.setattr(settings(), "experiment_coding_enabled", False)
    _study, identity, digest = _seal(owner, monkeypatch)
    disabled = _view(owner, identity)
    assert disabled["state"] == "not_enabled" and disabled["policy_digest"] == digest
    monkeypatch.setattr(settings(), "experiment_coding_enabled", True)
    coding.enqueue_existing()
    coding.enqueue_existing()
    assert _view(owner, identity)["state"] == "queued"
    with Session(engine()) as db:
        assert db.scalar(select(func.count()).select_from(ExperimentCoding)) == 1
        assert db.scalar(text("select count(*) from procrastinate_jobs where task_name = 'experiment.coding'")) == 1


def test_changed_candidate_is_rejected_before_the_verifier_queries_runtime(owner, monkeypatch):
    study, identity, digest = _seal(owner, monkeypatch)
    _author(monkeypatch, [])
    handoff = read_coding_handoff(study.owner, identity, expected_revision=1, expected_digest=digest)
    candidate = experiment_program_candidate.author(handoff)
    changed = CodingCandidate.model_validate(candidate.model_dump() | {"plan_sha256": PINS})

    def forbidden(*args):
        pytest.fail("No runtime access before exact candidate validation.")

    monkeypatch.setattr(runtime.runner, "ready", forbidden)
    with pytest.raises(runtime.CandidateChanged):
        experiment_program_candidate.verify(handoff, changed)


def test_coding_handoff_enqueues_inside_sync_transaction_while_worker_pool_is_open(owner, monkeypatch):
    async def seal_with_worker_pool():
        async with app.open_async():
            return await asyncio.to_thread(_seal, owner, monkeypatch)

    _study, identity, digest = asyncio.run(seal_with_worker_pool())
    assert _view(owner, identity)["state"] == "queued"
    assert _view(owner, identity)["policy_digest"] == digest
