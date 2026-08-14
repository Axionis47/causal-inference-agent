"""Exercise private live authorization and the exact conversation artifact contract."""

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from conftest import PASSWORD
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from test_analysis_run import RELATION, ROOT, apply, make_study, start, start_body
from test_experiment_coding import PINS, _author, _historical_candidate, _receipt, _seal
from test_experiment_handoff import draft, scripted

from backend.analysis_run.coding_contracts import VerificationReceipt
from backend.analysis_run.contracts import LIVE_SCOPE, canonical_bytes, fingerprint
from backend.analysis_run.design_contracts import DesignDisposition, ScientificObjection
from backend.analysis_run.design_ports import DesignConflict
from backend.analysis_run.handoffs import decision_frontier
from backend.config import settings
from backend.context.contracts import QuestionSelection
from backend.db import engine
from backend.execution import runner
from backend.integration import experiment_coding as coding
from backend.integration import experiment_discussion
from backend.integration import experiment_live as live
from backend.integration.analysis_run import ExperimentTransaction
from backend.integration.experiment_design import register_material_finding
from backend.integration.experiment_design_store import ExperimentDesignStore
from backend.jobs import app
from backend.main import app as api
from backend.models import (
    ChatTurn,
    ExperimentArtifact,
    ExperimentEvent,
    ExperimentLiveCompletion,
    ExperimentLiveIntent,
)
from backend.responses import Reply
from backend.storage import files

KIND = "verified-experiment-result"


@pytest.fixture(autouse=True)
def local_live_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "storage_dir", tmp_path)
    monkeypatch.setattr(settings(), "sandbox_queue", tmp_path / "queue")
    monkeypatch.setattr(settings(), "experiment_design_enabled", True)
    monkeypatch.setattr(settings(), "experiment_coding_enabled", True)
    monkeypatch.setattr(settings(), "experiment_live_enabled", True)
    monkeypatch.setattr(runner, "ready", lambda: {"runtime_hash": PINS})


def _study(owner, *, swapped=False, adverse=False):
    rows = []
    for cluster, values, placebo in (("A", [10], 2), ("B", [6, 6, 6], 4), ("C", [4, 4, 4], 2), ("D", [0], 4)):
        for index, outcome in enumerate(values, 1):
            rows.append([f"{cluster}{index}", cluster, int(cluster in {"A", "B"}), outcome, placebo, 1])
    manifest = {
        "schema_version": 1,
        "eligible_rows": 8,
        "cluster_count": 4,
        "assigned_count": 2,
        "eligible_membership_sha256": fingerprint(sorted([row[0], row[1], bool(row[2])] for row in rows)),
    }
    if swapped:
        rows[0][0] = "unregistered-unit"
    if adverse:
        rows[0][4] = 4
    rows.append(["excluded-row", "A", 1, 90, 90, 0])
    return make_study(owner, width=8, rows=[row + ["unused"] * 2 for row in rows],
                      roster_manifest=canonical_bytes(manifest).decode())


def _verified(owner, monkeypatch, study, *, live_scope=True, valid_adverse=False):
    monkeypatch.setattr(settings(), "experiment_live_enabled", live_scope)
    outcomes = ["zero_imbalance", "balance_caution"] if valid_adverse else ["zero_imbalance"]
    _study, run_id, digest = _seal(owner, monkeypatch, study=study, balance_outcomes=outcomes)
    assert owner.get(f"{ROOT}/{run_id}").json()["capability_scope"] == (LIVE_SCOPE if live_scope else "design-handoff-1")
    monkeypatch.setattr(coding.experiment_program_candidate, "author", _historical_candidate)
    monkeypatch.setattr(coding.runtime, "verify", _receipt)

    async def seal_in_worker():
        async with app.open_async():
            await asyncio.to_thread(coding.process, run_id, 1, digest)

    asyncio.run(seal_in_worker())
    with Session(engine()) as db:
        intent = db.scalar(select(ExperimentLiveIntent).where(ExperimentLiveIntent.run_id == run_id))
        if not live_scope:
            assert intent is None
            return run_id, None
        assert intent and intent.delivery_id and intent.state == "queued"
        assert db.scalar(text("select queue_name from procrastinate_jobs where id=:id"),
                         {"id": intent.delivery_id}) == "experiment-live"
        return run_id, intent.id


def _fake_isolated_supervisor(monkeypatch, tmp_path):
    submitted = {}
    accepted = set()
    released = set()
    computations = []

    def prepare(identity, code, csv, inputs, runtime_hash, *, gated):
        assert gated and csv == b""
        assert set(inputs) == {"synthetic-request.json", "cluster_runtime.py"}
        assert b"excluded-row" not in inputs["synthetic-request.json"]
        ticket = runner.PreparedRun(
            identity, tmp_path / str(identity), "test-private-receipt", runner.digest(inputs["synthetic-request.json"]),
            runtime_hash,
        )
        submitted[identity] = inputs
        return ticket

    def await_acceptance(ticket):
        assert ticket.identity in submitted and ticket.identity not in computations
        assert _state(ticket.identity) == "admitted"
        accepted.add(ticket.identity)

    def release(ticket):
        assert ticket.identity in accepted and _state(ticket.identity) == "accepted"
        released.add(ticket.identity)

    def collect(ticket, code, *, gated):
        assert gated and ticket.identity in released
        computations.append(ticket.identity)
        folder = tmp_path / str(ticket.identity)
        folder.mkdir()
        for name, raw in submitted[ticket.identity].items():
            (folder / name).write_bytes(raw)
        (folder / "code.py").write_text(code)
        subprocess.run(
            [sys.executable, "-I", str(folder / "code.py")], cwd=folder,
            env={"INPUTS_DIR": str(folder), "PATH": os.defpath}, check=True, capture_output=True,
        )
        result = (folder / "live-result.json").read_bytes()
        key = f"test-runtime/{ticket.identity}.json"
        files().put(key, result)
        return {"ok": True, "runtime_hash": ticket.runtime_hash,
                "files": {"live-result.json": {"key": key, "sha256": runner.digest(result)}}}

    monkeypatch.setattr(runner, "prepare", prepare)
    monkeypatch.setattr(runner, "await_acceptance", await_acceptance)
    monkeypatch.setattr(runner, "release", release)
    monkeypatch.setattr(runner, "collect", collect)
    return computations


def _state(identity):
    with Session(engine()) as db:
        return db.get(ExperimentLiveIntent, identity).state


def _execution(owner, run):
    result = owner.get(f"{ROOT}/{run}/execution")
    assert result.status_code == 200, result.text
    return result.json()


def _revoke(owner, run):
    result = owner.post(f"{ROOT}/{run}/execution/revoke", json={})
    assert result.status_code == 200, result.text
    assert result.json()["state"] == "revoked"


def _artifact(owner, study, run, intent):
    locator = _execution(owner, run)["artifact"]
    location = (
        f"/api/conversations/{study.conversation}/analysis-runs/{run}/artifacts/{locator['id']}/{locator['version']}"
    )
    result = owner.get(location, params={"kind": KIND})
    assert result.status_code == 200, result.text
    with Session(engine()) as db:
        assert db.scalar(select(func.count()).select_from(ExperimentArtifact)) == 1
        assert db.scalar(select(func.count()).select_from(ExperimentEvent).where(
            ExperimentEvent.run_id == run, ExperimentEvent.stage == "live_published",
        )) == 1
        assert db.get(ExperimentLiveCompletion, intent) is not None
    return location, result.json()


@pytest.mark.parametrize("current_design", [True, False], ids=["current-design", "historical-design"])
def test_generated_live_result_uses_exact_policy_projection_and_chat_binding(
    owner, monkeypatch, tmp_path, current_design,
):
    study = make_study(owner, width=5, rows=[["id-1", "0", "6", "out-of-scope", "unused"]])
    proposed = draft(study)
    policy = proposed.policy
    assert policy is not None
    scripted(monkeypatch, proposed)
    run_id = UUID(start(owner, study)["id"])
    from backend.integration.experiment_design import process as design

    design(run_id)
    accepted = owner.get(f"{ROOT}/{run_id}/design").json()["policy"]
    _author(monkeypatch, [])
    monkeypatch.setattr(coding.experiment_program_candidate, "verify", _receipt)
    if not current_design:
        reopen = ExperimentDesignStore.checkpoint

        def checkpoint_without_current_review(store, identity):
            version, checkpoint = reopen(store, identity)
            return version, checkpoint.model_copy(update={"scientific_review": None})

        monkeypatch.setattr(ExperimentDesignStore, "checkpoint", checkpoint_without_current_review)

    coding.process(run_id, 1, accepted["digest"])
    with Session(engine()) as db:
        intent = db.scalar(select(ExperimentLiveIntent).where(ExperimentLiveIntent.run_id == run_id))
        assert intent is not None
        if not current_design:
            assert intent.state == "blocked" and intent.blocker["code"] == "design_verification_stale"
            assert intent.grant is None and intent.delivery_id is None and intent.projection_sha256 is None
            return
        assert intent.grant["roster"] is None
        identity = intent.id

    submissions = []

    def prepare(run, code, csv, inputs, runtime_hash, *, gated):
        assert gated and b"out-of-scope" not in csv
        assert csv.splitlines() == [b"worker,assignment,hours", b"id-1,0,6"]
        assert set(inputs) == {"request.json", "program.py"}
        ticket = runner.PreparedRun(run, tmp_path / str(run), "record.json", fingerprint(inputs["request.json"].decode()), runtime_hash)
        submissions.append(ticket.request_hash)
        return ticket

    def collect(ticket, code, *, gated, aggregate_only):
        assert gated and aggregate_only == "program-result.json"
        raw = canonical_bytes({"source_rows": 1, "results": {"primary": [{"metrics": {"estimate": 2}}]}, "checks": {}})
        files().put("test-program-result.json", raw)
        return {
            "ok": True, "runtime_hash": ticket.runtime_hash, "request_hash": ticket.request_hash,
            "files": {aggregate_only: {"key": "test-program-result.json", "sha256": runner.digest(raw)}},
        }

    monkeypatch.setattr(runner, "prepare", prepare)
    monkeypatch.setattr(runner, "await_acceptance", lambda _: None)
    monkeypatch.setattr(runner, "release", lambda _: None)
    monkeypatch.setattr(runner, "collect", collect)
    live.process(identity)
    live.process(identity)
    assert len(submissions) == 1
    _, body = _artifact(owner, study, run_id, identity)
    assert body["result"]["schema_version"] == 2
    assert body["result"]["results"][0]["cells"] == [{"index": [], "metrics": {"estimate": 2.0}}]
    with Session(engine()) as db:
        cid = UUID(str(study.conversation))
        discussion = experiment_discussion.ConversationAnalysisDiscussion(db)
        material = discussion.views(cid, [run_id], discussion.capture(cid))
        assert material[0].result["facts"]["primary.estimate"] == 2
        assert discussion.views(uuid4(), [run_id], discussion.capture(cid)) == []


@pytest.mark.parametrize(("adverse", "valid_adverse"), [(False, False), (True, False), (True, True)])
def test_live_cluster_publishes_exact_result_and_scope_once(owner, monkeypatch, tmp_path, adverse, valid_adverse):
    study = _study(owner, adverse=adverse)
    run, intent = _verified(owner, monkeypatch, study, valid_adverse=valid_adverse)
    computations = _fake_isolated_supervisor(monkeypatch, tmp_path)
    live.process(intent)
    live.process(intent)
    assert computations == [intent]
    location, body = _artifact(owner, study, run, intent)
    result = body["result"]
    assert result["primary"] == {
        "effect": {"numerator": "6", "denominator": "1"}, "p_value": {"numerator": "1", "denominator": "3"},
    }
    assert result["placebo"]["p_value"] == {"numerator": "1", "denominator": "1"}
    assert Fraction(**{key: int(value) for key, value in result["placebo"]["effect"].items()}) == int(adverse)
    check = result["checks"][0]
    assert check["status"] == ("adverse" if adverse else "passed")
    assert check["consequence"] == ("Qualify interpretation" if adverse and not valid_adverse else None)
    assert check["outcome"] == ("balance_caution" if valid_adverse else None if adverse else "zero_imbalance")
    assert result["scope"] == {
        "source_rows": 9, "eligible_rows": 8, "excluded_rows": 1, "cluster_count": 4, "assigned_count": 2,
    }

    discovery = owner.get(f"/api/conversations/{study.conversation}/analysis-results").json()
    assert discovery["artifacts"][0] == body["artifact"] | {"run_id": str(run), "title": "What is the effect of assignment among eligible units?"}
    assert discovery["next_offset"] is None
    assert owner.get(location[:-1] + "2", params={"kind": KIND}).status_code == 404
    assert owner.get(location, params={"kind": "other"}).status_code == 404
    assert owner.get(location.replace(body["artifact"]["id"], str(uuid4())), params={"kind": KIND}).status_code == 404
    assert owner.get(location.replace(study.conversation, str(uuid4())), params={"kind": KIND}).status_code == 404
    with TestClient(api, headers={"X-Causal-Client": "web"}) as other:
        assert other.post("/api/auth/login", json={"email": "other@example.com", "password": PASSWORD}).status_code == 200
        assert other.get(location, params={"kind": KIND}).status_code == 404

    files().path(live._result_key(intent)).write_text('{"corrupt":true}')
    assert owner.get(location, params={"kind": KIND}).status_code == 503
    assert computations == [intent]


def test_swapped_same_count_roster_never_dispatches(owner, monkeypatch, tmp_path):
    study = _study(owner, swapped=True)
    run, intent = _verified(owner, monkeypatch, study)
    _fake_isolated_supervisor(monkeypatch, tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("An invalid roster must never be sent to the trusted runner.")

    monkeypatch.setattr(runner, "prepare", forbidden)
    live.process(intent)
    execution = _execution(owner, run)
    assert execution["state"] == "blocked" and execution["blocker"]["code"] == "roster_mismatch"
    assert owner.get(f"/api/conversations/{study.conversation}/analysis-results").json()["artifacts"] == []


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("candidate", "verification_mismatch"),
        ("fixture_replacement", "grant_mismatch"),
        ("gate_version", "verification_profile_stale"),
        ("no_profile", "verification_profile_stale"),
        ("runtime", "verification_runtime_stale"),
    ],
)
def test_incompatible_verification_never_reads_source_rows(owner, monkeypatch, change, code):
    study = _study(owner)
    run, intent = _verified(owner, monkeypatch, study)
    if change == "fixture_replacement":
        def read_changed_fixture(data):
            return VerificationReceipt.model_validate(data).model_copy(update={"fixture_sha256": "b" * 64})

        monkeypatch.setattr(live, "VerificationReceipt", SimpleNamespace(model_validate=read_changed_fixture))
    elif change == "runtime":
        monkeypatch.setattr(runner, "ready", lambda: {"runtime_hash": "b" * 64})
    elif change == "gate_version":
        profile = live.runtime.fixed_verification_profile().model_copy(update={"gate_sha256": "b" * 64})
        monkeypatch.setattr(live.runtime, "fixed_verification_profile", lambda: profile)
    else:
        reopen = live._current
        field = {"candidate_id": uuid4()} if change == "candidate" else {"profile": None}

        def reopen_changed_receipt(db, identity):
            current = reopen(db, identity)
            assert current is not None
            return replace(current, receipt=current.receipt.model_copy(update=field))

        monkeypatch.setattr(live, "_current", reopen_changed_receipt)

    def forbidden(*_args, **_kwargs):
        pytest.fail("Incompatible verification cannot read the frozen rows or stage execution.")

    monkeypatch.setattr(type(files()), "read", forbidden)
    monkeypatch.setattr(runner, "prepare", forbidden)
    live.process(intent)

    execution = _execution(owner, run)
    assert execution["state"] == "blocked" and execution["blocker"]["code"] == code
    assert execution["artifact"] is None


def test_missing_mandatory_live_check_blocks_every_chat_fact(owner, monkeypatch, tmp_path):
    study = _study(owner)
    run, intent = _verified(owner, monkeypatch, study)
    _fake_isolated_supervisor(monkeypatch, tmp_path)
    original = runner.collect

    def incomplete(*args, **kwargs):
        receipt = original(*args, **kwargs)
        previous = receipt["files"]["live-result.json"]
        content = json.loads(files().read(previous["key"], previous["sha256"]))
        content["checks"] = {}
        raw = canonical_bytes(content)
        key = f"test-runtime/{intent}/incomplete.json"
        files().put(key, raw)
        receipt["files"]["live-result.json"] = {"key": key, "sha256": runner.digest(raw)}
        return receipt

    monkeypatch.setattr(runner, "collect", incomplete)
    live.process(intent)
    response = _execution(owner, run)
    assert response["artifact"] is None and response["blocker"]["code"] == "live_receipt_invalid"
    assert owner.get(f"/api/conversations/{study.conversation}/analysis-results").json()["artifacts"] == []


def test_old_design_authority_never_creates_live_intent(owner, monkeypatch):
    run, intent = _verified(owner, monkeypatch, _study(owner), live_scope=False)
    monkeypatch.setattr(settings(), "experiment_live_enabled", True)
    assert intent is None and _execution(owner, run)["state"] == "not_authorized"


def test_terminal_design_disposition_is_visible_in_execution(owner):
    study = _study(owner)
    run_id = UUID(start(owner, study)["id"])
    with Session(engine()) as db:
        run = ExperimentTransaction(db, files()).owned_run(study.owner, run_id)
        store = ExperimentDesignStore(db)
        version, state = store.checkpoint(run_id)
        state.phase = "stopped"
        state.disposition = DesignDisposition(kind="operational_failure", reason="The approved records could not be read.")
        store.save(run, version, state, "Recorded the final Design disposition.")
    result = _execution(owner, run_id)
    assert result == {
        "state": "blocked", "artifact": None,
        "blocker": {"code": "design_operational_failure", "detail": "The approved records could not be read."},
    }


@pytest.mark.parametrize("when", ["queued", "completed", None])
def test_completion_replay_and_revocation(owner, monkeypatch, tmp_path, when):
    study = _study(owner)
    run, intent = _verified(owner, monkeypatch, study)
    computations = _fake_isolated_supervisor(monkeypatch, tmp_path)
    if when == "queued":
        _revoke(owner, run)
        live.process(intent)
        assert not computations
    else:
        def interrupted(*args):
            raise RuntimeError("process interrupted just before publication")

        with monkeypatch.context() as crash:
            crash.setattr(live, "_publish", interrupted)
            with pytest.raises(RuntimeError, match="interrupted"):
                live.process(intent)
        assert computations == [intent] and _execution(owner, run)["state"] == "completed"
        if when == "completed":
            _revoke(owner, run)
        monkeypatch.setattr(settings(), "experiment_live_enabled", False)

        def unavailable(*args, **kwargs):
            pytest.fail("Completed receipts must publish without an available computing worker.")

        monkeypatch.setattr(runner, "prepare", unavailable)
        live.process(intent)
        live.process(intent)
        assert computations == [intent]
    if when is None:
        _artifact(owner, study, run, intent)
    else:
        assert _execution(owner, run)["state"] == "revoked"
        assert owner.get(f"/api/conversations/{study.conversation}/analysis-results").json()["artifacts"] == []


def test_admitted_policy_is_locked_against_material_reopen(owner, monkeypatch):
    run, intent = _verified(owner, monkeypatch, _study(owner))
    assert live._admit(intent) is not None
    with pytest.raises(DesignConflict, match="live execution was admitted"):
        _reopen(run)


def _reopen(run):
    with Session(engine()) as db:
        design_version, checkpoint = ExperimentDesignStore(db).checkpoint(run)
    finding = ScientificObjection(
        evidence_key=RELATION, decision_ids=["eligibility"], explanation="Revisit timing.",
    )
    return register_material_finding(run, design_version, decision_frontier(checkpoint), finding)


def test_queued_grant_fenced_when_an_affected_policy_reopens(owner, monkeypatch):
    run, intent = _verified(owner, monkeypatch, _study(owner))
    assert _reopen(run)

    def forbidden(*args, **kwargs):
        pytest.fail("A queued grant for a superseded policy cannot dispatch.")

    monkeypatch.setattr(runner, "prepare", forbidden)
    live.process(intent)
    assert _execution(owner, run)["state"] == "waiting_for_verification"


def test_live_launch_links_only_the_exact_prior_admission(owner, monkeypatch):
    study = _study(owner)
    run, intent = _verified(owner, monkeypatch, study)
    assert live._admit(intent) is not None

    body = start_body(owner, study)
    retry = start(owner, study, body)
    assert start(owner, study, body)["id"] == retry["id"]
    events = owner.get(f"{ROOT}/{retry['id']}/events").json()
    link = [event for event in events if event["stage"] == "prior_live_admission"]
    assert len(link) == 1 and link[0]["operation_id"] == str(run)

    new_question = "What was the original assignment rate?"
    turn = uuid4()
    reply = Reply(text="Use a different finalized question.", analysis_brief=QuestionSelection(question=new_question))
    with Session(engine()) as db:
        db.add(ChatTurn(
            id=turn, conversation_id=UUID(study.conversation), number=1, submission_id=uuid4(), request_hash="a" * 64,
            text="Use a different finalized question.", inputs={"mode": "context", "context_revision_id": str(study.revision)},
            status="succeeded", stage="complete", reply=reply.model_dump(mode="json"), trace_id=uuid4(),
        ))
        db.commit()
    apply(owner, study, turn)
    unrelated_question = start(owner, study)
    unrelated_dataset = start(owner, _study(owner))
    assert unrelated_question["question"] == new_question
    for unrelated in (unrelated_question, unrelated_dataset):
        events = owner.get(f"{ROOT}/{unrelated['id']}/events").json()
        assert [event["stage"] for event in events] == ["evidence_ready"]
