"""Exercise private live authorization and the exact conversation artifact contract."""

import json
from dataclasses import replace
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from conftest import PASSWORD
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from test_analysis_run import QUESTION, ROOT, apply, make_study, start, start_body
from test_experiment_coding import PINS, _author, _receipt, _reopen, _seal

from backend import model_access
from backend.analysis_run.coding_contracts import VerificationReceipt
from backend.analysis_run.contracts import LIVE_SCOPE, canonical_bytes
from backend.analysis_run.design_contracts import DesignDisposition
from backend.analysis_run.design_ports import DesignConflict
from backend.chat.contracts import Interpretation
from backend.config import settings
from backend.context.contracts import QuestionSelection
from backend.datasets.application import DatasetLibrary
from backend.db import engine
from backend.execution import runner
from backend.integration import experiment_coding as coding
from backend.integration import experiment_live as live
from backend.integration.analysis_run import ExperimentTransaction
from backend.integration.chat import run_chat_turn
from backend.integration.experiment_design_store import ExperimentDesignStore
from backend.integration.experiment_progress import run_progress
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
    monkeypatch.setattr(settings(), "sandbox_queue", tmp_path / "queue")
    monkeypatch.setattr(settings(), "experiment_design_enabled", True)
    monkeypatch.setattr(settings(), "experiment_coding_enabled", True)
    monkeypatch.setattr(settings(), "experiment_live_enabled", True)
    monkeypatch.setattr(runner, "ready", lambda: {"runtime_hash": PINS})
    monkeypatch.setattr(coding.experiment_program_candidate, "verify", _receipt)


def _study(owner):
    return make_study(owner, width=8, rows=[
        [unit, cluster, assignment, outcome, placebo, 1, "out-of-scope", "unused"]
        for unit, cluster, assignment, outcome, placebo in [
            ("A1", "A", 1, 10, 2), ("B1", "B", 1, 6, 4), ("C1", "C", 0, 4, 2), ("D1", "D", 0, 0, 4),
        ]
    ])


def _verified(owner, monkeypatch, study, *, live_scope=True):
    monkeypatch.setattr(settings(), "experiment_live_enabled", live_scope)
    _, run_id, digest = _seal(owner, monkeypatch, study=study)
    assert owner.get(f"{ROOT}/{run_id}").json()["capability_scope"] == (LIVE_SCOPE if live_scope else "design-handoff-1")
    coding.process(run_id, 1, digest, model=_author([]))
    with Session(engine()) as db:
        intent = db.scalar(select(ExperimentLiveIntent).where(ExperimentLiveIntent.run_id == run_id))
        if not live_scope:
            assert intent is None
            return run_id, None
        assert intent and intent.delivery_id and intent.state == "queued"
        assert db.scalar(text("select queue_name from procrastinate_jobs where id=:id"),
                         {"id": intent.delivery_id}) == "experiment-live"
        return run_id, intent.id


def _supervisor(monkeypatch, tmp_path, *, status="passed", outcome="zero_imbalance"):
    """Check gated submission and supply a controlled aggregate from the isolated program."""
    accepted = set()
    released = set()
    computations = []

    def prepare(identity, code, csv, inputs, runtime_hash, *, gated):
        assert gated and set(inputs) == {"request.json", "program.py"}
        assert csv.splitlines() == [
            b"eligible_unit,cluster,original_assignment,outcome,placebo,roster_flag",
            b"A1,A,1,10,2,1", b"B1,B,1,6,4,1", b"C1,C,0,4,2,1", b"D1,D,0,0,4,1",
        ]
        return runner.PreparedRun(
            identity, tmp_path / str(identity), "test-private-receipt", runner.digest(inputs["request.json"]), runtime_hash,
        )

    def await_acceptance(ticket):
        assert _state(ticket.identity) == "admitted"
        accepted.add(ticket.identity)

    def release(ticket):
        assert ticket.identity in accepted and _state(ticket.identity) == "accepted"
        released.add(ticket.identity)

    def collect(ticket, code, *, gated, aggregate_only):
        assert gated and ticket.identity in released and aggregate_only == "program-result.json"
        computations.append(ticket.identity)
        raw = canonical_bytes({
            "source_rows": 4, "results": {"primary": [{"metrics": {"estimate": 6}}]},
            "checks": {"pre_placebo": {"status": status, "outcome": outcome}} if status else {},
        })
        key = f"test-runtime/{ticket.identity}.json"
        files().put(key, raw)
        return {
            "ok": True, "runtime_hash": ticket.runtime_hash, "request_hash": ticket.request_hash,
            "files": {aggregate_only: {"key": key, "sha256": runner.digest(raw)}},
        }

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


def test_stale_design_cannot_receive_live_grant(owner, monkeypatch):
    _, run, digest = _seal(owner, monkeypatch, study=_study(owner))
    reopen = ExperimentDesignStore.checkpoint

    def without_review(store, identity):
        version, checkpoint = reopen(store, identity)
        return version, checkpoint.model_copy(update={"scientific_review": None})

    monkeypatch.setattr(ExperimentDesignStore, "checkpoint", without_review)
    coding.process(run, 1, digest, model=_author([]))
    with Session(engine()) as db:
        intent = db.scalar(select(ExperimentLiveIntent).where(ExperimentLiveIntent.run_id == run))
        assert intent.state == "blocked" and intent.blocker["code"] == "design_verification_stale"
        assert intent.grant is None and intent.delivery_id is None and intent.projection_sha256 is None


def test_live_result_uses_exact_policy_projection_and_chat_binding(owner, monkeypatch, tmp_path):
    study = _study(owner)
    run, intent = _verified(owner, monkeypatch, study)
    computations = _supervisor(monkeypatch, tmp_path)
    live.process(intent)
    live.process(intent)
    assert computations == [intent]
    location, body = _artifact(owner, study, run, intent)
    result = body["result"]
    assert result["schema_version"] == 2 and result["source_rows"] == 4
    assert result["results"][0]["cells"] == [{"index": [], "metrics": {"estimate": 6.0}}]
    assert result["checks"] == [
        {"id": "pre_placebo", "status": "passed", "outcome": "zero_imbalance", "consequence": None},
    ]

    catalog = f"/api/conversations/{study.conversation}/analysis-results"
    discovery = owner.get(catalog).json()
    assert owner.get(catalog, params={"search": "ASSIGNMENT"}).json() == discovery
    assert owner.get(catalog, params={"search": "%_"}).json()["artifacts"] == []
    locator, = discovery["artifacts"]
    assert locator.pop("published_at")
    assert locator == body["artifact"] | {"run_id": str(run), "title": QUESTION}
    assert discovery["next_offset"] is None
    assert owner.get(location[:-1] + "2", params={"kind": KIND}).status_code == 404
    assert owner.get(location, params={"kind": "other"}).status_code == 404
    assert owner.get(location.replace(body["artifact"]["id"], str(uuid4())), params={"kind": KIND}).status_code == 404
    assert owner.get(location.replace(study.conversation, str(uuid4())), params={"kind": KIND}).status_code == 404
    with TestClient(api, headers={"X-Causal-Client": "web"}) as other:
        assert other.post("/api/auth/login", json={"email": "other@example.com", "password": PASSWORD}).status_code == 200
        assert other.get(location, params={"kind": KIND}).status_code == 404

    packets = []

    def discuss(request):
        packet = request.payload
        packets.append(packet)
        if request.response_model is Interpretation:
            return Interpretation()
        if not packet["analyses"]:
            return Reply(text="Select the saved result to discuss it.")
        handle = next(key for key, item in packet["numeric_evidence"].items() if item["reference"] == "a1.primary.estimate")
        return Reply(text="The estimate was 6.", numbers=[{"source": handle, "value": 6}],
                     analysis_references=["a1"], context_keys=[] if "validation_error" in packet else ["invalid.key"])

    monkeypatch.setattr(model_access, "structured", discuss)
    base = f"/api/conversations/{study.conversation}"
    selected = {"text": "What was the estimate?", "submission_id": str(uuid4()), "expected_turn": 0, "analysis_ids": [str(run)]}
    other = _study(owner)
    assert owner.post(f"/api/conversations/{other.conversation}/turns", json=selected).status_code == 404
    turn = owner.post(base + "/turns", json=selected).raise_for_status().json()
    run_chat_turn(UUID(turn["id"]))
    reply = owner.get(base).json()["turns"][0]["reply"]
    assert reply["analysis_references"] == [f"analysis.{run}"]
    assert reply["numbers"] == [{"value": 6, "source": f"analysis.{run}.primary.estimate"}]
    assert len(packets) == 3 and "rejected_reply" in packets[-1] and str(run) not in json.dumps(packets)
    files().path(live._result_key(intent)).write_text('{"corrupt":true}')
    assert owner.get(location, params={"kind": KIND}).status_code == 503
    unselected = {"text": f"Can you find {run}?", "submission_id": str(uuid4()), "expected_turn": 1}
    followup = owner.post(base + "/turns", json=unselected).raise_for_status().json()
    run_chat_turn(UUID(followup["id"]))
    assert owner.get(base).json()["turns"][-1]["status"] == "succeeded"
    assert packets[-1]["analyses"] == [] and packets[-1]["analysis_references"] == []
    assert str(run) not in json.dumps(packets[-1]["history"])
    assert computations == [intent]


@pytest.mark.parametrize(
    ("status", "outcome", "consequence"),
    [("adverse", "balance_caution", "Qualify interpretation"), ("inconclusive", None, "Report no corroboration")],
)
def test_published_diagnostic_carries_its_policy_qualification(owner, monkeypatch, tmp_path, status, outcome, consequence):
    study = _study(owner)
    run, intent = _verified(owner, monkeypatch, study)
    _supervisor(monkeypatch, tmp_path, status=status, outcome=outcome)
    live.process(intent)
    _, body = _artifact(owner, study, run, intent)
    assert body["result"]["checks"] == [
        {"id": "pre_placebo", "status": status, "outcome": outcome, "consequence": consequence},
    ]


def test_changed_source_never_dispatches(owner, monkeypatch, tmp_path):
    study = _study(owner)
    run, intent = _verified(owner, monkeypatch, study)
    (source,) = tmp_path.rglob("*.csv")
    source.write_bytes(source.read_bytes().replace(b"A1,A", b"Z1,A"))

    def forbidden(*args, **kwargs):
        pytest.fail("A changed frozen source must never reach the runner.")

    monkeypatch.setattr(runner, "prepare", forbidden)
    live.process(intent)
    execution = _execution(owner, run)
    assert execution["state"] == "blocked" and execution["blocker"]["code"] == "source_integrity"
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
        runtime = live.runtime.experiment_program_runtime
        profile = runtime.verification_profile().model_copy(update={"gate_sha256": "b" * 64})
        monkeypatch.setattr(runtime, "verification_profile", lambda: profile)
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

    monkeypatch.setattr(DatasetLibrary, "read_bound_csv", forbidden)
    monkeypatch.setattr(runner, "prepare", forbidden)
    live.process(intent)

    execution = _execution(owner, run)
    assert execution["state"] == "blocked" and execution["blocker"]["code"] == code
    assert execution["artifact"] is None


def test_missing_mandatory_live_check_blocks_every_chat_fact(owner, monkeypatch, tmp_path):
    study = _study(owner)
    run, intent = _verified(owner, monkeypatch, study)
    _supervisor(monkeypatch, tmp_path, status=None)
    live.process(intent)
    response = _execution(owner, run)
    assert response["artifact"] is None and response["blocker"]["code"] == "live_receipt_invalid"
    assert owner.get(f"/api/conversations/{study.conversation}/analysis-results").json()["artifacts"] == []


def test_old_design_authority_never_creates_live_intent(owner, monkeypatch):
    study = _study(owner)
    run, intent = _verified(owner, monkeypatch, study, live_scope=False)
    params = {"conversation_id": study.conversation}
    before = owner.get(ROOT, params=params).json()["selection"]
    assert before["context_revision_id"] == str(study.revision)
    assert before["live_execution"] is False
    monkeypatch.setattr(settings(), "experiment_live_enabled", True)
    after = owner.get(ROOT, params=params).json()["selection"]
    assert after["live_execution"] is True and after["fingerprint"] != before["fingerprint"]
    assert intent is None and _execution(owner, run)["state"] == "not_authorized"


def test_terminal_design_disposition_is_visible_in_execution(owner):
    study = _study(owner)
    run_id = UUID(start(owner, study)["id"])
    with Session(engine()) as db:
        transaction = ExperimentTransaction(db, files())
        run = transaction.owned_run(study.owner, run_id)
        store = ExperimentDesignStore(db)
        version, state = store.checkpoint(run_id)
        store.append_event(run, "proposal", "Drafted a proposal.")
        initial = run_progress(transaction, run, None)
        assert run_progress(transaction, run, initial) is initial
        store.append_event(run, "proposal", "Continued the proposal.")
        store.append_event(run, "critique", "Reviewed the proposal.")
        store.append_event(run, "proposal", "Revisited the proposal.")
        state.phase = "stopped"
        state.disposition = DesignDisposition(kind="operational_failure", reason="The approved records could not be read.")
        store.save(run, version, state, "Recorded the final Design disposition.")
        updated = run_progress(transaction, run, initial)
    result = _execution(owner, run_id)
    assert result == {
        "state": "blocked", "artifact": None,
        "blocker": {"code": "design_operational_failure", "detail": "The approved records could not be read."},
    }
    response = owner.get(f"{ROOT}/{run_id}/progress")
    assert response.headers["content-type"].startswith("text/event-stream")
    progress = json.loads(response.text.removeprefix("data: "))
    assert progress["terminal"] and progress["phase"] == "stopped" and progress["execution"] == result
    journal = owner.get(f"{ROOT}/{run_id}/events").json()
    assert progress["events"] == journal[::-1][:3]
    assert progress["trajectory"] == updated.model_dump(mode="json")["trajectory"] == [
        {key: journal[i][key] for key in ("sequence", "stage", "created_at", "summary")} for i in (0, 1, 3, 4, 5)
    ]


@pytest.mark.parametrize("when", ["queued", "completed", None])
def test_completion_replay_and_revocation(owner, monkeypatch, tmp_path, when):
    study = _study(owner)
    run, intent = _verified(owner, monkeypatch, study)
    computations = _supervisor(monkeypatch, tmp_path)
    if when == "queued":
        _revoke(owner, run)
        live.process(intent)
        assert not computations
    else:
        def interrupted(*args):
            raise InterruptedError()

        with monkeypatch.context() as crash:
            crash.setattr(live, "_publish", interrupted)
            with pytest.raises(InterruptedError):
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
        base = f"/api/conversations/{study.conversation}"
        message = {"text": "Discuss this result.", "submission_id": str(uuid4()), "expected_turn": 0, "analysis_ids": [str(run)]}
        turn = owner.post(base + "/turns", json=message).raise_for_status().json()
        _revoke(owner, run)
        run_chat_turn(UUID(turn["id"]))
        failed = owner.get(base).json()["turns"][0]
        assert failed["status"] == "failed" and not failed["calls"] and failed["reply"] is None
        assert owner.post(base + "/turns", json={**message, "submission_id": str(uuid4()), "expected_turn": 1}).status_code == 404
    else:
        assert _execution(owner, run)["state"] == "revoked"
        assert owner.get(f"/api/conversations/{study.conversation}/analysis-results").json()["artifacts"] == []


def test_admitted_policy_is_locked_against_material_reopen(owner, monkeypatch):
    run, intent = _verified(owner, monkeypatch, _study(owner))
    assert live._admit(intent) is not None
    with pytest.raises(DesignConflict):
        _reopen(run)
    assert _execution(owner, run)["state"] == "admitted"


def test_queued_grant_fenced_when_an_affected_policy_reopens(owner, monkeypatch):
    run, intent = _verified(owner, monkeypatch, _study(owner))
    assert _reopen(run)

    def forbidden(*args, **kwargs):
        pytest.fail("A queued grant for a superseded policy cannot dispatch.")

    monkeypatch.setattr(runner, "prepare", forbidden)
    live.process(intent)
    assert _execution(owner, run)["state"] == "blocked"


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
