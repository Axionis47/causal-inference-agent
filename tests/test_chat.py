"""Persisted chat journeys; real-model/runner acceptance is separately opt-in."""

import json
from types import SimpleNamespace
from uuid import UUID, uuid4, uuid5

import pytest
from conftest import PASSWORD
from sqlalchemy import event, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from backend import model_access
from backend.chat.contracts import Exploration, ExploreAction, Interpretation
from backend.chat.delivery import ProcrastinateChatQueue
from backend.chat.exploration import validate_record
from backend.chat.postgres import PostgresChat
from backend.config import settings
from backend.db import engine
from backend.execution import runner
from backend.integration.chat import mark_chat_deliveries_failed, run_chat_turn
from backend.integration.datasets import dataset_reader
from backend.models import ChatArtifact, ChatTurn, Conversation
from backend.responses import Reply
from backend.storage import files


def create(owner):
    data = owner.post(
        "/api/datasets",
        data={"title": "Chat sample", "submission_id": str(uuid4())},
        files={"file": ("sample.csv", b"group,score\na,2\na,4\nb,8\n", "text/csv")},
    ).json()
    version = data["version"]["id"]
    body = {"title": "Discuss scores", "submission_id": str(uuid4()), "context_revision_id": None}
    base = f"/api/versions/{version}/conversations"
    response = owner.post(base, json=body)
    assert response.status_code == 201, response.text
    return base, body, response.json()


def send(
    owner, identity, text="Remember that my question concerns the score column.", expected=0, submission=None, **attachments
):
    return owner.post(
        f"/api/conversations/{identity}/turns",
        json={"submission_id": submission or str(uuid4()), "expected_turn": expected, "text": text, **attachments},
    )


def complete(owner, chat, monkeypatch, reply):
    """Deliver the first discussion turn and reopen its persisted conversation."""
    def infer(request):
        if request.response_model is Interpretation:
            return Interpretation()
        assert request.response_model is Reply
        return reply(request.payload)

    monkeypatch.setattr(model_access, "structured", infer)
    turn = send(owner, chat["id"]).raise_for_status().json()
    run_chat_turn(UUID(turn["id"]))
    return owner.get(f"/api/conversations/{chat['id']}").raise_for_status().json()


def test_saved_multiturn_and_owner_isolation(owner, monkeypatch):
    base, body, conversation = create(owner)
    cid = conversation["id"]
    assert owner.post(base, json=body).json()["id"] == cid
    assert owner.post(base, json={**body, "title": "Changed"}).status_code == 409
    packets = []

    def infer(request):
        packets.append(request.payload)
        if request.response_model is Interpretation:
            return Interpretation()
        return Reply(text="The saved question concerns score.")

    monkeypatch.setattr(model_access, "structured", infer)
    first = send(owner, cid, "Remember my question concerns score one month after assignment.").json()
    run_chat_turn(UUID(first["id"]))
    response = send(owner, cid, "Which column did I ask about?", expected=1)
    assert response.status_code == 202, response.text
    run_chat_turn(UUID(response.json()["id"]))
    saved = owner.get(f"/api/conversations/{cid}").json()
    assert len(saved["turns"]) == 2 and all(t["status"] == "succeeded" for t in saved["turns"]), saved
    assert not any(item["reference"] == "user.current" for item in packets[1]["numeric_evidence"].values())
    assert packets[-1]["history"][0]["user"] == first["text"]
    assert packets[-1]["history"][0]["assistant"]["text"] == saved["turns"][0]["reply"]["text"]
    monkeypatch.setattr(model_access, "structured", lambda request: pytest.fail("Reads cannot call a model"))
    assert owner.get(f"/api/conversations/{cid}").json() == saved
    progress = f"/api/conversations/{cid}/turns/{first['id']}/progress"
    stream = owner.get(progress)
    assert stream.headers["content-type"].startswith("text/event-stream")
    snapshot = json.loads(stream.text.removeprefix("data: "))
    assert snapshot.keys() == {"id", "status", "stage", "calls", "updated_at", "terminal"}
    assert snapshot["id"] == first["id"] and snapshot["status"] == "succeeded" and snapshot["terminal"]
    owner.post("/api/auth/login", json={"email": "other@example.com", "password": PASSWORD})
    assert owner.get(progress).status_code == 404
    assert owner.get(f"/api/conversations/{cid}").status_code == 404
    assert owner.get(base).status_code == 404
    assert send(owner, cid, expected=2).status_code == 404


def test_duplicate_conflicting_stale_and_concurrent_sends(owner):
    _, _, chat = create(owner)
    cid = chat["id"]
    submission = str(uuid4())
    first = send(owner, cid, submission=submission)
    assert first.status_code == 202
    assert send(owner, cid, submission=submission).json()["id"] == first.json()["id"]
    assert send(owner, cid, "different", submission=submission).status_code == 409
    assert send(owner, cid, expected=0).status_code == 409
    assert send(owner, cid, expected=1).status_code == 409


def test_failed_commit_rolls_back_turn_and_delivery(owner, monkeypatch):
    _, _, chat = create(owner)

    def fail(repository):
        repository.db.flush()
        raise OSError("commit unavailable")

    monkeypatch.setattr(PostgresChat, "commit", fail)
    assert send(owner, chat["id"]).status_code == 503
    assert owner.get(f"/api/conversations/{chat['id']}").json()["turns"] == []
    with Session(engine()) as db:
        assert db.scalar(text("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'chat.respond'")) == 0


@pytest.mark.parametrize("repeat_invalid", [False, True])
def test_malformed_reply_uses_one_saved_correction(owner, monkeypatch, repeat_invalid):
    from pydantic import ValidationError

    _, _, chat = create(owner)

    def reply(payload):
        if "validation_error" not in payload or repeat_invalid:
            try:
                Reply.model_validate({"text": "x", "analysis_references": ["x"] * 101})
            except ValidationError as error:
                raise model_access.InvalidModelOutput('{"malformed": true}', error) from error
        assert payload["rejected_reply"]["raw"] == '{"malformed": true}'
        return Reply(text="The corrected response.")

    saved = complete(owner, chat, monkeypatch, reply)["turns"][0]
    assert saved["calls"] == 3
    assert saved["status"] == ("failed" if repeat_invalid else "succeeded")
    with Session(engine()) as db:
        assert db.get(ChatTurn, UUID(saved["id"])).receipts["invalid_model:reply"]["raw"]
    if repeat_invalid:
        assert not saved["retryable"] and "after one correction" in saved["error"]


def test_completed_turn_and_conversation_inputs_are_immutable(owner, monkeypatch):
    _, _, chat = create(owner)
    turn = complete(owner, chat, monkeypatch, lambda _: Reply(text="Saved."))["turns"][0]
    assert turn["status"] == "succeeded"
    with Session(engine()) as db:
        with pytest.raises(DBAPIError):
            db.execute(update(ChatTurn).where(ChatTurn.id == UUID(turn["id"])).values(text="rewritten"))
            db.commit()
        db.rollback()
        with pytest.raises(DBAPIError):
            db.execute(
                update(Conversation).where(Conversation.id == UUID(chat["id"])).values(title="rewritten")
            )
            db.commit()


def test_forged_context_and_artifact_bindings_rejected(owner):
    base, body, chat = create(owner)
    assert (
        owner.post(
            base, json={**body, "submission_id": str(uuid4()), "context_revision_id": str(uuid4())}
        ).status_code
        == 404
    )
    ids = [str(uuid4()) for _ in range(5)]
    assert send(owner, chat["id"], artifact_ids=ids[:1]).status_code == 404
    assert send(owner, chat["id"], analysis_ids=ids[:1]).status_code == 404
    assert send(owner, chat["id"], artifact_ids=ids[:2], analysis_ids=ids[2:]).status_code == 422
    assert send(owner, chat["id"], artifact_ids=ids[:1], analysis_ids=ids[:1]).status_code == 422


def test_only_attached_files_and_facts_enter_a_followup(owner, monkeypatch):
    _, _, chat = create(owner)
    cid = chat["id"]
    packets, submitted = [], []

    def run(identity, code, csv, inputs, runtime):
        submitted.append(dict(inputs))
        value = 5 if len(submitted) == 1 else 17
        raw = json.dumps({"mean": value}).encode()
        key = f"exploration/{identity}/facts.json"
        files().put(key, raw)
        return {"ok": True, "stdout": "", "stderr": "", "facts": {"mean": value},
                "files": {"facts.json": {"key": key, "sha256": runner.digest(raw)}}}

    def infer(request):
        packet = request.payload
        packets.append(packet)
        schema = request.response_model
        if schema is Interpretation:
            text = packet["current_message"]
            return Interpretation(exploration=text, passage=text) if text.startswith("Compute") else Interpretation()
        if schema is ExploreAction:
            return ExploreAction(action="finish") if packet["history"] else ExploreAction(action="run_code", code="pass")
        if schema is Exploration:
            return Exploration(status="completed", summary="Computed.", facts=["mean"], step=1,
                               findings=["Mean [mean]."], limitations=["Descriptive."], method="Average.")
        if packet["current_message"] == "Explain.":
            source = next(key for key, item in packet["numeric_evidence"].items() if item["reference"] == "artifact_1.mean")
            return Reply(text="The mean is 17.", numbers=[{"source": source, "value": 17}])
        return Reply(text="Acknowledged.")

    monkeypatch.setattr(runner, "ready", lambda: {"runtime_hash": "controlled"})
    monkeypatch.setattr(runner, "run", run)
    monkeypatch.setattr(model_access, "structured", infer)

    def turn(index, text, selected):
        accepted = send(owner, cid, text, index, artifact_ids=selected).raise_for_status().json()
        run_chat_turn(UUID(accepted["id"]))
        saved = owner.get(f"/api/conversations/{cid}").json()
        assert saved["turns"][-1]["status"] == "succeeded", saved["turns"][-1]
        return saved

    first = turn(0, "Compute a mean.", [])["artifacts"][0]["id"]
    second = turn(1, "Compute a refinement.", [first])["artifacts"][1]["id"]
    assert set(submitted[0]) == {"dataset.csv"}
    assert set(submitted[1]) == {"dataset.csv", "artifact_1/facts.json"}
    assert json.loads(submitted[1]["artifact_1/facts.json"]) == {"mean": 5}
    assert send(owner, create(owner)[2]["id"], artifact_ids=[first]).status_code == 404
    reply = turn(2, "Explain.", [second])["turns"][-1]["reply"]
    assert reply["numbers"] == [{"source": f"artifact.{second}.mean", "value": 17}]
    assert [entry["facts"] for entry in packets[-1]["artifacts"]] == [{"mean": 17}]
    turn(3, "Discuss the dataset.", [])
    assert not packets[-1]["artifacts"]
    assert not any(item["basis"] == "computed" for item in packets[-1]["numeric_evidence"].values())
    assert all(identity not in json.dumps(packets) for identity in (first, second))


def test_numeric_and_product_gates():
    steps = [{"ok": True, "facts": {"mean": 3.0}, "files": {}}]
    record = Exploration(
        status="completed",
        summary="The mean is 3.",
        step=1,
        facts=["mean"],
        method="Arithmetic mean.",
        findings=["The mean is 3 [mean]."],
        limitations=["Descriptive only."],
    )
    def unexpected_output(_step, _filename):
        pytest.fail("This fixture has no table to read")

    validate_record(record, steps, set(), unexpected_output)
    with pytest.raises(ValueError, match="lacks support"):
        validate_record(record.model_copy(update={"summary": "The mean is 999."}), steps, set(), unexpected_output)
    with pytest.raises(ValueError, match="pixels"):
        validate_record(record.model_copy(update={"figure": True}), steps, set(), unexpected_output)
    with pytest.raises(ValueError, match="bracket"):
        validate_record(record.model_copy(update={"findings": ["The mean is 3 [invented]."]}), steps, set(), unexpected_output)


def test_reply_numbers_bind_to_exact_evidence():
    from backend.numerical import numbers, validate
    from backend.validation import ReplyNumber

    assert numbers("42,613 people; -1,234.5; 1.2e3; list [1, 234].") == [42613, -1234.5, 1200, 1, 234]
    evidence = {"mean": {"value": 71.65426356589147}, "count": {"value": 42613}}
    validate(
        Reply(
            text="The mean is 71.65 for 42,613 observations.",
            numbers=[ReplyNumber(source="mean", value=71.65), ReplyNumber(source="count", value=42613)],
        ),
        evidence,
    )
    with pytest.raises(ValueError, match="metadata"):
        validate(Reply(text="The mean is 71.65."), evidence)
    with pytest.raises(ValueError, match="does not match"):
        validate(Reply(text="The mean is 71.65.", numbers=[ReplyNumber(source="count", value=71.65)]), evidence)
    with pytest.raises(ValueError, match="does not match"):
        validate(Reply(text="Follow-up at 1 month.", numbers=[ReplyNumber(source="duration", value=1)]),
                 {"duration": {"value": "Follow-up takes place one month after assignment."}})


def test_pinned_context_does_not_adopt_new_head(owner, monkeypatch):
    from scripts.context_fixture import seed_revision

    base, body, initial = create(owner)
    version_id = UUID(initial["version_id"])
    with Session(engine()) as db:
        first_id = seed_revision(db, version_id, state="draft")
        db.commit()
    response = owner.post(
        base, json={**body, "submission_id": str(uuid4()), "context_revision_id": str(first_id)}
    )
    assert response.status_code == 201, response.text
    chat = response.json()
    with Session(engine()) as db:
        seed_revision(db, version_id)
        db.commit()
    def reply(payload):
        assert payload["context"]["revision_id"] == str(first_id)
        return Reply(text="The saved question concerns score.")

    current = complete(owner, chat, monkeypatch, reply)
    assert current["turns"][0]["status"] == "succeeded"
    assert current["newer_context_available"] is True
    assert current["context_revision_id"] == str(first_id)


@pytest.fixture
def context_chat(owner):
    from backend.context.contracts import Participant, Relationship, SourceReference, empty_content
    from scripts.context_fixture import seed_revision

    base, body, initial = create(owner)
    version_id = UUID(initial["version_id"])
    with Session(engine()) as db:
        version = dataset_reader(db).find_bound_version(version_id)
        assert version is not None
        content = empty_content(version_id, list(version.columns))
        content.relationships["known"] = Relationship(
            value="Group was assigned before the score was recorded.",
            status="reviewed",
            source=SourceReference(kind="message", id=uuid4(), author_id=version.owner_id),
            participants=[Participant(kind="column", id=cid) for cid in content.columns],
        )
        revision_id = str(seed_revision(db, version_id, content))
        db.commit()
    response = owner.post(
        base, json={**body, "submission_id": str(uuid4()), "context_revision_id": revision_id}
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.parametrize(
    "first_key",
    [
        "relationships.known",
        "relationships.missing",
        "concepts.missing",
        "columns.missing.definition.missing",
        "sources.missing",
    ],
)
def test_reply_context_citations_verified_and_corrected(owner, context_chat, monkeypatch, first_key):
    replies = []

    def reply(payload):
        replies.append(payload)
        if len(replies) == 2:
            assert "validation_error" in payload
            assert payload["rejected_reply"]["context_keys"] == [first_key]
        return Reply(
            text="Group was assigned before the score was recorded.",
            context_keys=[first_key if len(replies) == 1 else "relationships.known"],
        )

    saved = complete(owner, context_chat, monkeypatch, reply)
    result = saved["turns"][0]
    assert result["status"] == "succeeded", result
    assert result["reply"]["context_keys"] == ["relationships.known"]
    assert result["calls"] == (2 if first_key == "relationships.known" else 3)
    assert all(p["context"]["revision_id"] == context_chat["context_revision_id"] for p in replies)
    assert saved["artifacts"] == []


def test_context_citation_correction_is_bounded(owner, context_chat, monkeypatch):
    saved = complete(owner, context_chat, monkeypatch, lambda _: Reply(
        text="An unverified reply.", context_keys=["relationships.missing"]
    ))
    result = saved["turns"][0]
    assert result["status"] == "failed" and result["calls"] == 3
    assert result["reply"] is None and saved["artifacts"] == []
    assert "after one correction" in result["error"]
    assert not result["retryable"]
    identity = UUID(result["id"])
    assert owner.post(f"/api/conversations/{context_chat['id']}/turns/{identity}/retry").status_code == 409
    run_chat_turn(identity)
    assert owner.get(f"/api/conversations/{context_chat['id']}").json() == saved


def test_context_correction_recovers_saved_reply_without_repeating_work(owner, context_chat, monkeypatch):
    def broken(payload):
        if "validation_error" in payload:
            raise RuntimeError("provider unavailable during correction")
        return Reply(text="An unverified reply.", context_keys=["relationships.missing"])

    saved = complete(owner, context_chat, monkeypatch, broken)["turns"][0]
    identity = UUID(saved["id"])
    assert saved["status"] == "failed" and saved["calls"] == 3 and saved["retryable"]

    def recovered(request):
        assert request.response_model is Reply and "validation_error" in request.payload
        return Reply(text="Group preceded the score.", context_keys=["relationships.known"])

    monkeypatch.setattr(model_access, "structured", recovered)
    assert owner.post(f"/api/conversations/{context_chat['id']}/turns/{identity}/retry").status_code == 202
    run_chat_turn(identity)
    result = owner.get(f"/api/conversations/{context_chat['id']}").json()["turns"][0]
    assert result["status"] == "succeeded" and result["calls"] == 4
    run_chat_turn(identity)
    assert owner.get(f"/api/conversations/{context_chat['id']}").json()["turns"][0] == result
    with Session(engine()) as db:
        receipts = db.get(ChatTurn, identity).receipts
        assert receipts["model:reply"]["context_keys"] == ["relationships.missing"]
        assert receipts["model:reply-correction"]["context_keys"] == ["relationships.known"]


def test_reply_cannot_cite_context_without_a_pinned_revision(owner, monkeypatch):
    _, _, chat = create(owner)

    def reply(payload):
        if "validation_error" in payload:
            assert "without a selected revision" in payload["validation_error"]
            assert payload["context"] == {}
            return Reply(text="No context is selected for this conversation.")
        return Reply(text="An unverified reply.", context_keys=["relationships.known"])

    result = complete(owner, chat, monkeypatch, reply)["turns"][0]
    assert result["status"] == "succeeded" and result["calls"] == 3
    assert result["reply"]["context_keys"] == []


def test_retry_enqueue_rollback_and_old_delivery_failure(owner, monkeypatch, fail_delivery):
    _, _, chat = create(owner)
    conversation = chat["id"]
    base = f"/api/conversations/{conversation}"
    identity = UUID(send(owner, conversation).raise_for_status().json()["id"])
    retry_path = base + f"/turns/{identity}/retry"
    with Session(engine()) as db:
        original_job = db.get(ChatTurn, identity).job_id
    failed_jobs = fail_delivery(original_job)
    mark_chat_deliveries_failed(failed_jobs)
    failed = owner.get(base).json()["turns"][0]
    assert failed["status"] == "failed" and failed["retryable"]
    real_enqueue = ProcrastinateChatQueue.enqueue

    def fail_after_defer(self, turn_id):
        real_enqueue(self, turn_id)
        raise OSError("Controlled failure after the retry job was staged")

    with monkeypatch.context() as patch:
        patch.setattr(ProcrastinateChatQueue, "enqueue", fail_after_defer)
        assert owner.post(retry_path, json={}).status_code == 503
    assert owner.get(base).json()["turns"][0] == failed
    with Session(engine()) as db:
        assert db.get(ChatTurn, identity).job_id == original_job
        assert db.scalar(text("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'chat.respond'")) == 1
    retried = owner.post(retry_path, json={})
    assert retried.status_code == 202, retried.text
    assert retried.json()["status"] == "queued"
    mark_chat_deliveries_failed(failed_jobs)
    assert owner.get(base).json()["turns"][0] == retried.json()
    assert owner.post(retry_path, json={}).json() == retried.json()
    with Session(engine()) as db:
        assert db.get(ChatTurn, identity).job_id != original_job
        assert db.scalar(text("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'chat.respond'")) == 2


def test_runner_receipt_recovery_and_atomic_publication(owner, tmp_path, monkeypatch):
    _, _, chat = create(owner)
    base = f"/api/conversations/{chat['id']}"
    request = "Show a table of scores by group."
    table = b"group,mean\na,3\n"
    runtime_hash = "controlled-runtime"
    spool = tmp_path / "sandbox"
    spool.mkdir()
    monkeypatch.setattr(settings(), "sandbox_queue", spool)
    real_time = runner.time
    calls, executions = [], []

    def supervise(_delay):
        job, = spool.iterdir()
        assert (job / "ready").is_file()
        executions.append(job.name)
        (job / "output").mkdir()
        (job / "output" / "means.csv").write_bytes(table)
        (job / "output" / "facts.json").write_text('{"mean": 3}')
        (job / "result.json").write_text(json.dumps({
            "ok": True, "stdout": "", "stderr": "", "runtime_hash": runtime_hash,
        }))

    monkeypatch.setattr(runner, "ready", lambda: {"runtime_hash": runtime_hash})
    monkeypatch.setattr(runner, "time", SimpleNamespace(sleep=supervise, time=real_time.time, monotonic=real_time.monotonic))

    def infer(prepared):
        schema, payload = prepared.response_model, prepared.payload
        calls.append(schema)
        if schema is Interpretation:
            return Interpretation(exploration=request, passage=request)
        if schema is ExploreAction:
            return ExploreAction(action="finish") if payload["history"] else ExploreAction(action="run_code", code="pass")
        if schema is Exploration:
            return Exploration(status="completed", summary="Group means are available.", step=1, table="means.csv",
                               facts=["mean"], method="Arithmetic mean.", findings=["A mean is recorded [mean]."],
                               limitations=["Descriptive only."])
        assert schema is Reply
        assert "means.csv" in payload["exploration_result"]["files"]
        assert "sha256" not in json.dumps(payload["exploration_result"])
        return Reply(text="The saved table contains the group summary.")

    monkeypatch.setattr(model_access, "structured", infer)
    response = send(owner, chat["id"], text=request)
    assert response.status_code == 202, response.text
    turn_id = UUID(response.json()["id"])
    execution_id = uuid5(turn_id, "tool:0")
    receipt_key = f"exploration/{execution_id}/receipt.json"
    real_record = PostgresChat.record_receipt

    def interrupt_before_chat_receipt(self, identity, key, value, **kwargs):
        if key == "tool:0":
            assert files().path(receipt_key).is_file()
            raise RuntimeError("Controlled interruption after the runner saved output")
        return real_record(self, identity, key, value, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(PostgresChat, "record_receipt", interrupt_before_chat_receipt)
        run_chat_turn(turn_id)
    failed = owner.get(base).json()
    assert failed["turns"][0]["status"] == "failed" and failed["turns"][0]["calls"] == 2
    assert failed["artifacts"] == []
    with Session(engine()) as db:
        assert "tool:0" not in db.get(ChatTurn, turn_id).receipts
    assert calls == [Interpretation, ExploreAction]
    assert executions == [str(execution_id)]
    runner_receipt = files().path(receipt_key).read_bytes()
    retry = base + f"/turns/{turn_id}/retry"
    assert owner.post(retry, json={}).status_code == 202

    def fail_publication(db):
        if any(isinstance(row, ChatArtifact) for row in db.new):
            db.flush()
            raise RuntimeError("Controlled failure after flushing reply and artifact")

    event.listen(Session, "before_commit", fail_publication)
    try:
        run_chat_turn(turn_id)
    finally:
        event.remove(Session, "before_commit", fail_publication)
    failed = owner.get(base).json()
    assert failed["turns"][0]["status"] == "failed" and failed["turns"][0]["calls"] == 5
    assert failed["turns"][0]["reply"] is None and failed["artifacts"] == []
    assert calls == [Interpretation, ExploreAction, ExploreAction, Exploration, Reply]
    assert executions == [str(execution_id)]
    assert files().path(receipt_key).read_bytes() == runner_receipt

    assert owner.post(retry, json={}).status_code == 202
    run_chat_turn(turn_id)
    final = owner.get(base).json()
    assert final["turns"][0]["status"] == "succeeded" and final["turns"][0]["calls"] == 5
    assert len(calls) == 5 and executions == [str(execution_id)]
    artifact, = final["artifacts"]
    assert artifact["id"] == str(uuid5(turn_id, "artifact"))
    artifact_file = f"/artifacts/{artifact['id']}/files/means.csv"
    downloaded = owner.get(base + artifact_file)
    assert downloaded.content == table
    assert downloaded.headers["content-disposition"] == "attachment; filename*=UTF-8''means.csv"
    other = create(owner)[2]
    assert owner.get(f"/api/conversations/{other['id']}" + artifact_file).json() == {
        "detail": "Artifact not found in this conversation.",
    }
    assert owner.get(base + f"/artifacts/{artifact['id']}/files/missing.csv").json() == {
        "detail": "Artifact file not found.",
    }
    with Session(engine()) as db:
        record = db.get(ChatTurn, turn_id)
        assert record.receipts["tool:0"] == json.loads(runner_receipt)
        assert db.get(ChatArtifact, UUID(artifact["id"])).files == record.receipts["exploration"]["files"]
    files().path(f"exploration/{execution_id}/means.csv").write_bytes(b"corrupt")
    assert owner.get(base + artifact_file).status_code == 503
