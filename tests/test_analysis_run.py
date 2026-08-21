"""Isolated Postgres/API tests for the new Start and frozen evidence boundary."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from threading import Event
from time import monotonic, sleep
from uuid import UUID, uuid4

import pytest
from conftest import PASSWORD
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from backend.analysis_run.application import AnalysisRuns
from backend.analysis_run.contracts import MAX_BYTES, MAX_CURSOR_BYTES, MAX_KEYS, EvidenceQuery
from backend.analysis_run.ports import EvidenceInvalid
from backend.config import settings
from backend.context.application import ContextLibrary
from backend.context.contracts import (
    AnalysisBrief,
    AppliedQuestion,
    BriefClaim,
    Citation,
    ContextEdit,
    DatasetStatement,
    EditStatement,
    Participant,
    Relationship,
    SourceReference,
    Statement,
    empty_content,
)
from backend.context.domain import validate_evidence
from backend.context.persistence import NewRevision
from backend.context.postgres import PostgresContext
from backend.db import engine
from backend.integration.analysis_run import ExperimentTransaction
from backend.main import app
from backend.models import ChatTurn, ContextRevision, Dataset, DatasetVersion, ExperimentEvent, ExperimentRun
from backend.responses import Reply
from backend.storage import LocalFiles

ROOT = "/api/analysis-runs"
RELATION = "relationships.r1-clock"
SOURCE_LINE = "Eligibility was fixed before assignment. Café 雪 🧪.\r\n"
CHANGED_LINE = "Eligibility was recorded after assignment.\r\n"
QUESTION = "What is the effect of assignment among eligible units?"


@dataclass(frozen=True)
class Study:
    conversation: str
    version: UUID
    revision: UUID
    source: UUID
    owner: UUID
    columns: tuple[str, ...]
    source_body: str


@pytest.fixture(autouse=True)
def evidence_only(monkeypatch):
    monkeypatch.setattr(settings(), "experiment_design_enabled", False)


def make_study(
    owner, width=20, *, oversized=False, comparison_text=None,
    rows=None, assignment_text=None,
    column_definitions=None, applied_question=False,
) -> Study:
    names = ["assignment", "eligible", "audit_clock", *[f"extra_{index}" for index in range(width - 3)]]
    records = rows if rows is not None else [["never-expose-rows"] * width]
    content = ("\n".join([",".join(names), *(",".join(map(str, record)) for record in records)]) + "\n").encode()
    dataset = owner.post(
        "/api/datasets",
        data={"title": "Slice 1 fixture", "submission_id": str(uuid4())},
        files={"file": ("fixture.csv", content, "text/csv")},
    )
    assert dataset.status_code == 201, dataset.text
    version_id = UUID(dataset.json()["version"]["id"])
    opening = "雪🧪" * 2500 + "\r\n" if oversized else SOURCE_LINE
    source_body = opening + CHANGED_LINE
    upload = owner.post(
        f"/api/versions/{version_id}/context/sources",
        data={"title": "Eligibility protocol", "kind": "file", "submission_id": str(uuid4())},
        files={"file": ("fixture.txt", source_body.encode(), "text/plain")},
    )
    assert upload.status_code == 201, upload.text
    source_id = UUID(upload.json()["id"])
    revision_id = uuid4()
    with Session(engine()) as db:
        version = db.get(DatasetVersion, version_id)
        account = db.get(Dataset, version.dataset_id).owner_id
        repository = PostgresContext(db)
        pack = repository.lock_pack(version_id)
        scientific = empty_content(version_id, names)
        columns = tuple(scientific.columns)
        provenance = SourceReference(kind="review", id=revision_id, author_id=account)
        scientific.analysis_brief = (
            AppliedQuestion(question=QUESTION, source=provenance, outcome_columns=[columns[2]],
                            exposures=[{"column_ids": [columns[0]]}])
            if applied_question else AnalysisBrief(question=QUESTION, source=provenance)
        )
        if assignment_text:
            scientific.dataset.study_process["assignment-law"] = DatasetStatement(
                value=assignment_text, status="reviewed", source=provenance,
            )
        if comparison_text:
            scientific.dataset.question["comparison"] = DatasetStatement(
                value=comparison_text, status="reviewed", source=provenance,
            )
            if isinstance(scientific.analysis_brief, AppliedQuestion):
                scientific.analysis_brief.evidence.scope.append("dataset.question.comparison")
            else:
                scientific.analysis_brief.comparison = BriefClaim(source_keys=["dataset.question.comparison"])
        scientific.relationships["r1-clock"] = Relationship(
            kind="temporal_order",
            value="Eligibility preceded assignment.",
            qualifications="Roster was fixed before assignment.",
            status="reviewed",
            source=provenance,
            participants=[
                Participant(kind="column", id=columns[1], role="from"),
                Participant(kind="column", id=columns[0], role="to"),
            ],
            citations=[Citation(source_id=source_id, source_line=1, start=0, end=len(opening), quote=opening)],
        )
        scientific.columns[columns[2]].collection_time["audit-time"] = Statement(
            value="Audits use occurrence time.", status="reviewed", source=provenance,
        )
        for position, definition in (column_definitions or {}).items():
            scientific.columns[columns[position]].definition[f"study-field-{position}"] = Statement(
                value=definition, status="reviewed", source=provenance,
            )
        validate_evidence(scientific, {str(source_id): source_body})
        repository.append_revision(
            pack, None, NewRevision(revision_id, uuid4(), "a" * 64, account,
                                    scientific.model_dump(mode="json"), [source_id], "reviewed"),
        )
        db.commit()

    conversation = owner.post(f"/api/versions/{version_id}/conversations", json={
        "title": "Study fixture", "submission_id": str(uuid4()), "context_revision_id": str(revision_id),
    })
    assert conversation.status_code == 201, conversation.text
    return Study(conversation.json()["id"], version_id, revision_id, source_id, account, columns, source_body)


def proposal(study: Study) -> UUID:
    offset = len(study.source_body) - len(CHANGED_LINE)
    reply = Reply(
        text="Apply the corrected timing.",
        context_edits=[ContextEdit(
            action="replace", key=RELATION, reason="Timing correction",
            statement=EditStatement(
                kind="temporal_order",
                value="Assignment preceded eligibility.",
                qualifications="The roster was finalized afterward.",
                participants=[Participant(kind="column", id=cid) for cid in study.columns[:2]],
                citations=[Citation(
                    source_id=study.source, source_line=2, start=offset,
                    end=len(study.source_body), quote=CHANGED_LINE,
                )],
            ),
        )],
    )
    with Session(engine()) as db:
        turn = ChatTurn(
            id=uuid4(), conversation_id=UUID(study.conversation), number=1, submission_id=uuid4(), request_hash="a" * 64,
            text="Apply the corrected timing.", inputs={"mode": "context", "context_revision_id": str(study.revision)},
            status="succeeded", stage="complete", reply=reply.model_dump(mode="json"), trace_id=uuid4(),
        )
        db.add(turn)
        db.commit()
        return turn.id


def start_body(owner, study: Study) -> dict[str, str]:
    selection = owner.get(ROOT, params={"conversation_id": study.conversation}).json()["selection"]
    return {
        "conversation_id": study.conversation,
        "submission_id": str(uuid4()),
        "expected_selection_fingerprint": selection["fingerprint"],
    }


def start(owner, study: Study, body=None) -> dict:
    response = owner.post(ROOT, json=body or start_body(owner, study))
    assert response.status_code == 201, response.text
    return response.json()


def apply(owner, study: Study, turn: UUID) -> str:
    response = owner.post(f"/api/conversations/{study.conversation}/turns/{turn}/apply-context")
    assert response.status_code == 200, response.text
    return response.json()["context_revision_id"]


def read(owner, run: dict, **query):
    return owner.get(f"{ROOT}/{run['id']}/evidence", params=query)


def independent(owner) -> TestClient:
    return TestClient(app, headers={"X-Causal-Client": "web"}, cookies=owner.cookies)


def assert_counts(runs: int) -> None:
    with Session(engine()) as db:
        assert db.scalar(select(func.count()).select_from(ExperimentRun)) == runs
        assert db.scalar(select(func.count()).select_from(ExperimentEvent)) == runs
        assert db.scalar(text("select count(*) from procrastinate_jobs")) == 0


def test_reopen_same_submission_and_frozen_evidence(owner):
    study = make_study(owner)
    body = start_body(owner, study)
    r1 = start(owner, study, body)
    turn = proposal(study)
    r2_id = apply(owner, study, turn)
    assert r2_id != str(study.revision)
    assert start(owner, study, body) == r1
    assert owner.post(ROOT, json={**body, "submission_id": str(uuid4())}).status_code == 409
    assert owner.post(ROOT, json={**body, "expected_selection_fingerprint": "0" * 64}).status_code == 409
    r2 = start(owner, study)
    assert r2["context_sha256"] != r1["context_sha256"]
    assert r2["version_id"] == r1["version_id"] == str(study.version)
    assert r2["dataset_sha256"] == r1["dataset_sha256"]
    with Session(engine()) as db:
        revision = db.get(ContextRevision, UUID(r2_id))
        changed = next(key for key in revision.content["relationships"] if key != "r1-clock")
    with independent(owner) as reopened:
        assert reopened.get(f"{ROOT}/{r1['id']}").json() == r1
        original = read(reopened, r1, mode="exact", keys=RELATION).json()["evidence"][0]["record"]
        assert original["status"] == "reviewed"
        assert original["qualifications"] == "Roster was fixed before assignment."
        assert original["spans"][0]["quote"] == SOURCE_LINE
        assert original["spans"][0]["source_sha256"] == sha256(study.source_body.encode()).hexdigest()
        assert read(reopened, r1, mode="exact", keys=f"relationships.{changed}").status_code == 404
        revised = read(reopened, r2, mode="exact", keys=f"relationships.{changed}").json()["evidence"][0]["record"]
        assert revised["spans"][0]["quote"] == CHANGED_LINE
        assert reopened.get(f"{ROOT}/{r1['id']}/events").json()[0]["context_revision_id"] == str(study.revision)
    assert_counts(2)


def test_unapplied_draft_does_not_move_the_selection(owner):
    study = make_study(owner)
    body = start_body(owner, study)
    with Session(engine()) as db:
        repository = PostgresContext(db)
        pack = repository.lock_pack(study.version)
        revision = repository.revision(study.version, study.revision)
        empty = empty_content(study.version, list(db.get(DatasetVersion, study.version).columns))
        repository.append_revision(pack, revision, NewRevision(uuid4(), uuid4(), "b" * 64, study.owner,
                                                             empty.model_dump(mode="json"), [], "draft"))
        db.commit()
    assert start(owner, study, body)["context_revision_id"] == str(study.revision)
    assert_counts(1)


@pytest.mark.parametrize("first", ["apply", "start"])
def test_apply_and_first_start_serialize(owner, monkeypatch, first):
    study = make_study(owner)
    body = start_body(owner, study)
    turn = proposal(study)
    entered, release = Event(), Event()
    target, method = (ContextLibrary, "stage_chat_application") if first == "apply" else (ExperimentTransaction, "append_launch")
    original = getattr(target, method)

    def held(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(target, method, held)

    def submit(action):
        with independent(owner) as client:
            if action == "apply":
                return client.post(f"/api/conversations/{study.conversation}/turns/{turn}/apply-context")
            return client.post(ROOT, json=body)

    with ThreadPoolExecutor(max_workers=2) as workers:
        first_result = workers.submit(submit, first)
        try:
            assert entered.wait(10)
            second_result = workers.submit(submit, "start" if first == "apply" else "apply")
            deadline = monotonic() + 5
            with engine().connect().execution_options(isolation_level="AUTOCOMMIT") as observer:
                statement = text("""
                    SELECT EXISTS (
                        SELECT FROM pg_stat_activity
                        WHERE datname = current_database() AND wait_event_type = 'Lock'
                        AND query LIKE '%FOR UPDATE OF conversations%'
                    )
                """)
                while not observer.scalar(statement):
                    assert monotonic() < deadline, "The competing HTTP transaction did not wait for the row lock."
                    sleep(0.01)
        finally:
            release.set()
        initial = first_result.result(timeout=10)
        final = second_result.result(timeout=10)
    if first == "apply":
        assert (initial.status_code, final.status_code) == (200, 409)
        assert_counts(0)
    else:
        assert (initial.status_code, final.status_code) == (201, 200)
        assert initial.json()["context_revision_id"] == str(study.revision)
        assert final.json()["context_revision_id"] != str(study.revision)
        assert_counts(1)


def test_concurrent_duplicate_starts_publish_one_event(owner):
    study = make_study(owner)
    body = start_body(owner, study)

    def submit():
        with independent(owner) as client:
            return start(client, study, body)

    with ThreadPoolExecutor(max_workers=2) as workers:
        first, second = (workers.submit(submit) for _ in range(2))
        assert first.result(timeout=10) == second.result(timeout=10)
    assert_counts(1)


def test_launch_event_failure_rolls_back_run(owner, monkeypatch):
    study = make_study(owner)
    commit = ExperimentTransaction.append_launch

    def fail_event(self, run, event):
        return commit(self, run, event.model_copy(update={"sequence": 0}))

    monkeypatch.setattr(ExperimentTransaction, "append_launch", fail_event)
    assert owner.post(ROOT, json=start_body(owner, study)).status_code == 503
    assert_counts(0)


def pages(owner, run, **query):
    while True:
        response = read(owner, run, **query)
        assert response.status_code == 200, response.text
        assert len(response.content) <= MAX_BYTES
        assert b"never-expose-rows" not in response.content
        page = response.json()
        yield page
        cursor = page["next_cursor"]
        if not cursor:
            assert page["scope_exhausted"] and page["delivery_complete"]
            return
        assert len(cursor.encode()) <= MAX_CURSOR_BYTES
        assert not page["delivery_complete"]
        query["cursor"] = cursor


@pytest.mark.parametrize("width", [20, 200, 2000])
def test_inventory_is_bounded_complete_and_has_unlinked_exact_pointers(owner, monkeypatch, width):
    monkeypatch.setattr(settings(), "max_columns", 2000)
    study = make_study(owner, width)
    run = start(owner, study)
    assert run["column_count"] == width
    delivered = []
    for page in pages(owner, run, mode="inventory"):
        assert len(page["inventory"]) <= MAX_KEYS
        delivered.extend(entry["id"] for entry in page["inventory"])
    assert tuple(delivered) == study.columns
    links = read(owner, run, mode="links", anchor_kind="column", anchor_id=study.columns[2]).json()
    assert links["links"] == [{
        "key": f"columns.{study.columns[2]}.collection_time.audit-time", "kind": "statement", "status": "reviewed",
    }]
    exact = read(owner, run, mode="exact", keys=links["links"][0]["key"]).json()
    assert exact["evidence"][0]["record"]["value"] == "Audits use occurrence time."


def test_owner_cursor_and_reader_scope(owner, tmp_path):
    study = make_study(owner, 40)
    run = start(owner, study)
    another = make_study(owner)
    other_run = start(owner, another)
    assert study.columns[0] != another.columns[0]
    cursor = read(owner, run, mode="inventory").json()["next_cursor"]
    assert cursor is not None
    assert read(owner, other_run, mode="inventory", cursor=cursor).status_code == 422
    assert read(owner, run, mode="inventory", anchor_kind="event", cursor=cursor).status_code == 422
    for keys in ([], "relationships.*", ["雪" * 100 + str(i) for i in range(32)], [f"unknown{i}" for i in range(MAX_KEYS + 1)]):
        assert read(owner, run, mode="exact", keys=keys).status_code == 422
    with Session(engine()) as db:
        with pytest.raises(EvidenceInvalid):
            AnalysisRuns().evidence(
                ExperimentTransaction(db, LocalFiles(tmp_path)), study.owner, UUID(run["id"]), "design",
                EvidenceQuery(mode="inventory", cursor=cursor),
            )
    with TestClient(app, headers={"X-Causal-Client": "web"}) as stranger:
        assert stranger.post("/api/auth/login", json={"email": "other@example.com", "password": PASSWORD}).status_code == 200
        assert stranger.get(ROOT, params={"conversation_id": study.conversation}).status_code == 404
        for path in ("", "/progress", "/events"):
            assert stranger.get(f"{ROOT}/{run['id']}{path}").status_code == 404
        assert read(stranger, run, mode="inventory", cursor=cursor).status_code == 404


def test_oversized_unicode_evidence_has_exact_reopenable_spans(owner):
    study = make_study(owner, oversized=True)
    run = start(owner, study)
    fragments = bytearray()
    digest = ""
    for page in pages(owner, run, mode="exact", keys=RELATION):
        hits = [hit for hit in page["evidence"] if hit["role"] == "requested"]
        if hits:
            [hit] = hits
            part = hit["span"]
            assert part["start_byte"] == len(fragments)
            fragments.extend(part["text"].encode())
            assert part["end_byte"] == len(fragments)
            digest = hit["sha256"]
    assert sha256(fragments).hexdigest() == digest
    assert json.loads(fragments)["spans"][0]["quote"] == study.source_body.removesuffix(CHANGED_LINE)


def test_question_edits_bind_distinct_launches_without_copying_context(owner):
    study = make_study(owner)
    url = "/api/conversations/" + study.conversation
    proposal_id = proposal(study)
    original = start(owner, study)
    with Session(engine()) as db:
        count = db.scalar(select(func.count()).select_from(ContextRevision))
    body = {
        "expected_context_revision_id": str(study.revision), "expected_question_id": None,
        "submission_id": str(uuid4()), "question": "What is the effect on weekly hours?",
    }
    first = owner.post(url + "/questions", json=body).raise_for_status().json()
    assert first["question_id"] and first["context_revision_id"] == str(study.revision)
    assert owner.post(url + "/questions", json=body).json() == first
    assert owner.post(url + "/questions", json={**body, "question": "Changed?"}).status_code == 409
    assert owner.post(url + f"/turns/{proposal_id}/apply-context").status_code == 409
    request = start_body(owner, study)
    run = start(owner, study, request)
    assert run["question"] == body["question"] and run["question_revision"] == 1
    assert run["question_id"] == first["question_id"]
    next_body = {**body, "submission_id": str(uuid4()), "question": "Which effect is identified?"}
    assert owner.post(url + "/questions", json=next_body).status_code == 409
    next_body["expected_question_id"] = first["question_id"]
    updated = owner.post(url + "/questions", json=next_body).raise_for_status().json()
    assert updated["question_id"] != first["question_id"]
    assert start(owner, study, request) == run
    assert owner.post(ROOT, json={**request, "submission_id": str(uuid4())}).status_code == 409
    newest = start(owner, study)
    assert newest["question_revision"] == 2 and newest["question"] == next_body["question"]
    assert len({item["selection_sha256"] for item in (original, run, newest)}) == 3
    assert original["context_sha256"] == run["context_sha256"] == newest["context_sha256"]
    for item in (original, run, newest):
        assert owner.get(f"{ROOT}/{item['id']}").json() == item
    with Session(engine()) as db:
        assert db.scalar(select(func.count()).select_from(ContextRevision)) == count


def test_question_only_proposal_is_idempotent_and_does_not_move_the_pack(owner):
    study = make_study(owner)
    base = "/api/conversations/" + study.conversation
    with Session(engine()) as db:
        turn = ChatTurn(
            id=uuid4(), conversation_id=UUID(study.conversation), number=1, submission_id=uuid4(),
            request_hash="a" * 64, text="Apply the question.",
            inputs={"mode": "context", "context_revision_id": str(study.revision)},
            status="succeeded", stage="complete", trace_id=uuid4(),
            reply=Reply.model_validate({"text": "Review this.", "analysis_brief": {
                "question": "What is the average effect?", "outcome_columns": [study.columns[2]],
            }}).model_dump(mode="json"),
        )
        db.add(turn)
        db.commit()
        path = f"{base}/turns/{turn.id}/apply-context"
    saved = owner.post(path).raise_for_status().json()
    assert saved["question_id"] and saved["context_revision_id"] == str(study.revision)
    assert owner.post(path).json() == saved
    run = start(owner, study)
    assert run["question_revision"] == 1 and run["question"] == "What is the average effect?"


def test_timing_is_reviewed_with_the_pack_and_cannot_outlive_its_source(owner):
    study = make_study(owner)
    base = f"/api/versions/{study.version}/context/revisions"
    saved = owner.post(base, json={
        "submission_id": str(uuid4()), "expected_revision_id": str(study.revision), "state": "reviewed",
        "edits": [{"action": "add", "key": "dataset.study_process",
                   "statement": {"value": "The assignment started in 2025."}}],
    }).raise_for_status().json()
    name = next(key for key, item in saved["content"]["dataset"]["study_process"].items() if "2025" in item["value"])
    timing = {"source_key": "dataset.study_process." + name,
              "authority": {"time": "audit_clock", "outcome": "eligible", "common_start": "2025", "frequency": "year"}}
    body = {"submission_id": str(uuid4()), "expected_revision_id": saved["id"], "state": "reviewed", "temporal": timing}
    revised = owner.post(base, json=body).raise_for_status().json()
    replay = owner.post(base, json=body).raise_for_status().json()
    assert replay["id"] == revised["id"] and replay["content"] == revised["content"]
    reopened = owner.get(base + "/" + revised["id"] + "/read", params={"key": "dataset"}).json()["content"]
    assert reopened["temporal"]["source_key"] == timing["source_key"]
    assert reopened["temporal"]["authority"]["common_start"] == "2025"
    assert not reopened.get("analysis_brief")
    withdraw = {"submission_id": str(uuid4()), "expected_revision_id": revised["id"], "state": "reviewed",
                "edits": [{"action": "withdraw", "key": timing["source_key"], "reason": "Incorrect timing"}]}
    assert owner.post(base, json=withdraw).status_code in {400, 422}
    cleared = owner.post(base, json={**withdraw, "temporal": "remove"}).raise_for_status().json()
    assert not cleared["content"].get("temporal")
