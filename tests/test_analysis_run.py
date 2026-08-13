"""Isolated Postgres/API tests for the new Start and frozen evidence boundary."""

import ast
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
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
from backend.chat import service as chat_service
from backend.config import settings
from backend.context.contracts import (
    AnalysisBrief,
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
from backend.context.service import append_revision, locked_pack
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
def storage_path(tmp_path, monkeypatch):
    monkeypatch.setattr(settings(), "storage_dir", tmp_path)
    monkeypatch.setattr(settings(), "experiment_design_enabled", False)


def make_study(
    owner, width=20, *, oversized=False, identity_position=None, compound_key_positions=None, comparison_text=None,
    rows=None, roster_manifest=None, assignment_text=None, identity_definition="Stable participant identity, unique in the input.",
    column_definitions=None,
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
    source_texts = {str(source_id): source_body}
    if roster_manifest is not None:
        upload = owner.post(
            f"/api/versions/{version_id}/context/sources",
            data={"title": "Pinned eligible roster manifest", "kind": "file", "submission_id": str(uuid4())},
            files={"file": ("roster.txt", roster_manifest.encode(), "text/plain")},
        )
        assert upload.status_code == 201, upload.text
        roster_id = UUID(upload.json()["id"])
        source_texts[str(roster_id)] = roster_manifest
    revision_id = uuid4()
    with Session(engine()) as db:
        version = db.get(DatasetVersion, version_id)
        account = db.get(Dataset, version.dataset_id).owner_id
        pack = locked_pack(db, version_id)
        scientific = empty_content(version_id, names)
        columns = tuple(scientific.columns)
        provenance = SourceReference(kind="review", id=revision_id, author_id=account)
        scientific.analysis_brief = AnalysisBrief(question=QUESTION, source=provenance)
        if roster_manifest is not None:
            scientific.dataset.population["roster-manifest"] = DatasetStatement(
                value="The attached manifest commits to the reviewed eligible roster.",
                status="reviewed", source=provenance,
                citations=[Citation(
                    source_id=roster_id, source_line=1, start=0, end=len(roster_manifest), quote=roster_manifest,
                )],
            )
        if assignment_text:
            scientific.dataset.study_process["assignment-law"] = DatasetStatement(
                value=assignment_text, status="reviewed", source=provenance,
            )
        if comparison_text:
            scientific.dataset.question["comparison"] = DatasetStatement(
                value=comparison_text, status="reviewed", source=provenance,
            )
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
        if identity_position is not None:
            scientific.columns[columns[identity_position]].definition["stable-unit"] = Statement(
                value=identity_definition, status="reviewed", source=provenance,
            )
        if compound_key_positions is not None:
            first, second = compound_key_positions
            scientific.columns[columns[first]].definition["observation-key"] = Statement(
                value=f"The input key is {names[first]} together with {names[second]}.",
                status="reviewed", source=provenance,
            )
        validate_evidence(scientific, source_texts)
        append_revision(
            db, pack, None, revision_id, uuid4(), "a" * 64, account, scientific,
            [UUID(key) for key in source_texts], "reviewed",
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
        revision = db.get(ContextRevision, study.revision)
        pack = locked_pack(db, study.version)
        append_revision(db, pack, revision, uuid4(), uuid4(), "b" * 64, study.owner,
                        empty_content(study.version, list(db.get(DatasetVersion, study.version).columns)), [], "draft")
        db.commit()
    assert start(owner, study, body)["context_revision_id"] == str(study.revision)
    assert_counts(1)


@pytest.mark.parametrize("first", ["apply", "start"])
def test_apply_and_first_start_serialize(owner, monkeypatch, first):
    study = make_study(owner)
    body = start_body(owner, study)
    turn = proposal(study)
    entered, release, attempted = Event(), Event(), Event()
    if first == "apply":
        real_apply = chat_service.apply_context

        def held_apply(*args, **kwargs):
            entered.set()
            assert release.wait(10)
            return real_apply(*args, **kwargs)

        monkeypatch.setattr(chat_service, "apply_context", held_apply)
    else:
        real_append = ExperimentTransaction.append_launch

        def held_append(*args, **kwargs):
            entered.set()
            assert release.wait(10)
            return real_append(*args, **kwargs)

        monkeypatch.setattr(ExperimentTransaction, "append_launch", held_append)

    def do_start():
        with independent(owner) as client:
            return client.post(ROOT, json=body)

    def do_apply():
        with independent(owner) as client:
            return client.post(f"/api/conversations/{study.conversation}/turns/{turn}/apply-context")

    def competing():
        attempted.set()
        return (do_start if first == "apply" else do_apply)()

    with ThreadPoolExecutor(max_workers=2) as workers:
        first_result = workers.submit(do_apply if first == "apply" else do_start)
        try:
            assert entered.wait(10)
            second_result = workers.submit(competing)
            assert attempted.wait(10)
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


@pytest.mark.parametrize("width", [20, 200, 2000])
def test_inventory_is_bounded_complete_and_has_unlinked_exact_pointers(owner, monkeypatch, width):
    monkeypatch.setattr(settings(), "max_columns", 2000)
    study = make_study(owner, width)
    run = start(owner, study)
    assert run["column_count"] == width
    cursor = None
    delivered = []
    while True:
        query = {"mode": "inventory", **({"cursor": cursor} if cursor else {})}
        response = read(owner, run, **query)
        assert response.status_code == 200, response.text
        assert len(response.content) <= MAX_BYTES
        assert b"never-expose-rows" not in response.content
        page = response.json()
        assert len(page["inventory"]) <= MAX_KEYS
        delivered.extend(entry["id"] for entry in page["inventory"])
        cursor = page["next_cursor"]
        if not cursor:
            assert page["scope_exhausted"] and page["delivery_complete"]
            break
        assert len(cursor.encode()) <= MAX_CURSOR_BYTES
        assert not page["delivery_complete"]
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
    assert read(owner, run, mode="exact", keys=[]).status_code == 422
    assert read(owner, run, mode="exact", keys="relationships.*").status_code == 422
    assert read(owner, run, mode="exact", keys=["雪" * 100 + str(i) for i in range(32)]).status_code == 422
    assert read(owner, run, mode="exact", keys=[f"unknown{i}" for i in range(MAX_KEYS + 1)]).status_code == 422
    with Session(engine()) as db:
        with pytest.raises(EvidenceInvalid):
            AnalysisRuns().evidence(
                ExperimentTransaction(db, LocalFiles(tmp_path)), study.owner, UUID(run["id"]), "design",
                EvidenceQuery(mode="inventory", cursor=cursor),
            )
    with TestClient(app, headers={"X-Causal-Client": "web"}) as stranger:
        assert stranger.post("/api/auth/login", json={"email": "other@example.com", "password": PASSWORD}).status_code == 200
        assert stranger.get(ROOT, params={"conversation_id": study.conversation}).status_code == 404
        assert stranger.get(f"{ROOT}/{run['id']}").status_code == 404
        assert stranger.get(f"{ROOT}/{run['id']}/events").status_code == 404
        assert read(stranger, run, mode="inventory", cursor=cursor).status_code == 404


def test_oversized_unicode_evidence_has_exact_reopenable_spans(owner):
    study = make_study(owner, oversized=True)
    run = start(owner, study)
    cursor = None
    fragments = bytearray()
    digest = ""
    while True:
        query = {"mode": "exact", "keys": RELATION, **({"cursor": cursor} if cursor else {})}
        response = read(owner, run, **query)
        assert response.status_code == 200, response.text
        assert len(response.content) <= MAX_BYTES
        page = response.json()
        hits = [hit for hit in page["evidence"] if hit["role"] == "requested"]
        if hits:
            [hit] = hits
            part = hit["span"]
            assert part["start_byte"] == len(fragments)
            fragments.extend(part["text"].encode())
            assert part["end_byte"] == len(fragments)
            digest = hit["sha256"]
        cursor = page["next_cursor"]
        if cursor is None:
            assert page["delivery_complete"]
            break
        assert not page["delivery_complete"]
    assert sha256(fragments).hexdigest() == digest
    assert json.loads(fragments)["spans"][0]["quote"] == study.source_body.removesuffix(CHANGED_LINE)


def test_core_has_no_runtime_or_legacy_dependencies():
    for name in ("application.py", "contracts.py", "evidence.py", "ports.py"):
        source = Path(__file__).resolve().parents[1] / "backend" / "analysis_run" / name
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for module in modules:
                assert not any(
                    module == prefix or module.startswith(prefix + ".")
                    for prefix in ("backend.analysis", "backend.models", "backend.integration", "fastapi", "sqlalchemy")
                ), (name, module)
