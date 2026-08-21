"""Real PostgreSQL/storage journeys with scripted model outputs, never live calls."""

from uuid import UUID, uuid4

import pytest
from conftest import PASSWORD
from fastapi.testclient import TestClient
from sqlalchemy import select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from backend import model_access
from backend.context.contracts import COLUMN_FIELDS, DATASET_FIELDS, empty_content
from backend.context.extraction import Assessment, Extraction, materialize
from backend.context.postgres import PostgresContext
from backend.db import engine
from backend.integration.context import (
    context_library,
    mark_context_deliveries_failed,
    run_context_preparation,
)
from backend.integration.datasets import dataset_reader
from backend.models import ContextPreparation, ContextRevision, SourceMaterial

SOURCE = "Each row is a pupil. Café 🧪.\r\nCourse completion was voluntary before the exam.\r\nScore is the exam mark, from 0 to 100.\r\n"


def dataset(client: TestClient) -> dict:
    response = client.post(
        "/api/datasets",
        data={"title": "Context test", "submission_id": str(uuid4())},
        files={"file": ("study.csv", b"course,score\nyes,80\nno,70\n", "text/csv")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def workspace(client: TestClient) -> str:
    return f"/api/versions/{dataset(client)['version']['id']}/context"


def source(client: TestClient, base: str, content: str = SOURCE, submission: str | None = None) -> dict:
    response = client.post(
        base + "/sources",
        data={"title": "Study account", "kind": "file", "submission_id": submission or str(uuid4())},
        files={"file": ("account.md", content.encode(), "text/markdown")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def scripted(request):
    if request.response_model is Assessment:
        return Assessment()
    payload = request.payload
    cols = [c["column_id"] for c in sorted(payload["columns"], key=lambda column: column["position"])]
    sid = payload["sources"][0]["source_id"]

    def claim(identity, scope, value, line, **fields):
        return {
            "id": identity,
            "scope": scope,
            "value": value,
            "citations": [{"source_id": sid, "source_line": line}],
            **fields,
        }

    return Extraction.model_validate({
        "column_ids": cols,
        "dataset": [claim("rows", "dataset", "Each row is a pupil.", 1, field="observations")],
        "columns": [
            claim("meaning", "column", "Course completion.", 2, field="definition", column_ids=[cols[0]]),
            claim("time", "column", "Before the exam.", 2, field="collection_time", column_ids=[cols[0]]),
        ],
        "concepts": [claim("event", "concept", "Exam", 3, kind="event")],
        "relationships": [
            claim(
                "relation", "relationship", "Course completion preceded the exam.", 2,
                kind="temporal_order",
                participants=[
                    {"kind": "column", "id": cols[0], "role": "from"},
                    {"kind": "event", "id": "event", "role": "to"},
                ],
                conditions="For these pupils.",
            )
        ],
    })


def enqueue(client, base, parent=None, content=SOURCE):
    material = source(client, base, content)
    body = {"submission_id": str(uuid4()), "expected_revision_id": parent, "source_ids": [material["id"]]}
    response = client.post(base + "/preparations", json=body)
    assert response.status_code == 202, response.text
    return material, body, response.json()["id"]


def run(client, base, run_id):
    run_context_preparation(UUID(run_id))
    return client.get(f"{base}/preparations/{run_id}").raise_for_status().json()


def save(client, base, parent, **changes):
    body = {"submission_id": str(uuid4()), "expected_revision_id": parent["id"], **changes}
    return client.post(base + "/revisions", json=body)


@pytest.fixture
def prepared(owner, monkeypatch):
    monkeypatch.setattr(model_access, "structured", scripted)
    base = workspace(owner)
    material, body, run_id = enqueue(owner, base)
    status = run(owner, base, run_id)
    assert status["status"] == "succeeded", status
    revision = owner.get(base + "/revisions/" + status["result_revision_id"]).raise_for_status().json()
    return owner, base, material, body, run_id, revision


def test_source_and_keyed_revision_roundtrip(prepared, monkeypatch):
    client, base, material, body, run_id, revision = prepared
    assert client.get(base + "/sources/" + material["id"] + "/file").content == SOURCE.encode()
    assert client.get(base + "/sources/" + material["id"]).json()["text"] == SOURCE
    content = revision["content"]
    assert set(content["dataset"]) == set(DATASET_FIELDS)
    assert all(set(c) == {"identity", *COLUMN_FIELDS} for c in content["columns"].values())
    statement = next(iter(content["dataset"]["observations"].values()))
    cite = statement["citations"][0]
    assert SOURCE[cite["start"] : cite["end"]] == cite["quote"] == SOURCE.splitlines(keepends=True)[0]
    monkeypatch.setattr(model_access, "structured", lambda request: pytest.fail("Reads must never invoke a model"))
    assert client.get(base + "/revisions/" + revision["id"]).json() == revision
    assert client.post(base + "/preparations", json=body).json()["id"] == run_id
    assert client.post(base + "/preparations", json={**body, "source_ids": [str(uuid4())]}).status_code == 409
    cid = next(k for k, column in content["columns"].items() if column["identity"]["position"] == 0)
    path = f"{base}/revisions/{revision['id']}/read"
    read = client.get(path, params={"key": "columns." + cid})
    assert read.status_code == 200, read.text
    view = read.json()
    assert view["content"]["relationships"] and view["content"]["concepts"]
    assert view["content"]["dataset"]["observations"] and material["id"] in view["sources"]
    assert any(k.startswith("relationships.") for k in view["included_keys"])
    assert client.get(path, params={"key": f"columns.{cid}.reference_period"}).status_code == 200
    assert client.get(path, params={"key": "dataset.fake"}).status_code == 422


def test_structural_correction_is_bounded_and_recorded(owner, monkeypatch):
    base = workspace(owner)
    _, _, run_id = enqueue(owner, base)
    invocation = 0

    def malformed_once(request):
        nonlocal invocation
        invocation += 1
        result = scripted(request)
        if invocation == 1:
            result.column_ids = ["invented-column"]
        return result

    monkeypatch.setattr(model_access, "structured", malformed_once)
    operation_id = UUID(run_id)
    run_context_preparation(operation_id)
    with Session(engine()) as db:
        operation = db.get(ContextPreparation, operation_id)
        assert operation.status == "succeeded" and operation.calls == invocation == 3
        assert "exact column identity" in operation.steps["validation_correction"]["validation_errors"]
        assert [a["stage"] for a in operation.steps["attempts"]] == ["extract", "correct", "reassess"]
        assert operation.inputs["extract_prompt"] and operation.inputs["schema_digest"]


def test_provider_schema_preserves_scope_and_relationship_constraints():
    schema = model_access.provider_schema(Extraction)
    column = schema["properties"]["columns"]["items"]
    relation = schema["properties"]["relationships"]["items"]
    assert column["properties"]["scope"]["enum"] == ["column"]
    assert "collection_time" in column["properties"]["field"]["enum"]
    assert relation["properties"]["participants"]["minItems"] == 2
    assert "no_causal_influence" in relation["properties"]["kind"]["anyOf"][0]["enum"]
    assert "kind" not in relation["required"]


def test_shared_source_meaning_is_published_under_every_selected_column():
    version, preparation, author, source_id = uuid4(), uuid4(), uuid4(), uuid4()
    content = empty_content(version, ["math score", "reading score", "writing score"])
    columns = list(content.columns)
    extraction = Extraction.model_validate(
        {
            "column_ids": columns,
            "columns": [
                {
                    "scope": "column",
                    "id": "shared-definition",
                    "column_ids": columns,
                    "field": "definition",
                    "value": "Exam marks from 0 to 100.",
                    "citations": [{"source_id": str(source_id), "source_line": 1}],
                }
            ],
        }
    )
    saved = materialize(
        extraction,
        content,
        {str(source_id): "Math, reading and writing scores are exam marks from 0 to 100.\r\n"},
        preparation,
        author,
    )
    ids = []
    for column in saved.columns.values():
        assert len(column.definition) == 1
        identity, statement = next(iter(column.definition.items()))
        ids.append(identity)
        assert (
            statement.value == "Exam marks from 0 to 100." and statement.citations[0].source_id == source_id
        )
    assert len(set(ids)) == 3


def test_failed_delivery_is_visible_and_cannot_overwrite_a_retry(owner, fail_delivery):
    base = workspace(owner)
    _, _, run_id = enqueue(owner, base)
    identity = UUID(run_id)
    with Session(engine()) as db:
        old_job = db.get(ContextPreparation, identity).job_id
    failed_jobs = fail_delivery(old_job)
    mark_context_deliveries_failed(failed_jobs)
    assert owner.get(base + "/preparations/" + run_id).json()["status"] == "failed"
    assert owner.post(base + "/preparations/" + run_id + "/retry").status_code == 202
    mark_context_deliveries_failed(failed_jobs)
    current = owner.get(base + "/preparations/" + run_id).json()
    assert current["status"] == "queued" and current["calls"] == 0


def test_review_replacement_history_conflicts_and_unknowns(prepared):
    client, base, _, _, _, original = prepared
    old_id = next(iter(original["content"]["dataset"]["observations"]))
    body = {
        "submission_id": str(uuid4()),
        "expected_revision_id": original["id"],
        "state": "reviewed",
        "leave_remaining_unresolved": True,
        "edits": [
            {
                "action": "replace",
                "key": f"dataset.observations.{old_id}",
                "reason": "Clarify the source account.",
                "statement": {"value": "Each row is an enrolled pupil who took the exam."},
            }
        ],
    }
    response = client.post(base + "/revisions", json=body)
    assert response.status_code == 201, response.text
    reviewed = response.json()
    assert reviewed["state"] == "reviewed"
    values = reviewed["content"]["dataset"]["observations"]
    assert values[old_id]["status"] == "withdrawn"
    new_id = next(k for k in values if k != old_id)
    assert values[new_id]["replaces"] == old_id and values[new_id]["source"]["kind"] == "review"
    assert all(r["status"] == "unresolved" for r in reviewed["content"]["relationships"].values())
    assert client.get(base + "/revisions/" + original["id"]).json() == original
    assert client.post(base + "/revisions", json=body).json()["id"] == reviewed["id"]
    assert client.post(base + "/revisions", json={**body, "submission_id": str(uuid4())}).status_code == 409
    assert client.post(base + "/revisions", json={**body, "state": "draft"}).status_code == 409
    read = client.get(
        base + "/revisions/" + reviewed["id"] + "/read", params={"key": f"dataset.observations.{new_id}"}
    )
    assert read.status_code == 200 and old_id in read.json()["content"]["dataset"]["observations"]


def test_multiple_sources_append_without_resetting_review(prepared):
    client, base, _, _, _, original = prepared
    reviewed = save(client, base, original, state="reviewed", leave_remaining_unresolved=True).json()
    extra, _, run_id = enqueue(client, base, reviewed["id"], SOURCE.replace("pupil", "household"))
    workspace = client.get(base).raise_for_status().json()
    assert workspace["current_revision_id"] == reviewed["id"]
    assert set(workspace["current_source_ids"]) == reviewed["sources"].keys()
    assert extra["id"] in {s["id"] for s in workspace["sources"]}
    status = run(client, base, run_id)
    new = client.get(base + "/revisions/" + status["result_revision_id"]).json()
    workspace = client.get(base).raise_for_status().json()
    assert workspace["current_revision_id"] == new["id"]
    assert client.get(base + "/status").raise_for_status().json() == {
        "current_revision_id": new["id"], "source_count": 2, "preparation": status,
    }
    assert set(workspace["current_source_ids"]) == new["sources"].keys()
    assert len(new["sources"]) == 2
    assert len(new["content"]["dataset"]["observations"]) == 2
    for sid, claim in reviewed["content"]["dataset"]["observations"].items():
        assert new["content"]["dataset"]["observations"][sid] == claim


def test_cross_owner_and_cross_version_access(prepared):
    client, base, material, body, run_id, revision = prepared
    other_base = workspace(client)
    assert client.get(other_base).raise_for_status().json()["current_source_ids"] == []
    assert client.get(other_base + "/revisions/" + revision["id"]).status_code == 404
    assert client.get(other_base + "/sources/" + material["id"]).status_code == 404
    assert client.post(other_base + "/preparations", json=body).status_code == 404
    client.post("/api/auth/login", json={"email": "other@example.com", "password": PASSWORD})
    for path in [
        "",
        "/status",
        "/sources/" + material["id"],
        "/sources/" + material["id"] + "/file",
        "/revisions/" + revision["id"],
        "/preparations/" + run_id,
    ]:
        assert client.get(base + path).status_code == 404


def test_source_retries_validation_and_storage_failure(owner, monkeypatch):
    base = workspace(owner)
    submission = str(uuid4())
    first = source(owner, base, submission=submission)
    assert source(owner, base, submission=submission)["id"] == first["id"]
    for filename, content in [
        ("bad.pdf", b"hello"),
        ("bad.txt", b"\xff"),
        ("bad.txt", b"\x00"),
        ("empty.txt", b" "),
        ("large.txt", b"x" * (1024 * 1024 + 1)),
    ]:
        response = owner.post(
            base + "/sources",
            data={"title": "Bad", "kind": "file", "submission_id": str(uuid4())},
            files={"file": (filename, content)},
        )
        assert response.status_code in [413, 422]
    from backend.storage import LocalFiles

    def fail(*a):
        raise OSError("disk offline")

    monkeypatch.setattr(LocalFiles, "put", fail)
    failed = owner.post(
        base + "/sources",
        data={"title": "Good", "kind": "file", "submission_id": str(uuid4())},
        files={"file": ("fine.md", b"Good source")},
    )
    assert failed.status_code == 503
    assert len(owner.get(base).json()["sources"]) == 1


def test_failed_call_resume_and_budget(prepared, monkeypatch):
    client, base, _, _, _, revision = prepared
    _, _, run_id = enqueue(client, base, revision["id"])

    def fail_assessment(request):
        if request.response_model is Assessment:
            raise RuntimeError("provider offline")
        return scripted(request)

    monkeypatch.setattr(model_access, "structured", fail_assessment)
    failed = run(client, base, run_id)
    assert failed["status"] == "failed" and failed["calls"] == 2
    assert client.get(base).json()["current_revision_id"] == revision["id"]
    monkeypatch.setattr(model_access, "structured", scripted)
    assert client.post(base + "/preparations/" + run_id + "/retry").status_code == 202
    done = run(client, base, run_id)
    assert done["status"] == "succeeded" and done["calls"] == 3
    assert run(client, base, run_id)["calls"] == 3


def test_stale_preparation_does_not_overwrite_edits(prepared):
    client, base, _, _, _, revision = prepared
    _, _, run_id = enqueue(client, base, revision["id"])
    changed = save(client, base, revision, leave_remaining_unresolved=True).json()
    status = run(client, base, run_id)
    assert status["status"] == "failed" and "Context changed" in status["error"]
    assert client.get(base).json()["current_revision_id"] == changed["id"]
    with Session(engine()) as db:
        assert "candidate" in db.get(ContextPreparation, UUID(run_id)).steps


def test_database_immutability_and_forged_citations(prepared):
    client, base, material, _, run_id, revision = prepared
    for model, identity, values in [
        (SourceMaterial, material["id"], {"title": "changed"}),
        (ContextRevision, revision["id"], {"state": "reviewed"}),
        (ContextPreparation, run_id, {"inputs": {}}),
    ]:
        with Session(engine()) as db, pytest.raises(DBAPIError):
            db.execute(update(model).where(model.id == UUID(identity)).values(**values))
            db.commit()
    existing = next(iter(revision["content"]["dataset"]["observations"].values()))
    cite = {**existing["citations"][0], "quote": "forged"}
    statement = {"value": "Claim", "citations": [cite]}
    result = save(client, base, revision, edits=[
        {"action": "add", "key": "dataset.population", "statement": statement}
    ])
    assert result.status_code == 422
    assert client.get(base).json()["current_revision_id"] == revision["id"]


def test_invalid_model_citations_and_assessment_do_not_publish(owner, monkeypatch):
    base = workspace(owner)
    _, _, run_id = enqueue(owner, base)

    def bad(request):
        result = scripted(request)
        result.statements[0].citations[0].source_line = 999
        return result

    monkeypatch.setattr(model_access, "structured", bad)
    result = run(owner, base, run_id)
    assert result["status"] == "failed" and result["stage"] == "rejected"
    assert owner.get(base).json()["current_revision_id"] is None


def test_preparation_and_queue_are_one_transaction(owner, monkeypatch):
    from backend.context.contracts import PrepareInput
    from backend.models import ContextPack
    from backend.storage import files

    version_id = UUID(dataset(owner)["version"]["id"])
    material = source(owner, f"/api/versions/{version_id}/context")
    insert = PostgresContext.add_preparation

    def fail_after_both_writes(repository, operation):
        assert operation.job_id is not None
        insert(repository, operation)
        raise RuntimeError("crash before commit")

    monkeypatch.setattr(PostgresContext, "add_preparation", fail_after_both_writes)
    with Session(engine()) as db:
        before = db.scalar(text("SELECT count(*) FROM procrastinate_jobs"))
        version = dataset_reader(db).find_bound_version(version_id)
        assert version is not None
        with pytest.raises(RuntimeError, match="crash before commit"):
            context_library(db, files()).prepare(
                version,
                PrepareInput(
                    submission_id=uuid4(), expected_revision_id=None, source_ids=[UUID(material["id"])]
                ),
            )
        db.rollback()
        assert db.scalar(text("SELECT count(*) FROM procrastinate_jobs")) == before
        pack = db.scalar(select(ContextPack).where(ContextPack.version_id == version_id))
        assert not list(db.scalars(select(ContextPreparation).where(ContextPreparation.pack_id == pack.id)))


def test_interrupted_worker_resumes_saved_step_and_enforces_budget(prepared, monkeypatch):
    client, base, _, _, _, revision = prepared
    _, _, run_id = enqueue(client, base, revision["id"])

    def interrupted(request):
        if request.response_model is Assessment:
            raise KeyboardInterrupt("worker terminated")
        return scripted(request)

    monkeypatch.setattr(model_access, "structured", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_context_preparation(UUID(run_id))
    with Session(engine()) as db:
        record = db.get(ContextPreparation, UUID(run_id))
        assert record.calls == 2 and "extract" in record.steps
    monkeypatch.setattr(model_access, "structured", scripted)
    done = run(client, base, run_id)
    assert done["status"] == "succeeded" and done["calls"] == 3
    # A separate interrupted job with all four reservations used cannot make another call.
    _, _, run_id = enqueue(client, base, done["result_revision_id"])
    with Session(engine()) as db:
        db.execute(
            update(ContextPreparation)
            .where(ContextPreparation.id == UUID(run_id))
            .values(calls=4, status="running")
        )
        db.commit()
    monkeypatch.setattr(model_access, "structured", lambda request: pytest.fail("budget exceeded"))
    assert run(client, base, run_id)["status"] == "failed"


def test_review_does_not_review_relationship_and_source_membership_is_frozen(prepared):
    client, base, _, _, _, revision = prepared
    cid = next(
        k for k, column in revision["content"]["columns"].items() if column["identity"]["position"] == 0
    )
    definition = next(iter(revision["content"]["columns"][cid]["definition"]))
    key = f"columns.{cid}.definition.{definition}"
    response = save(client, base, revision, edits=[{"action": "review", "key": key}])
    assert response.status_code == 201, response.text
    new = response.json()
    assert all(r["status"] == "proposed" for r in new["content"]["relationships"].values())
    extra = source(client, base)
    with Session(engine()) as db:
        with pytest.raises(DBAPIError):
            db.execute(
                text(
                    "INSERT INTO context_revision_sources (revision_id,source_id,version_id) VALUES (:revision,:source,:version)"
                ),
                {"revision": revision["id"], "source": extra["id"], "version": new["version_id"]},
            )
            db.commit()


def test_descriptive_multiparty_relations_and_derived_index(prepared):
    client, base, _, _, _, original = prepared
    columns = list(original["content"]["columns"])
    event = next(iter(original["content"]["concepts"]))
    participants = [{"kind": "column", "id": cid} for cid in columns]
    participants.append({"kind": "event", "id": event})
    response = client.post(
        base + "/revisions",
        json={
            "submission_id": str(uuid4()),
            "expected_revision_id": original["id"],
            "edits": [
                {
                    "action": "add",
                    "key": "relationships",
                    "statement": {
                        "value": value,
                        "participants": participants,
                        "qualifications": "Account remains uncertain.",
                        "conditions": "During the reported exam.",
                        "timing": "Same term.",
                        "directness": "unspecified",
                        "absence_scope": "direct_effect",
                    },
                }
                for value in [
                    "One account denies a direct effect, leaving other pathways unknown.",
                    "A second account denies a direct effect only under these conditions.",
                ]
            ],
        },
    )
    assert response.status_code == 201, response.text
    saved = response.json()
    assert saved["schema_version"] == "2"
    added = {
        rid: r
        for rid, r in saved["content"]["relationships"].items()
        if rid not in original["content"]["relationships"]
    }
    assert len(added) == 2
    assert all(r["kind"] is None and len(r["participants"]) == 3 for r in added.values())
    view = client.get(base + f"/revisions/{saved['id']}/read", params={"key": f"columns.{columns[0]}"}).json()
    assert set(view["related_to"][columns[0]][columns[1]]) == set(added)
    assert set(added) <= set(view["related_to"][columns[0]][event])
    for rid, claim in added.items():
        assert view["content"]["relationships"][rid] == claim
        assert f"relationships.{rid}" in view["included_keys"]
    assert client.get(base + f"/revisions/{original['id']}").json() == original
    rid = next(iter(added))
    edit = {"action": "withdraw", "key": f"relationships.{rid}", "reason": "Account retracted."}
    withdrawn = save(client, base, saved, edits=[edit]).json()
    view = client.get(
        base + f"/revisions/{withdrawn['id']}/read", params={"key": f"relationships.{rid}"}
    ).json()
    assert view["related_to"] == {}
    assert view["content"]["relationships"][rid]["status"] == "withdrawn"


def test_unchanged_saves_do_not_create_revisions(prepared):
    client, base, _, _, _, original = prepared
    body = {"submission_id": str(uuid4()), "expected_revision_id": original["id"], "state": "draft"}
    response = client.post(base + "/revisions", json=body)
    assert response.status_code == 422 and "no context" in response.text
    assert len(client.get(base).json()["revisions"]) == 1
    # A review-state transition is meaningful, even with no wording changes.
    reviewed = client.post(
        base + "/revisions", json={**body, "state": "reviewed", "leave_remaining_unresolved": True}
    )
    assert reviewed.status_code == 201, reviewed.text
    saved = reviewed.json()
    key = "dataset.observations." + next(iter(saved["content"]["dataset"]["observations"]))
    response = save(
        client, base, saved, state="reviewed", leave_remaining_unresolved=True,
        edits=[{"action": "unresolved", "key": key}],
    )
    assert response.status_code == 422, response.text
    assert len(client.get(base).json()["revisions"]) == 2
    assert client.get(base + f"/revisions/{original['id']}").json() == original
