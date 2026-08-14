import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from conftest import PASSWORD
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from backend.config import settings
from backend.datasets.postgres import PostgresDatasets
from backend.db import engine
from backend.integration.datasets import dataset_library
from backend.models import Dataset, DatasetVersion
from backend.storage import LocalFiles

SOURCE = (
    '\ufeffid,amount,note\r\n0001,12,"Café\r\nsecond line"\r\n'
    '0002,,"commas, quotes ""and spaces"""\r\n0003,0, final \r\n'
).encode()


def submit(client, *, content=SOURCE, title="Survey % round", submission=None, headers=None):
    return client.post(
        "/api/datasets",
        data={"title": title, "submission_id": str(submission or uuid4())},
        files={"file": ("survey.csv", content, "text/csv")},
        headers=headers,
    )


@contextmanager
def signed_in(app, email="owner@example.com"):
    with TestClient(app, headers={"X-Causal-Client": "web"}) as client:
        response = client.post("/api/auth/login", json={"email": email, "password": PASSWORD})
        assert response.status_code == 200, response.text
        yield client


def test_original_bytes_and_preview_survive_reopening(owner, tmp_path):
    response = submit(owner, title="  Survey % round  ")
    assert response.status_code == 201, response.text
    dataset = response.json()
    version = dataset["version"]
    checksum = hashlib.sha256(SOURCE).hexdigest()
    assert dataset["title"] == "Survey % round"
    assert version["number"] == 1
    assert version["columns"] == ["id", "amount", "note"]
    assert (version["row_count"], version["size_bytes"], version["sha256"]) == (3, len(SOURCE), checksum)

    path = f"/api/datasets/{dataset['id']}"
    with signed_in(owner.app) as reopened:
        assert reopened.get(path).json() == dataset
        first = reopened.get(path + "/preview", params={"page": 1, "page_size": 2}).json()
        assert first == {
            "version_id": version["id"],
            "page": 1,
            "page_size": 2,
            "total_rows": 3,
            "columns": version["columns"],
            "rows": [["0001", "12", "Café\r\nsecond line"], ["0002", "", 'commas, quotes "and spaces"']],
        }
        assert reopened.get(path + "/preview", params={"page": 2, "page_size": 2}).json()["rows"] == [
            ["0003", "0", " final "]
        ]
        download = reopened.get(path + "/file")
        assert download.status_code == 200
        assert download.headers["content-disposition"] == "attachment; filename*=UTF-8''survey.csv"
        assert download.content == SOURCE

    with Session(engine()) as db:
        reader = dataset_library(db, LocalFiles(tmp_path))
        version_id = UUID(version["id"])
        assert reader.read_bound_csv(version_id, checksum) == SOURCE
        with pytest.raises(OSError, match="does not match the binding"):
            reader.read_bound_csv(version_id, "0" * 64)


def test_catalog_pages_literal_search_and_owner_isolation(owner):
    first, hidden, last = [
        submit(owner, title=title).raise_for_status().json()
        for title in ("Survey % first", "Survey ordinary", "Survey % last")
    ]
    filters = {"search": "survey %", "page_size": 1}
    for page, items, has_next in [(1, [last], True), (2, [first], False), (3, [], False)]:
        response = owner.get("/api/datasets", params={**filters, "page": page})
        assert response.json() == {"items": items, "page": page, "page_size": 1, "has_next": has_next}
    unmatched = owner.get("/api/datasets", params={"search": "missing"}).json()
    assert unmatched["items"] == [] and not unmatched["has_next"]

    with signed_in(owner.app, "other@example.com") as other:
        assert other.get("/api/datasets").json() == {
            "items": [],
            "page": 1,
            "page_size": 20,
            "has_next": False,
        }
        for suffix in ("", "/preview", "/file"):
            assert other.get(f"/api/datasets/{hidden['id']}{suffix}").status_code == 404


def test_overlapping_same_submission_publishes_once_and_conflicts_on_change(owner, tmp_path):
    start = Barrier(2, timeout=5)
    identity = uuid4()

    def upload_after_barrier(client):
        start.wait()
        return submit(client, submission=identity)

    with signed_in(owner.app) as second, ThreadPoolExecutor(max_workers=2) as workers:
        responses = list(workers.map(upload_after_barrier, (owner, second)))
    assert [response.status_code for response in responses] == [201, 201]
    dataset = responses[0].json()
    assert responses[1].json() == dataset
    assert submit(owner, title="Changed title", submission=identity).status_code == 409
    assert submit(owner, content=b"id,score\r\n123,4\r\n", submission=identity).status_code == 409
    assert len(list(tmp_path.rglob("*.csv"))) == 1
    with Session(engine()) as db:
        assert list(db.scalars(select(Dataset.id))) == [UUID(dataset["id"])]
        assert list(db.scalars(select(DatasetVersion.id))) == [UUID(dataset["version"]["id"])]


def test_saved_submission_replays_under_new_csv_policy(owner, monkeypatch):
    identity = uuid4()
    saved = submit(owner, submission=identity).raise_for_status().json()
    monkeypatch.setattr(settings(), "max_rows", 2)

    replay = submit(owner, submission=identity)
    assert replay.status_code == 201, replay.text
    assert replay.json() == saved
    malformed = b'id,value\r\n1,"unterminated\r\n'
    assert submit(owner, content=malformed, submission=identity).status_code == 409
    assert submit(owner).status_code == 422


@pytest.mark.parametrize(
    ("status", "upload"),
    [
        pytest.param(422, {"content": b""}, id="empty"),
        pytest.param(422, {"content": b"id,value\r\n"}, id="header-only"),
        pytest.param(422, {"content": b"id,id\r\n1,2\r\n"}, id="duplicate-header"),
        pytest.param(422, {"content": b"id,value\r\n1\r\n"}, id="short-row"),
        pytest.param(422, {"content": b"id,value\r\n\x00,2\r\n"}, id="nul"),
        pytest.param(422, {"content": b"id,value\r\n\xff,2\r\n"}, id="invalid-utf8"),
        pytest.param(422, {"content": b",value\r\n1,2\r\n"}, id="blank-header"),
        pytest.param(422, {"content": b'id,value\r\n1,"unclosed\r\n'}, id="open-quote"),
        pytest.param(413, {"headers": {"Content-Length": str(12 * 1024 * 1024)}}, id="oversized-envelope"),
    ],
)
def test_rejected_upload_cannot_publish(owner, tmp_path, status, upload):
    response = submit(owner, **upload)
    assert response.status_code == status, response.text
    with Session(engine()) as db:
        assert db.scalar(select(Dataset.id).limit(1)) is None
    assert not list(tmp_path.rglob("*.csv"))


def test_configured_csv_limit_applies_to_actual_file_bytes(owner, monkeypatch, tmp_path):
    accepted = b"id,x\r\n1,2\r\n"
    cap = len(accepted)
    monkeypatch.setattr(settings(), "max_upload_bytes", cap)
    identity = uuid4()
    oversized = submit(owner, content=b"id,x\r\n1,22\r\n", submission=identity)
    assert oversized.status_code == 422
    assert oversized.json() == {"detail": f"The CSV may be at most {cap:,} bytes."}
    with Session(engine()) as db:
        assert db.scalar(select(Dataset.id).limit(1)) is None
    assert not list(tmp_path.rglob("*.csv"))

    saved = submit(owner, content=accepted, submission=identity)
    assert saved.status_code == 201, saved.text
    assert saved.json()["version"]["size_bytes"] == cap


@pytest.mark.parametrize(
    ("adapter", "method", "saved_bytes"),
    [
        pytest.param(LocalFiles, "put", [], id="storage-unavailable"),
        pytest.param(PostgresDatasets, "commit", [SOURCE], id="metadata-commit-failed"),
    ],
)
def test_interrupted_upload_reuses_same_submission_without_partial_publication(
    owner, monkeypatch, tmp_path, adapter, method, saved_bytes
):
    def unavailable(*args):
        raise OSError("test write interruption")

    identity = uuid4()
    with monkeypatch.context() as fault:
        fault.setattr(adapter, method, unavailable)
        assert submit(owner, submission=identity).status_code == 503

    with Session(engine()) as db:
        assert db.scalar(select(Dataset.id).limit(1)) is None
    assert [stored.read_bytes() for stored in tmp_path.rglob("*.csv")] == saved_bytes
    retry = submit(owner, submission=identity)
    assert retry.status_code == 201, retry.text
    assert owner.get("/api/datasets").json()["items"] == [retry.json()]
    assert [stored.read_bytes() for stored in tmp_path.rglob("*.csv")] == [SOURCE]


def test_corrupt_bytes_cannot_be_previewed_or_downloaded(owner, tmp_path):
    dataset = submit(owner).raise_for_status().json()
    (stored,) = tmp_path.rglob("*.csv")
    stored.write_bytes(b"id,amount,note\r\n00,0,replaced\r\n")
    for suffix in ("/preview", "/file"):
        assert owner.get(f"/api/datasets/{dataset['id']}{suffix}").status_code == 503


def test_existing_version_cannot_be_mutated_in_the_database(owner):
    dataset = submit(owner).raise_for_status().json()
    version_id = UUID(dataset["version"]["id"])
    with Session(engine()) as db, pytest.raises(DBAPIError, match="immutable"):
        db.execute(update(DatasetVersion).where(DatasetVersion.id == version_id).values(row_count=999))
        db.commit()
    assert owner.get(f"/api/datasets/{dataset['id']}").json() == dataset
