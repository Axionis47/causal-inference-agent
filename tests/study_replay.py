"""Opt-in replay of frozen study inputs through the Analysis Runs API."""

import json
import os
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.config import settings
from backend.db import engine
from scripts.context_fixture import seed_revision

STUDIES = json.loads((Path(__file__).parent / "fixtures/causal-studies.json").read_text())
TABLES = Path(os.environ["STUDY_TABLES"])


def reviewed_context(owner, version, context):
    root = f"/api/versions/{version}/context"
    fields = context["columns"]
    notes = context["study_notes"]
    source = "\n".join([*fields.values(), *notes]) + "\n"
    uploaded = owner.post(
        root + "/sources",
        data={"submission_id": str(uuid4()), "title": "Study notes", "kind": "file"},
        files={"file": ("notes.txt", source.encode(), "text/plain")},
    ).raise_for_status().json()
    source_id = uploaded["id"]
    with Session(engine()) as db:
        initial = seed_revision(db, UUID(version), source_ids=(UUID(source_id),))
        db.commit()
    content = owner.get(f"{root}/revisions/{initial}").raise_for_status().json()["content"]
    columns = {c["identity"]["name"]: key for key, c in content["columns"].items()}
    assert columns.keys() == fields.keys()
    records = [(f"columns.{columns[name]}.definition", value) for name, value in fields.items()]
    records.extend(("dataset.study_process", note) for note in notes)
    edits = []
    offset = 0
    for line, (key, value) in enumerate(records, 1):
        citation = {
            "source_id": source_id, "source_line": line, "start": offset,
            "end": offset + len(value), "quote": value,
        }
        edits.append({
            "action": "add", "key": key, "reason": "Reviewed against the frozen study notes.",
            "statement": {"value": value, "citations": [citation]},
        })
        offset += len(value) + 1
    return owner.post(root + "/revisions", json={
        "submission_id": str(uuid4()), "expected_revision_id": str(initial),
        "state": "reviewed", "edits": edits, "analysis_brief": {"question": context["question"]},
    }).raise_for_status().json()["id"]


@pytest.mark.parametrize("name", STUDIES)
def test_frozen_study(owner, monkeypatch, name):
    monkeypatch.setattr(settings(), "experiment_design_enabled", True)
    case = STUDIES[name]
    table = (TABLES / f"{name}.csv").read_bytes()
    context = case["context"]
    assert sha256(table).hexdigest() == case["csv_sha256"]
    frozen = json.dumps(context, ensure_ascii=False, indent=2) + "\n"
    assert sha256(frozen.encode()).hexdigest() == case["context_sha256"]
    dataset = owner.post(
        "/api/datasets",
        data={"title": "Study table", "submission_id": str(uuid4())},
        files={"file": ("study.csv", table, "text/csv")},
    ).raise_for_status().json()
    version = dataset["version"]["id"]
    revision = reviewed_context(owner, version, context)
    conversation = owner.post(f"/api/versions/{version}/conversations", json={
        "title": "Study question", "submission_id": str(uuid4()), "context_revision_id": revision,
    }).raise_for_status().json()["id"]
    root = "/api/analysis-runs"
    selection = owner.get(root, params={"conversation_id": conversation}).raise_for_status().json()["selection"]
    run = owner.post(root, json={
        "conversation_id": conversation, "submission_id": str(uuid4()),
        "expected_selection_fingerprint": selection["fingerprint"],
    }).raise_for_status().json()
    assert run["dataset_sha256"] == case["csv_sha256"]
    assert run["context_revision_id"] == revision
    assert run["question"] == context["question"]
    assert owner.get(f"{root}/{run['id']}").raise_for_status().json() == run
    with Session(engine()) as db:
        queued = db.execute(text("SELECT args FROM procrastinate_jobs WHERE task_name = 'experiment.run'"))
        assert queued.scalar_one()["run_id"] == run["id"]
