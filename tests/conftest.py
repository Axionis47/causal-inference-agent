import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from sqlalchemy import Select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

# Only the explicitly named test database is reset. The running preview is never touched.
config = dotenv_values(".env")
test_url = (
    os.environ.get("TEST_DATABASE_URL")
    or str(config.get("DATABASE_URL", "")).rsplit("/", 1)[0] + "/causal_test"
)
if make_url(test_url).database != "causal_test":
    raise RuntimeError("Tests require the separate causal_test database.")
os.environ["DATABASE_URL"] = test_url

from backend.auth import passwords  # noqa: E402
from backend.config import settings  # noqa: E402
from backend.db import engine  # noqa: E402
from backend.jobs import failed_job_ids  # noqa: E402
from backend.main import app  # noqa: E402
from backend.models import User  # noqa: E402

PASSWORD = "a-password-for-tests-only"


@pytest.fixture
def fail_delivery():
    def fail(identity: int) -> Select[int]:
        with engine().begin() as db:
            task = db.execute(text(
                "UPDATE procrastinate_jobs SET status = 'failed' WHERE id = :id RETURNING task_name"
            ), {"id": identity}).scalar_one()
        return failed_job_ids(task)

    return fail


@pytest.fixture(autouse=True)
def agent_safeguards(monkeypatch):
    def unexpected(request):
        raise AssertionError("Unit/integration tests must explicitly stub native provider calls; real-model acceptance is opt-in.")
    monkeypatch.setattr("backend.model_access.genai.Client", unexpected)
    settings.cache_clear()
    monkeypatch.setattr(settings(), "experiment_coding_enabled", False)
    monkeypatch.setattr(settings(), "experiment_live_enabled", False)


@pytest.fixture(scope="session")
def password_hash() -> str:
    return passwords.hash(PASSWORD)


@pytest.fixture
def isolated(tmp_path: Path, password_hash: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with Session(engine()) as db, db.begin():
        db.execute(
            text("TRUNCATE auth_sessions, dataset_versions, datasets, users, procrastinate_jobs CASCADE")
        )
        for email in ("owner@example.com", "other@example.com"):
            db.add(User(email=email, password_hash=password_hash))
    monkeypatch.setattr(settings(), "storage_dir", tmp_path)


@pytest.fixture
def client(isolated: None) -> Iterator[TestClient]:
    with TestClient(app, headers={"X-Causal-Client": "web"}) as client:
        yield client


@pytest.fixture
def owner(client: TestClient) -> TestClient:
    assert (
        client.post("/api/auth/login", json={"email": "owner@example.com", "password": PASSWORD}).status_code
        == 200
    )
    return client
