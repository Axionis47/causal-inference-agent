from datetime import timedelta

from conftest import PASSWORD
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from backend.auth import COOKIE, digest
from backend.db import engine
from backend.models import AuthSession, now


def test_login_session_expiry_logout_and_csrf(client: TestClient):
    assert client.get("/api/datasets").status_code == 401
    assert (
        client.post("/api/auth/login", json={"email": "owner@example.com", "password": "wrong"}).status_code
        == 401
    )
    login = client.post("/api/auth/login", json={"email": "owner@example.com", "password": PASSWORD})
    assert login.status_code == 200
    assert "HttpOnly" in login.headers["set-cookie"] and "SameSite=strict" in login.headers["set-cookie"]
    token = client.cookies.get(COOKIE)
    with Session(engine()) as db:
        record = db.get(AuthSession, digest(token))
        assert record and record.token_hash != token
        db.execute(update(AuthSession).values(expires_at=now() - timedelta(seconds=1)))
        db.commit()
    assert client.get("/api/auth/me").status_code == 401
    assert (
        client.post(
            "/api/auth/login",
            json={"email": "owner@example.com", "password": PASSWORD},
            headers={"Origin": "https://other.example"},
        ).status_code
        == 403
    )
    client.post("/api/auth/login", json={"email": "owner@example.com", "password": PASSWORD})
    old = client.cookies.get(COOKIE)
    assert client.post("/api/auth/logout").status_code == 204
    assert client.get("/api/auth/me", headers={"Cookie": f"{COOKIE}={old}"}).status_code == 401
