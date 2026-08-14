"""Concurrent spool publication must not terminate the enforcing supervisor."""

import os
import shutil
import time
from pathlib import Path

from docker import explore_worker


def test_published_directory_can_disappear_after_enumeration(tmp_path, monkeypatch):
    monkeypatch.setattr(explore_worker, "QUEUE", tmp_path)
    preparing = tmp_path / "a.preparing"
    preparing.mkdir()
    (preparing / "ready").touch()
    published = tmp_path / "b"
    published.mkdir()
    (published / "ready").touch()
    original = Path.stat

    def intercepted(path, *args, **kwargs):
        if path == preparing:
            preparing.rename(tmp_path / "c")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", intercepted)
    assert list(explore_worker.queued_jobs()) == [published]
    monkeypatch.setattr(Path, "stat", original)
    assert list(explore_worker.queued_jobs()) == [published, tmp_path / "c"]


def test_cleanup_tolerates_removed_expired_jobs_and_preserves_live_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(explore_worker, "QUEUE", tmp_path)
    expired = tmp_path / "a"
    expired.mkdir()
    os.utime(expired, (time.time() - 901, time.time() - 901))
    live = tmp_path / "b"
    live.mkdir()
    (live / "ready").touch()
    completed = tmp_path / "c"
    completed.mkdir()
    (completed / "ready").touch()
    (completed / "result.json").write_text("{}")
    (tmp_path / "health.json").write_text("{}")
    original = shutil.rmtree

    def remove_concurrently(path):
        original(path)
        raise FileNotFoundError(path)

    monkeypatch.setattr(shutil, "rmtree", remove_concurrently)
    assert list(explore_worker.queued_jobs()) == [live]
    assert not expired.exists()
    assert (completed / "result.json").read_text() == "{}"


def test_live_rows_are_never_staged_for_incompatible_sandbox(tmp_path, monkeypatch):
    from uuid import uuid4

    import pytest

    from backend.config import settings
    from backend.execution import runner

    monkeypatch.setattr(settings(), "sandbox_queue", tmp_path)
    monkeypatch.setattr(settings(), "storage_dir", tmp_path)
    monkeypatch.setattr(runner, "ready", lambda: {"runtime_hash": "previous", "runtime": {}})
    identity = uuid4()
    with pytest.raises(RuntimeError, match="live execution release"):
        runner.prepare(identity, "pass", b"example", {}, "previous", gated=True)
    assert not (tmp_path / str(identity)).exists()
    assert not (tmp_path / f"{identity}.preparing").exists()
