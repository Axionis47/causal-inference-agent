"""Private spool adapter. Only the separate enforcing Docker service executes Python."""

import hashlib
import json
import math
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from langsmith import traceable

from backend.config import settings
from backend.storage import files


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def ready() -> dict[str, Any]:
    try:
        # A busy host can briefly delay the heartbeat. Never admit work on
        # stale evidence, and never retry an invalid runtime identity here.
        deadline = time.monotonic() + 10
        while True:
            health: dict[str, Any] = json.loads((settings().sandbox_queue / "health.json").read_text())
            checksum = digest(json.dumps(health["runtime"], sort_keys=True, separators=(",", ":")).encode())
            if health["enforced"] is not True or checksum != health["runtime_hash"]:
                raise ValueError("Mismatched runtime")
            age = time.time() - health["at"]
            if -5 <= age <= 5:
                return health
            if time.monotonic() >= deadline or not math.isfinite(age):
                raise ValueError("Stale runtime")
            time.sleep(0.25)
    except (OSError, TypeError, ValueError, KeyError) as error:
        raise RuntimeError(
            "The isolated runner is unavailable. Check the sandbox service and retry."
        ) from error


def ordinary(path: Path) -> bytes:
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > 5 * 1024 * 1024:
        raise ValueError("Runner output must be a bounded regular file without links.")
    return path.read_bytes()


@dataclass(frozen=True)
class PreparedRun:
    identity: UUID
    job: Path
    receipt_key: str
    request_hash: str
    runtime_hash: str


def _completed(run: PreparedRun) -> dict[str, Any] | None:
    path = files().path(run.receipt_key)
    if not path.exists():
        return None
    receipt: dict[str, Any] = json.loads(path.read_bytes())
    if receipt["request_hash"] != run.request_hash or receipt["runtime_hash"] != run.runtime_hash:
        raise ValueError("A resumed script differs from its original inputs or runtime.")
    return receipt


def prepare(
    identity: UUID, code: str, csv: bytes, inputs: dict[str, bytes], runtime_hash: str, *,
    gated: bool = False,
) -> PreparedRun:
    """Stage one exact request. Gated requests await an explicit release before application."""
    request_hash = digest(
        code.encode()
        + csv
        + b"".join(name.encode() + digest(raw).encode() for name, raw in sorted(inputs.items()))
        + (b"trusted-application-gate-v1" if gated else b"")
    )
    job = settings().sandbox_queue / str(identity)
    prepared = PreparedRun(identity, job, f"exploration/{identity}/receipt.json", request_hash, runtime_hash)
    if _completed(prepared) is not None:
        return prepared
    if job.exists():
        spec = json.loads((job / "request.json").read_text())
        if spec.get("request_hash") != request_hash or spec.get("gated", False) != gated:
            raise ValueError("A queued script has different inputs.")
        if (job / "result.json").exists():
            return prepared
    health = ready()
    if gated and health.get("runtime", {}).get("gated_execution") != 1:
        raise RuntimeError("This sandbox cannot wait for a live execution release. Rebuild the sandbox.")
    if health["runtime_hash"] != runtime_hash:
        raise RuntimeError("The sandbox runtime changed during this turn. Start a new message.")
    if not job.exists():
        temporary = settings().sandbox_queue / (str(identity) + ".preparing")
        temporary.mkdir(mode=0o700, exist_ok=True)
        bundle = temporary / "input" / "bundle"
        bundle.mkdir(parents=True, exist_ok=True)
        (temporary / "input" / "table.csv").write_bytes(csv)
        for name, raw in inputs.items():
            target = bundle / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        (temporary / "code.py").write_text(code)
        (temporary / "request.json").write_text(
            json.dumps(
                {
                    "timeout": 60,
                    "expires_at": time.time() + 300,
                    "runtime_hash": runtime_hash,
                    "request_hash": request_hash,
                    "gated": gated,
                }
            )
        )
        os.rename(temporary, job)
    (job / "ready").touch()
    return prepared


def await_acceptance(run: PreparedRun) -> None:
    """Verify the trusted supervisor's marker, which precedes reading runtime inputs."""
    if _completed(run) is not None:
        return
    marker = run.job / "accepted.json"
    deadline = time.monotonic() + 300
    while not marker.exists():
        if (run.job / "cancel").exists() or (run.job / "result.json").exists():
            raise RuntimeError("The trusted worker did not accept this request.")
        ready()
        if time.monotonic() > deadline:
            raise RuntimeError("The trusted worker did not acknowledge the exact request.")
        time.sleep(0.1)
    if json.loads(ordinary(marker)) != {"request_hash": run.request_hash, "runtime_hash": run.runtime_hash}:
        raise ValueError("The worker acceptance differs from the staged request.")


def release(run: PreparedRun) -> None:
    if (run.job / "cancel").exists():
        raise RuntimeError("The trusted request was cancelled.")
    if _completed(run) is None and not (run.job / "result.json").exists():
        (run.job / "release").touch(exist_ok=True)


def cancel(identity: UUID) -> None:
    job = settings().sandbox_queue / str(identity)
    if job.is_dir() and not (job / "result.json").exists():
        (job / "cancel").touch(exist_ok=True)


def collect(
    run: PreparedRun, code: str, *, gated: bool = False, aggregate_only: str | None = None,
) -> dict[str, Any]:
    """Recover a durable receipt, waiting for the exact prepared request if needed."""
    existing = _completed(run)
    if existing is not None:
        return existing
    job = run.job
    deadline = time.monotonic() + 300
    while not (job / "result.json").exists():
        ready()
        if time.monotonic() > deadline:
            (job / "cancel").touch()
            raise RuntimeError("The visualization runner timed out. Retry to inspect the recorded attempt.")
        time.sleep(0.1)
    result: dict[str, Any] = json.loads((job / "result.json").read_text())
    if result["runtime_hash"] != run.runtime_hash or gated and result.get("request_hash") != run.request_hash:
        raise ValueError("Runner output has a different runtime identity.")
    store = files()
    saved: dict[str, dict[str, str]] = {}
    source = {} if aggregate_only else {"code.py": code.encode()}
    if aggregate_only and (job / "output" / aggregate_only).exists():
        source[aggregate_only] = ordinary(job / "output" / aggregate_only)
    elif not aggregate_only and (job / "output").is_dir():
        for path in (job / "output").iterdir():
            if path.suffix in {".png", ".csv", ".json", ".txt"}:
                source[path.name] = ordinary(path)
    if sum(map(len, source.values())) > 25 * 1024 * 1024:
        raise ValueError("Runner outputs exceeded the publication limit.")
    facts: dict[str, float] = {}
    if aggregate_only:
        result["stdout"] = ""
        result["stderr"] = "" if result["ok"] else "The verified program did not complete."
    elif result["ok"]:
        try:
            parsed = json.loads(source.get("facts.json", b"{}"))
            if not isinstance(parsed, dict) or len(parsed) > 500:
                raise ValueError("facts.json must contain at most 500 named finite numbers.")
            for key, value in parsed.items():
                if (
                    not isinstance(key, str)
                    or len(key) > 200
                    or isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError("facts.json must be a flat object of finite numeric values.")
                facts[key] = float(value)
        except (ValueError, TypeError) as error:
            result["ok"] = False
            result["stderr"] += f"\nInvalid facts.json: {error}"
    for name, raw in source.items():
        key = f"exploration/{run.identity}/{name}"
        store.put(key, raw)
        saved[name] = {"key": key, "sha256": digest(raw)}
    receipt = {**result, "request_hash": run.request_hash, "files": saved, "facts": facts}
    store.put(run.receipt_key, json.dumps(receipt, allow_nan=False).encode())
    return receipt


@traceable(name="exploration-python", run_type="tool")
def run(identity: UUID, code: str, csv: bytes, inputs: dict[str, bytes], runtime_hash: str) -> dict[str, Any]:
    """Idempotent script delivery. Results are retained independently of graph checkpoints."""
    return collect(prepare(identity, code, csv, inputs, runtime_hash), code)
