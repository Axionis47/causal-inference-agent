"""Synthetic regression tests for the fixed cluster worker and registry boundary."""

import json
import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from math import comb
from pathlib import Path

import pytest

from backend.analysis_run import capabilities, cluster_runtime
from scripts.verify_experiment_capability import FIXTURE, Case, build_suite

FIXTURES = json.loads(FIXTURE.read_bytes())
CASES = {case.id: case for case in build_suite(FIXTURES)}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_known_answers(case: Case) -> None:
    if isinstance(case.expected, str):
        with pytest.raises(cluster_runtime.RuntimeInputError) as error:
            cluster_runtime.calculate(case.request)
        assert error.value.code == case.expected
    else:
        assert cluster_runtime.calculate(case.request) == case.expected


def test_exact_tails_cover_every_shape() -> None:
    assert sorted(FIXTURES["shapes"]) == [
        [total, assigned, comb(total, assigned), 2 if assigned * 2 == total else 1]
        for total in range(4, 9) for assigned in range(2, total - 1)
    ]


def test_roster_is_order_independent_and_excluded_rows_still_need_a_known_cluster() -> None:
    case = CASES["four-cluster-pinned-roster"]
    request = deepcopy(case.request)
    request["rows"].reverse()
    request["eligible_unit_keys"].reverse()
    assert cluster_runtime.calculate(request) == case.expected
    excluded = request["rows"][0]
    assert excluded["unit_key"] not in request["eligible_unit_keys"]
    excluded["cluster_id"] = "outside"
    with pytest.raises(cluster_runtime.RuntimeInputError) as error:
        cluster_runtime.calculate(request)
    assert error.value.code == "undeclared_cluster"


def test_invalid_shape_and_empty_cluster_error_order() -> None:
    request = deepcopy(CASES["four-cluster-pinned-roster"].request)
    request["rows"].pop(0)
    with pytest.raises(cluster_runtime.RuntimeInputError) as error:
        cluster_runtime.calculate(request)
    assert error.value.code == "missing_cluster"
    request["assignment"].update(clusters=list("ABCDE"), assigned_count=1)
    with pytest.raises(cluster_runtime.RuntimeInputError) as error:
        cluster_runtime.calculate(request)
    assert error.value.code == "unsupported_shape"


def test_exact_fractional_effect() -> None:
    request = deepcopy(CASES["exact-decimal-aggregation"].request)
    request["rows"][2]["outcome"] = "0.3500e0"
    effect = cluster_runtime.calculate(request)["primary"]["effect"]
    assert effect == {"numerator": 1, "denominator": 10}


def test_fixed_entry_point_emits_receipt_and_rejects_invalid_unicode() -> None:
    entry = [sys.executable, "-I", "-B", str(Path(cluster_runtime.__file__).resolve())]
    case = CASES["four-cluster-pinned-roster"]
    raw = json.dumps(case.request, indent=2).encode()
    completed = subprocess.run([*entry, "run"], input=raw, capture_output=True, check=True)
    health = json.loads(subprocess.check_output([*entry, "manifest"]))
    receipt = json.loads(completed.stdout)
    assert receipt["input_sha256"] == sha256(raw).hexdigest()
    assert receipt["operation_sha256"] == health["operation_sha256"]
    assert receipt["runtime_sha256"] == health["runtime_sha256"]
    assert isinstance(case.expected, dict)
    assert {key: receipt[key] for key in case.expected} == case.expected
    invalid = json.dumps(CASES["invalid-unicode-key"].request).encode()
    rejected = subprocess.run([*entry, "run"], input=invalid, capture_output=True, check=False)
    assert rejected.returncode == 2
    assert json.loads(rejected.stdout)["error"]["code"] == "invalid_input"
    assert rejected.stderr == b""


def test_arbitrary_attestation_cannot_supply_a_qualification(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    missing = tmp_path / "unreleased.json"
    monkeypatch.setattr(capabilities, "_RECORD", missing)
    image_id = "sha256:" + "a" * 64
    observed = cluster_runtime.manifest()
    with pytest.raises(capabilities.CapabilityUnqualified):
        capabilities.qualified_cluster(observed, observed_image_id=image_id)
    attestation = json.dumps(observed).encode()
    missing.write_bytes(attestation)
    missing.with_suffix(".sha256").write_text(sha256(attestation).hexdigest())
    with pytest.raises(capabilities.CapabilityUnqualified):
        capabilities.qualified_cluster(observed, observed_image_id=image_id)


def test_qualification_lock_covers_profile_and_enforces_runtime_limits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw = capabilities._RECORD.read_bytes()
    record = json.loads(raw)
    reviewed = tmp_path / "qualification.json"
    lock = reviewed.with_suffix(".sha256")
    reviewed.write_bytes(raw)
    lock.write_text(sha256(raw).hexdigest())
    monkeypatch.setattr(capabilities, "_RECORD", reviewed)
    image_id = record["evidence"]["runtime_image_id"]
    verified = capabilities.qualified_cluster(record["manifest"], observed_image_id=image_id)
    assert verified.fixture_suite_sha256 == sha256(FIXTURE.read_bytes()).hexdigest()
    assert set(verified.proof_checks) == CASES.keys()
    assert verified.input_semantics == tuple(record["profile"]["input_semantics"])
    assert verified.max_request_bytes == record["profile"]["max_request_bytes"]

    lock.write_text("0" * 64)
    with pytest.raises(capabilities.CapabilityUnqualified):
        capabilities.qualified_cluster(record["manifest"], observed_image_id=image_id)
    record["profile"]["max_allocations"] += 1
    altered = json.dumps(record).encode()
    reviewed.write_bytes(altered)
    lock.write_text(sha256(altered).hexdigest())
    with pytest.raises(capabilities.CapabilityUnqualified):
        capabilities.qualified_cluster(record["manifest"], observed_image_id=image_id)
