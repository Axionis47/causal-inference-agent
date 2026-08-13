"""Synthetic regression tests for the fixed cluster worker and registry boundary."""

import json
import subprocess
import sys
from hashlib import sha256
from math import comb
from pathlib import Path
from typing import Any

import pytest

from backend.analysis_run import capabilities, cluster_runtime


def request_for(groups: list[list[tuple[str, str]]], assigned: int) -> dict[str, Any]:
    clusters = list("ABCDEFGH"[: len(groups)])
    rows = [
        {
            "unit_key": f"{cluster}{number}",
            "cluster_id": cluster,
            "originally_assigned": index < assigned,
            "outcome": outcome,
            "placebo": placebo,
        }
        for index, (cluster, group) in enumerate(zip(clusters, groups, strict=True))
        for number, (outcome, placebo) in enumerate(group, start=1)
    ]
    return {
        "interface_revision": 1,
        "assignment": {"law": "uniform_complete_fixed_count", "clusters": clusters, "assigned_count": assigned},
        "eligible_unit_keys": [row["unit_key"] for row in rows],
        "rows": rows,
    }


def four_clusters() -> dict[str, Any]:
    request = request_for(
        [[("10", "2")], [("6", "4")] * 3, [("4", "2")] * 3, [("0", "4")]],
        assigned=2,
    )
    request["rows"].append(
        {"unit_key": "A9", "cluster_id": "A", "originally_assigned": True, "outcome": "90", "placebo": "2"}
    )
    return request


def statistic(effect: int, tail: int, allocations: int) -> dict[str, dict[str, int]]:
    return {
        "effect": {"numerator": effect, "denominator": 1},
        "p_value": {"numerator": tail, "denominator": allocations},
    }


@pytest.mark.parametrize(
    ("total", "assigned"),
    [(4, 2), (5, 2), (5, 3), (6, 2), (6, 3), (6, 4), (7, 2), (7, 3), (7, 4), (7, 5),
     (8, 2), (8, 3), (8, 4), (8, 5), (8, 6)],
)
def test_exact_tail_for_every_shape(total: int, assigned: int) -> None:
    request = request_for([[('1' if index < assigned else '0', '0')] for index in range(total)], assigned)
    result = cluster_runtime.calculate(request)
    allocations = comb(total, assigned)
    assert result["primary"] == statistic(1, 2 if assigned * 2 == total else 1, allocations)
    assert result["placebo"] == statistic(0, allocations, allocations)


def test_roster_and_equal_cluster_weights() -> None:
    request = four_clusters()
    result = cluster_runtime.calculate(request)
    membership = [["A1", "A", True], ["B1", "B", True], ["B2", "B", True], ["B3", "B", True],
                  ["C1", "C", False], ["C2", "C", False], ["C3", "C", False], ["D1", "D", False]]
    expected_membership = sha256(json.dumps(membership, separators=(",", ":")).encode()).hexdigest()
    assert result["scope"] == {
        "source_rows": 9, "eligible_rows": 8, "excluded_rows": 1, "cluster_count": 4, "assigned_count": 2,
        "eligible_membership_sha256": expected_membership,
    }
    assert result["primary"] == statistic(6, 2, 6)
    assert result["primary"]["effect"]["numerator"] != 4  # Pooling eligible people yields 4.
    assert result["placebo"] == statistic(0, 6, 6)
    request["rows"].reverse()
    request["eligible_unit_keys"].reverse()
    assert cluster_runtime.calculate(request) == result
    request["eligible_unit_keys"].append("A9")
    wrong_roster = cluster_runtime.calculate(request)
    assert wrong_roster["primary"] == statistic(26, 2, 6)
    assert wrong_roster["scope"]["eligible_membership_sha256"] != expected_membership


def test_placebo_is_reported_independently_of_primary_and_its_p_value() -> None:
    request = four_clusters()
    request["rows"][0]["placebo"] = "4"
    result = cluster_runtime.calculate(request)
    assert result["primary"] == statistic(6, 2, 6)
    assert result["placebo"] == statistic(1, 6, 6)


def test_exact_decimal_ties_and_fractional_effect() -> None:
    request = request_for([[('.1', '0'), ('.2', '0')], [('.15', '0')],
                           [('.1', '0'), ('.2', '0')], [('.15', '0')]], assigned=2)
    assert cluster_runtime.calculate(request)["primary"] == statistic(0, 6, 6)
    request["rows"][2]["outcome"] = "0.3500e0"
    effect = cluster_runtime.calculate(request)["primary"]["effect"]
    assert effect == {"numerator": 1, "denominator": 10}


@pytest.mark.parametrize(
    ("scores", "assigned", "expected"),
    [([8, 6, 4, 2, 0], 2, statistic(5, 2, 10)), ([8, 7, 6, 5, 4, 3, 2, 1], 4, statistic(4, 2, 70))],
)
def test_non_fixture_allocation_statistics(scores: list[int], assigned: int, expected: object) -> None:
    request = request_for([[(str(score), "0")] for score in scores], assigned)
    assert cluster_runtime.calculate(request)["primary"] == expected


@pytest.mark.parametrize("law", ["pair_restricted", "observational"])
def test_assignment_law_is_checked_even_when_realized_counts_match(law: str) -> None:
    request = four_clusters()
    request["assignment"]["law"] = law
    with pytest.raises(cluster_runtime.RuntimeInputError) as error:
        cluster_runtime.calculate(request)
    assert error.value.code == "unsupported_assignment_law"


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("shape", "unsupported_shape"), ("roster repeat", "duplicate_roster_key"),
        ("row repeat", "duplicate_eligible_unit"), ("absent unit", "missing_eligible_unit"),
        ("absent cluster", "missing_cluster"), ("conflicting assignment", "inconsistent_assignment"),
        ("assigned count", "assignment_count_mismatch"), ("missing response", "missing_response"),
        ("invalid number", "invalid_decimal"), ("unknown cluster", "undeclared_cluster"),
    ],
)
def test_input_failures(case: str, code: str) -> None:
    request = four_clusters()
    rows = request["rows"]
    match case:
        case "shape":
            request["assignment"]["clusters"].append("E")
            request["assignment"]["assigned_count"] = 1
        case "roster repeat":
            request["eligible_unit_keys"].append("B1")
        case "row repeat":
            rows.append(rows[1].copy())
        case "absent unit":
            rows.pop(1)
        case "absent cluster":
            rows.pop(0)
        case "conflicting assignment":
            rows[1]["originally_assigned"] = False
        case "assigned count":
            rows[-2]["originally_assigned"] = True
        case "missing response":
            rows[0].pop("placebo")
        case "invalid number":
            rows[0]["outcome"] = "NaN"
        case "unknown cluster":
            rows[-1]["cluster_id"] = "Z"
    with pytest.raises(cluster_runtime.RuntimeInputError) as error:
        cluster_runtime.calculate(request)
    assert error.value.code == code


def test_fixed_entry_point_emits_receipt_and_rejects_invalid_unicode() -> None:
    entry = [sys.executable, "-I", "-B", str(Path(cluster_runtime.__file__).resolve())]
    request = four_clusters()
    raw = json.dumps(request, indent=2).encode()
    completed = subprocess.run([*entry, "run"], input=raw, capture_output=True, check=True)
    health = json.loads(subprocess.check_output([*entry, "manifest"]))
    receipt = json.loads(completed.stdout)
    assert receipt["input_sha256"] == sha256(raw).hexdigest()
    assert receipt["operation_sha256"] == health["operation_sha256"]
    assert receipt["runtime_sha256"] == health["runtime_sha256"]
    assert receipt["primary"] == statistic(6, 2, 6)
    request["eligible_unit_keys"][0] = "\ud800"
    rejected = subprocess.run([*entry, "run"], input=json.dumps(request).encode(), capture_output=True, check=False)
    assert rejected.returncode == 2
    assert json.loads(rejected.stdout)["error"]["code"] == "invalid_input"
    assert rejected.stderr == b""


def test_arbitrary_attestation_cannot_supply_a_qualification(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    missing = tmp_path / "unreleased.json"
    monkeypatch.setattr(capabilities, "_RECORD", missing)
    image_id = "sha256:" + "a" * 64
    observed = cluster_runtime.manifest()
    with pytest.raises(capabilities.CapabilityUnqualified, match="unavailable"):
        capabilities.qualified_cluster(observed, observed_image_id=image_id)
    missing.write_text(json.dumps(observed))
    missing.with_suffix(".sha256").write_text("b" * 64)
    with pytest.raises(capabilities.CapabilityUnqualified, match="approved record"):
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
    assert verified.input_semantics == tuple(record["profile"]["input_semantics"])
    assert verified.max_request_bytes == record["profile"]["max_request_bytes"]

    record["profile"]["max_allocations"] += 1
    altered = json.dumps(record).encode()
    reviewed.write_bytes(altered)
    with pytest.raises(capabilities.CapabilityUnqualified, match="approved record"):
        capabilities.qualified_cluster(record["manifest"], observed_image_id=image_id)
    lock.write_text(sha256(altered).hexdigest())
    with pytest.raises(capabilities.CapabilityUnqualified, match="fixed operation interface"):
        capabilities.qualified_cluster(record["manifest"], observed_image_id=image_id)
