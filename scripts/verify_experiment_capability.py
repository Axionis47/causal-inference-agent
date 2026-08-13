"""Independently check known answers against the fixed entry point of a Docker image."""

import argparse
import copy
import hashlib
import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/experiment-qualification/known-answers.json"
LAW = "uniform_complete_fixed_count"


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rational(values: list[int]) -> dict[str, int]:
    numerator, denominator = values
    return {"numerator": numerator, "denominator": denominator}


@dataclass(frozen=True)
class Case:
    id: str
    request: dict[str, Any]
    expected: dict[str, Any] | str


def request(clusters: list[str], treated: list[str], rows: list[list[str]]) -> dict[str, Any]:
    return {
        "interface_revision": 1,
        "assignment": {"law": LAW, "clusters": clusters, "assigned_count": len(treated)},
        "eligible_unit_keys": [key for key, _, _, _ in rows],
        "rows": [
            {"unit_key": key, "cluster_id": cluster, "originally_assigned": cluster in treated,
             "outcome": outcome, "placebo": placebo}
            for key, cluster, outcome, placebo in rows
        ],
    }


def expected_success(body: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    keys = set(body["eligible_unit_keys"])
    membership = sorted(
        [row["unit_key"], row["cluster_id"], row["originally_assigned"]]
        for row in body["rows"] if row["unit_key"] in keys
    )
    return {
        "scope": {
            "source_rows": len(body["rows"]),
            "eligible_rows": len(keys),
            "excluded_rows": len(body["rows"]) - len(keys),
            "cluster_count": len(body["assignment"]["clusters"]),
            "assigned_count": body["assignment"]["assigned_count"],
            "eligible_membership_sha256": sha(canonical(membership)),
        },
        "primary": {"effect": rational(answer["primary_estimate"]), "p_value": rational(answer["primary_tail"])},
        "placebo": {"effect": rational(answer["placebo_estimate"]), "p_value": rational(answer["placebo_tail"])},
    }


def one_row(id: str, assigned_count: int, outcomes: list[str], estimate: list[int], tail: list[int]) -> Case:
    clusters = [f"C{index + 1}" for index in range(len(outcomes))]
    body = request(clusters, clusters[:assigned_count], [
        [f"u{index + 1}", cluster, outcome, "0"]
        for index, (cluster, outcome) in enumerate(zip(clusters, outcomes, strict=True))
    ])
    answer = {
        "primary_estimate": estimate,
        "primary_tail": tail,
        "placebo_estimate": [0, 1],
        "placebo_tail": [tail[1], tail[1]],
    }
    return Case(id, body, expected_success(body, answer))


def rejection(id: str, body: dict[str, Any], code: str) -> Case:
    return Case(id, body, code)


def build_suite(fixture: dict[str, Any]) -> list[Case]:
    suite = [
        one_row(f"shape-{n}-{t}", t, ["1"] * t + ["0"] * (n - t), [1, 1], [tail, allocations])
        for n, t, allocations, tail in fixture["shapes"]
    ]
    suite.extend(one_row(**witness) for witness in fixture["one_row_per_cluster"])
    four = fixture["four_cluster"]
    decimal = fixture["decimal_aggregation_tie"]
    decimal_body = request(four["cluster_ids"], four["assigned"], decimal["rows"])
    suite.append(Case("exact-decimal-aggregation", decimal_body, expected_success(decimal_body, decimal["expected"])))
    rows = four["eligible_rows"]
    base = request(four["cluster_ids"], four["assigned"], rows)
    [excluded] = request(four["cluster_ids"], four["assigned"], [four["excluded_row"]])["rows"]
    base["rows"].append(excluded)
    expected = four["expected"]
    traps = four["traps"]
    assigned, control = (
        [Fraction(row[2]) for row in rows if (row[1] in four["assigned"]) == treated]
        for treated in (True, False)
    )
    people = sum(assigned, Fraction()) / len(assigned) - sum(control, Fraction()) / len(control)
    require(people == Fraction(*traps["person_weighted_estimate"]), "wrong-weight fixture is inconsistent")
    suite.append(Case("four-cluster-pinned-roster", base, expected_success(base, expected)))

    wrong_roster = {**base, "eligible_unit_keys": [*base["eligible_unit_keys"], excluded["unit_key"]]}
    wrong_answer = {
        "primary_estimate": traps["excluded_row_admitted_estimate"],
        "primary_tail": traps["excluded_row_admitted_tail"],
        "placebo_estimate": traps["excluded_row_admitted_placebo_estimate"],
        "placebo_tail": traps["excluded_row_admitted_placebo_tail"],
    }
    suite.append(Case("wrong-roster-witness", wrong_roster, expected_success(wrong_roster, wrong_answer)))

    adverse = copy.deepcopy(base)
    adverse["rows"][0]["placebo"] = traps["adverse_placebo_a1"]
    adverse_expected = {**expected, "placebo_estimate": traps["adverse_placebo_estimate"],
                        "placebo_tail": traps["adverse_placebo_tail"]}
    suite.append(Case("adverse-placebo", adverse, expected_success(adverse, adverse_expected)))

    for law in ("pair_restricted", "observational"):
        body = {**base, "assignment": {**base["assignment"], "law": law}}
        suite.append(rejection(law, body, "unsupported_assignment_law"))
    for n, t in ((3, 1), (9, 4), (8, 1)):
        body = one_row(f"invalid-{n}-{t}", t, ["1"] * n, [0, 1], [1, 1]).request
        suite.append(rejection(f"unsupported-shape-{n}-{t}", body, "unsupported_shape"))

    suite.extend([
        rejection("duplicate-eligible-row", {**base, "rows": [*base["rows"], base["rows"][0]]},
                  "duplicate_eligible_unit"),
        rejection("duplicate-eligibility-key",
                  {**base, "eligible_unit_keys": [*base["eligible_unit_keys"], "a1"]}, "duplicate_roster_key"),
        rejection("missing-eligible-unit-in-nonempty-cluster",
                  {**base, "rows": [row for row in base["rows"] if row["unit_key"] != "b1"]}, "missing_eligible_unit"),
        rejection("missing-cluster", {**base, "eligible_unit_keys": [key for key in base["eligible_unit_keys"]
                                                                    if key != "d1"]}, "missing_cluster"),
        rejection("assigned-count-mismatch", {
            **base,
            "rows": [{**row, "originally_assigned": False} if row["cluster_id"] == "B" else row
                     for row in base["rows"]],
        }, "assignment_count_mismatch"),
    ])
    utf8_roster = copy.deepcopy(base)
    utf8_roster["eligible_unit_keys"][0] = "café"
    utf8_roster["rows"][0]["unit_key"] = "café"
    suite.append(Case("unicode-eligible-key", utf8_roster, expected_success(utf8_roster, expected)))
    bad_key = {**base, "eligible_unit_keys": ["\ud800", *base["eligible_unit_keys"][1:]]}
    suite.append(rejection("invalid-unicode-key", bad_key, "invalid_input"))
    for id, key, field, value, error in (
        ("contradictory-assignment", "b1", "originally_assigned", False, "inconsistent_assignment"),
        ("undeclared-cluster", "a1", "cluster_id", "outside", "undeclared_cluster"),
        ("missing-placebo-value", "a1", "placebo", None, "missing_response"),
        ("nonfinite-outcome", "a1", "outcome", "NaN", "invalid_decimal"),
        ("nonfinite-placebo", "a1", "placebo", "Infinity", "invalid_decimal"),
    ):
        body = copy.deepcopy(base)
        row = next(row for row in body["rows"] if row["unit_key"] == key)
        if value is None:
            del row[field]
        else:
            row[field] = value
        suite.append(rejection(id, body, error))
    return suite


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify(image: str) -> dict[str, Any]:
    identity = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image], text=True, timeout=30,
    ).strip()
    command = [
        "docker", "run", "--rm", "-i", "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--pids-limit=32", "--memory=256m", "--cpus=1", identity,
    ]
    manifest_run = subprocess.run([*command, "manifest"], check=True, capture_output=True, timeout=30)
    manifest = json.loads(manifest_run.stdout)
    require(manifest["capability_id"] == "cluster.uniform_fixed_count", "unexpected capability ID")
    require(manifest["interface_revision"] == 1, "unexpected runtime interface")
    require(manifest["runtime_sha256"] == sha(canonical(manifest["runtime"])), "runtime manifest hash mismatch")
    require(manifest["operation_sha256"] == sha((ROOT / "backend/analysis_run/cluster_runtime.py").read_bytes()),
            "container operation differs from the reviewed implementation")

    fixture_bytes = FIXTURE.read_bytes()
    fixtures = json.loads(fixture_bytes)
    shapes = {f"shape-{n}-{t}": [n, t] for n, t, _, _ in fixtures["shapes"]}
    evidence = []
    for case in build_suite(fixtures):
        wire = json.dumps(case.request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        invocation = subprocess.run([*command, "run"], input=wire, capture_output=True, timeout=30)
        if invocation.returncode not in (0, 2):
            raise ValueError(f"{case.id}: unexpected container exit {invocation.returncode}: {invocation.stderr[:400]!r}")
        result = json.loads(invocation.stdout)
        if isinstance(case.expected, str):
            require(invocation.returncode == 2 and set(result) == {"error"}
                    and result["error"]["code"] == case.expected, f"{case.id}: wrong rejection: {result}")
            expected = {"error_code": case.expected}
            actual = {"error_code": result["error"]["code"]}
        else:
            require(invocation.returncode == 0, f"{case.id}: unexpected rejection: {result}")
            require(result["input_sha256"] == sha(wire), f"{case.id}: dispatch fingerprint mismatch")
            require(result["receipt_type"] == "experiment.cluster_uniform_fixed_count.v1",
                    f"{case.id}: unexpected receipt type")
            for key in ("operation_sha256", "runtime_sha256"):
                require(result[key] == manifest[key], f"{case.id}: receipt identity mismatch")
            expected = case.expected
            actual = {key: result[key] for key in expected}
            require(actual == expected, f"{case.id}: expected {expected}, got {actual}")
        evidence.append({
            "case_id": case.id, "input_sha256": sha(wire), "output_sha256": sha(invocation.stdout),
            "expected": expected, "actual": actual,
            **({"shape": shapes[case.id]} if case.id in shapes else {}),
        })
    return {
        "manifest": manifest,
        "evidence": {
            "runtime_image_id": identity,
            "fixture_suite_sha256": sha(fixture_bytes),
            "verifier_sha256": sha(Path(__file__).read_bytes()),
            "checks": evidence,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Local fixed-operation Docker image")
    parser.add_argument("--report", type=Path, help="Write the review evidence JSON to this path")
    args = parser.parse_args()
    result = verify(args.image)
    if args.report is not None:
        args.report.write_bytes(canonical(result) + b"\n")
    evidence = result["evidence"]
    print(f"Verified {len(evidence['checks'])} synthetic cases in {evidence['runtime_image_id']}.")


if __name__ == "__main__":
    main()
