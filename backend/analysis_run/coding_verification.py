"""Verifier-owned fixture inputs and independent assertions."""

from copy import deepcopy
from math import isclose
from typing import Any, cast

from backend.analysis_run.coding_contracts import VerificationCheck
from backend.analysis_run.contracts import fingerprint


def _cluster_fixtures(roles: dict[str, str]) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    roster = []
    for cluster, scores, placebo in (("A", [10], 2), ("B", [6, 6, 6], 4), ("C", [4, 4, 4], 2), ("D", [0], 4)):
        for index, score in enumerate(scores, 1):
            key = f"{cluster}{index}"
            roster.append(key)
            rows.append({
                roles["unit"]: key, roles["cluster"]: cluster, roles["assignment"]: int(cluster in {"A", "B"}),
                roles["outcome"]: score, roles["placebo"]: placebo, roles["roster_flag"]: 1,
            })
    rows.append({
        roles["unit"]: "A90", roles["cluster"]: "A", roles["assignment"]: 1,
        roles["outcome"]: 90, roles["placebo"]: 90, roles["roster_flag"]: 0,
    })
    baseline = {"rows": rows, "roster": roster, "clusters": ["A", "B", "C", "D"]}
    substituted = deepcopy(rows)
    substituted[0][roles["roster_flag"]] = 0
    substituted[-1][roles["roster_flag"]] = 1
    duplicate = [*rows, rows[0]]
    invalid_assignment = deepcopy(rows)
    invalid_assignment[0][roles["assignment"]] = 0
    displaced_placebo = deepcopy(rows)
    displaced_placebo[0][roles["placebo"]] = 4
    return {
        "known": baseline,
        "same_count_substitution": {**baseline, "rows": substituted},
        "duplicate_key": {**baseline, "rows": duplicate},
        "changed_assignment": {**baseline, "rows": invalid_assignment},
        "nonzero_placebo": {**baseline, "rows": displaced_placebo},
    }


def _rollout_fixtures(roles: dict[str, str], periods: list[str]) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    roster: list[str] = []
    for arm, means in ((0, [8, 10, 11]), (1, [10, 12, 16])):
        for index, offset in enumerate((-3, -2, -1, 1, 2, 3)):
            key = f"{arm}-{index}"
            roster.append(key)
            for period_index, (period, mean) in enumerate(zip(periods, means, strict=True)):
                rows.append({
                    roles["unit"]: key, roles["period"]: period, roles["assignment"]: arm,
                    roles["outcome"]: mean + offset * (1 if period_index == 1 else 2),
                })
    baseline = {"rows": rows, "roster": roster}
    switched = deepcopy(rows)
    switched[0][roles["assignment"]] = 1
    displaced_placebo = deepcopy(rows)
    for row in displaced_placebo:
        if row[roles["assignment"]] == 1 and row[roles["period"]] == periods[0]:
            row[roles["outcome"]] = cast(int, row[roles["outcome"]]) - 10
    return {
        "known": baseline,
        "missing_cell": {**baseline, "rows": rows[1:]},
        "duplicate_key": {**baseline, "rows": [*rows, rows[0]]},
        "changed_assignment": {**baseline, "rows": switched},
        "nonzero_placebo": {**baseline, "rows": displaced_placebo},
    }


def fixtures(dispatch: dict[str, object]) -> dict[str, object]:
    roles = cast(dict[str, str], dispatch["columns"])
    if dispatch["operation"] == "cluster_fisher":
        return _cluster_fixtures(roles)
    return _rollout_fixtures(roles, cast(list[str], dispatch["periods"]))


def _check(name: str, passed: bool, detail: str) -> VerificationCheck:
    return VerificationCheck(name=name, passed=bool(passed), detail=detail)


def _approx(actual: object, expected: float) -> bool:
    return type(actual) in {int, float} and isclose(cast(float, actual), expected, rel_tol=1e-8, abs_tol=1e-10)


def _ratio(actual: object, numerator: int, denominator: int) -> bool:
    return actual == {"numerator": numerator, "denominator": denominator}


def assess(operation: object, cases: dict[str, Any]) -> list[VerificationCheck]:
    known = cases["known"]["calculation"] or {}
    alternate = cases["nonzero_placebo"]["calculation"] or {}
    primary = known.get("primary", {})
    placebo = known.get("placebo", {})
    alternate_placebo = alternate.get("placebo", {})
    checks = [
        _check("duplicate_observations_rejected", cases["duplicate_key"]["outcome"] == "rejected",
               "The verifier supplied a duplicate primary observation key."),
        _check("changed_assignment_rejected", cases["changed_assignment"]["outcome"] == "rejected",
               "The verifier altered original assignment within a pinned group."),
    ]
    if operation == "cluster_fisher":
        membership = [
            [f"{cluster}{index}", cluster, cluster in {"A", "B"}]
            for cluster, count in (("A", 1), ("B", 3), ("C", 3), ("D", 1)) for index in range(1, count + 1)
        ]
        return [
            _check("exact_eligible_roster", known.get("unit_count") == 8
                   and known.get("eligible_membership_sha256") == fingerprint(membership)
                   and cases["same_count_substitution"]["outcome"] == "rejected",
                   "Verified the eight exact units and rejected a same-count substitution."),
            _check("known_cluster_effect_and_fisher_inference", _ratio(primary.get("effect"), 6, 1)
                   and _ratio(primary.get("p_value"), 2, 6),
                   "The synthetic equal-cluster effect is +6 with an inclusive exact Fisher p-value of 1/3."),
            _check("required_pre_assignment_placebo", _ratio(placebo.get("effect"), 0, 1)
                   and _ratio(placebo.get("p_value"), 6, 6) and _ratio(alternate_placebo.get("effect"), 1, 1),
                   "The synthetic placebo is 0 and changes to +1 on a perturbed pre-assignment outcome."),
            *checks,
        ]
    return [
        _check("exact_worker_month_cohort", known.get("unit_count") == 12
               and known.get("membership") == [[f"{arm}-{index}", arm] for arm in (0, 1) for index in range(6)]
               and cases["missing_cell"]["outcome"] == "rejected",
               "Verified all twelve workers with three observations each and rejected an incomplete cell."),
        _check("known_worker_effect_and_hc2_inference", _approx(primary.get("effect"), 3)
               and _approx(primary.get("variance"), 28 / 15)
               and _approx(primary.get("lower"), 3 - 1.959963984540054 * (28 / 15) ** 0.5)
               and _approx(primary.get("upper"), 3 + 1.959963984540054 * (28 / 15) ** 0.5),
               "The synthetic estimate is +3 with HC2 variance 28/15 and a two-sided 95% normal interval."),
        _check("required_pre_assignment_placebo", _approx(placebo.get("effect"), 0)
               and _approx(placebo.get("variance"), 28 / 15) and _approx(placebo.get("p_value"), 1)
               and _approx(alternate_placebo.get("effect"), 10),
               "The synthetic placebo is 0 under HC2 and detects a +10 perturbation in pre-period outcomes."),
        *checks,
    ]
