"""Platform-owned numerical entry point for verified synthetic dispatch inputs."""

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


class RejectedInput(ValueError):
    pass


def _exact_set(keys, expected):
    if len(keys) != len(set(keys)) or set(keys) != set(expected):
        raise RejectedInput("The realized cohort does not match the pinned roster.")


def _number(raw):
    number = float(raw)
    if not math.isfinite(number):
        raise RejectedInput("An eligible outcome is missing or nonfinite.")
    return number


def eligible_cluster_rows(rows, roles, roster):
    flags = [row[roles["roster_flag"]] for row in rows]
    if any(type(flag) is not int or flag not in {0, 1} for flag in flags):
        raise RejectedInput("The eligible roster flag must be binary.")
    selected = [row for row, flag in zip(rows, flags, strict=True) if flag == 1]
    _exact_set([row[roles["unit"]] for row in selected], roster)
    return selected


def fit_ols(y, assigned, *, intercept, covariance, use_t, confidence):
    import numpy as np
    import statsmodels.api as sm

    if not intercept or covariance != "HC2" or use_t or confidence != "0.95":
        raise RejectedInput("The pinned worker-change inference contract requires an intercept and normal HC2 intervals.")
    fitted = sm.OLS(y, sm.add_constant(np.asarray(assigned, dtype=float), has_constant="add")).fit(
        cov_type=covariance, use_t=use_t,
    )
    interval = fitted.conf_int(alpha=1 - float(confidence))[1]
    return {
        "effect": float(fitted.params[1]), "variance": float(fitted.cov_params()[1, 1]),
        "lower": float(interval[0]), "upper": float(interval[1]), "p_value": float(fitted.pvalues[1]),
    }


def cluster_fisher(spec, fixture):
    # Imported from the fixed platform bundle in the isolated child.
    from cluster_runtime import RuntimeInputError, calculate

    roles = spec["columns"]
    rows = fixture["rows"]
    roster = fixture["roster"]
    if len(fixture["clusters"]) != spec["cluster_count"]:
        raise RejectedInput("The assignment roster has a different number of clusters.")
    selected = eligible_cluster_rows(rows, roles, roster)
    if any(type(row[roles["assignment"]]) is not int or row[roles["assignment"]] not in {0, 1} for row in selected):
        raise RejectedInput("The assignment flag must be binary.")
    projected = [{
        "unit_key": row[roles["unit"]], "cluster_id": row[roles["cluster"]],
        "originally_assigned": row[roles["assignment"]] == 1,
        "outcome": str(row[roles["outcome"]]), "placebo": str(row[roles["placebo"]]),
    } for row in selected]
    try:
        result = calculate({
            "interface_revision": 1,
            "assignment": {
                "law": spec["law"], "clusters": fixture["clusters"], "assigned_count": spec["assigned_count"],
            },
            "eligible_unit_keys": roster,
            "rows": projected,
        })
    except RuntimeInputError as exc:
        raise RejectedInput(str(exc)) from exc
    return {
        "primary": result["primary"], "placebo": result["placebo"],
        "eligible_membership_sha256": result["scope"]["eligible_membership_sha256"],
        "unit_count": len(selected), "cohort_unique": True,
        "cohort": sorted(selected, key=lambda row: row[roles["unit"]]),
    }


def worker_rollout(spec, fixture):
    roles = spec["columns"]
    cells = defaultdict(dict)
    assignments = {}
    periods = spec["periods"]
    for row in fixture["rows"]:
        key, month, group = row[roles["unit"]], row[roles["period"]], row[roles["assignment"]]
        if month not in periods or month in cells[key]:
            raise RejectedInput("The worker-month key is duplicated or the period is undeclared.")
        if type(group) is not int or group not in {0, 1} or assignments.setdefault(key, group) != group:
            raise RejectedInput("Worker eligibility is invalid or varied across periods.")
        cells[key][month] = _number(row[roles["outcome"]])
    _exact_set(list(cells), fixture["roster"])
    if any(set(values) != set(periods) for values in cells.values()):
        raise RejectedInput("A required worker-month observation is absent.")
    if min(list(assignments.values()).count(arm) for arm in (0, 1)) < 2:
        raise RejectedInput("Both cohort arms must be represented by at least two workers.")
    keys = sorted(cells)
    earlier, baseline, current = periods
    group = [assignments[key] for key in keys]
    primary = [cells[key][current] - cells[key][baseline] for key in keys]
    placebo = [cells[key][baseline] - cells[key][earlier] for key in keys]
    return {
        "primary": fit_ols(primary, group, **spec["inference"]),
        "placebo": fit_ols(placebo, group, **spec["placebo_inference"]),
        "unit_count": len(keys),
        "pivot": [[key, *(cells[key][period] for period in periods), assignments[key]] for key in keys],
        "changes": [[key, first, second, arm] for key, first, second, arm in zip(keys, primary, placebo, group, strict=True)],
        "membership": [[key, assignments[key]] for key in keys],
    }


def check_receipt(check, state):
    outcome = check["passed"] if state == "passed" else (
        check["adverse_outcome"] if state == "adverse" else None
    )
    return {
        "step": check["step"], "required": check["required"], "status": state,
        "outcome": outcome, "consequence": None if outcome is not None else check[state],
    }


def check_state(check, calculation):
    if check["rule"] == "roster_unique":
        return "passed" if calculation is not None else "failure"
    if calculation is None:
        return "missing"
    if check["rule"] == "placebo_zero_imbalance":
        if calculation["placebo"]["effect"]["numerator"] == 0:
            return "passed"
        return "adverse" if check["adverse_outcome"] else "failure"
    p_value = calculation["placebo"]["p_value"]
    if isinstance(p_value, dict):
        p_value = p_value["numerator"] / p_value["denominator"]
    if not math.isfinite(p_value):
        return "inconclusive"
    return "passed" if check["rule"] == "placebo_completed" or p_value >= check["alpha"] else "failure"


def channel_value(calculation, channel):
    root, _, field = channel.partition(".")
    return calculation[root][field] if field else calculation[root]


def execute(dispatch, fixture):
    calculators = {"cluster_fisher": cluster_fisher, "worker_rollout": worker_rollout}
    wiring = dispatch["wiring"]
    try:
        calculation = calculators[dispatch["operation"]](dispatch, fixture)
    except (RejectedInput, KeyError, TypeError, ValueError):
        calculation = None
    checks = {
        identity: check_receipt(check, check_state(check, calculation))
        for identity, check in wiring["checks"].items()
    }
    if calculation is None:
        return {"outcome": "rejected", "calculation": None, "outputs": {}, "results": {}, "checks": checks}
    outputs = {
        identity: channel_value(calculation, channel)
        for identity, channel in wiring["outputs"].items()
    }
    results = {
        identity: {**binding, "value": outputs[binding["output"]]}
        for identity, binding in wiring["results"].items()
    }
    return {
        "outcome": "calculated", "calculation": calculation,
        "outputs": outputs, "results": results, "checks": checks,
    }


def main():
    import hashlib
    import os
    import sys

    bundle = Path(os.environ["INPUTS_DIR"])
    sys.path.insert(0, str(bundle))  # Fixed, platform-owned cluster module only.
    raw = (bundle / "synthetic-request.json").read_bytes()
    request = json.loads(raw)
    if request["interface_revision"] != 1 or request["scope"] not in {"synthetic", "live_cluster"}:
        raise RejectedInput("The dispatcher does not recognize this verified interface.")
    dispatch_bytes = json.dumps(
        request["dispatch"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()
    checksum = hashlib.sha256(dispatch_bytes).hexdigest()
    if checksum != request["dispatch_sha256"]:
        raise ValueError("The dispatched bytes differ from the admitted typed dispatch.")
    if (
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != request["dispatch"]["dispatcher_sha256"]
        or hashlib.sha256((bundle / "cluster_runtime.py").read_bytes()).hexdigest()
        != request["dispatch"]["cluster_implementation_sha256"]
    ):
        raise ValueError("The trusted executable bundle differs from the verified dispatch.")
    if request["scope"] == "live_cluster":
        if request["dispatch"]["operation"] != "cluster_fisher":
            raise RejectedInput("The private runner has no live binding for this operation.")
        result = execute(request["dispatch"], request["projection"])
        calculation = result["calculation"]
        summary = {
            key: calculation[key] for key in ("primary", "placebo", "eligible_membership_sha256", "unit_count")
        } if calculation is not None else None
        Path("live-result.json").write_text(json.dumps({
            "calculation": summary, "checks": result["checks"], "source_rows": request["source_rows"],
            "dispatch_sha256": checksum, "request_sha256": hashlib.sha256(raw).hexdigest(),
        }, allow_nan=False))
        return
    response: dict[str, Any] = {
        "cases": {name: execute(request["dispatch"], fixture) for name, fixture in request["fixtures"].items()},
        "dispatch_sha256": checksum, "request_sha256": hashlib.sha256(raw).hexdigest(),
        "check_consequences": {
            identity: {state: check_receipt(check, state) for state in ("failure", "missing", "inconclusive")}
            for identity, check in request["dispatch"]["wiring"]["checks"].items()
        },
    }
    Path("verification.json").write_text(json.dumps(response, allow_nan=False))


if __name__ == "__main__":
    main()
