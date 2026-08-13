"""Derive and independently check a bounded dispatch against exact sealed science."""

import json
import re
from calendar import month_name
from collections import Counter
from typing import cast

from backend.analysis_run.coding_contracts import CodingPlan, CodingProposal, CodingStep, Operation
from backend.analysis_run.coding_wiring import UnsupportedWiring, bind_wiring
from backend.analysis_run.policy import AnalysisStep, ParameterValue, ScientificPolicy


class CodingRejected(ValueError):
    """A specific policy requirement cannot be verified by this synthetic slice."""


OPERATIONS: dict[str, Operation] = {
    "data.filter_and_select": "select_eligible",
    "data.filter_eligible": "select_eligible",
    "data_integrity.unique_complete_observation_keys": "check_unique_complete_keys",
    "data_check.unique_observation_keys": "check_unique_complete_keys",
    "data_check.unique_complete_observation_keys": "check_unique_complete_keys",
    "cluster.uniform_fixed_count": "cluster_fisher",
    "data.reshape_wide": "pivot_periods",
    "data.pivot_time_series": "pivot_periods",
    "data.calculate_differences": "calculate_changes",
    "regression.linear_model": "fit_ols",
}


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise CodingRejected(detail)


def _parameters(step: AnalysisStep) -> dict[str, ParameterValue]:
    parameters = {item.name: item.value for item in step.method.parameters}
    _require(len(parameters) == len(step.method.parameters), f"Step {step.id} repeats a method parameter.")
    return parameters


def _role(roles: dict[str, str], name: str, columns: dict[str, str]) -> str:
    value = roles.get(name)
    if value is None or value not in columns:
        raise CodingRejected(f"The {name} role must resolve to a declared stable column.")
    return columns[value]


def materialize(policy: ScientificPolicy, proposal: CodingProposal) -> CodingPlan:
    operations = {item.step_id: item.operation for item in proposal.operations}
    _require(
        len(operations) == len(proposal.operations) and operations.keys() == {step.id for step in policy.steps},
        "Coding must supply one typed operation for every exact policy step.",
    )
    return CodingPlan(
        schema_version=1,
        bindings=policy.data.bindings,
        steps=[
            CodingStep(
                id=step.id, operation=operations[step.id], inputs=step.inputs, outputs=step.outputs,
                parameters=step.method.parameters, depends_on=step.depends_on,
            )
            for step in policy.steps
        ],
        checks=policy.checks,
        results=policy.results,
    )


def _check_wiring(policy: ScientificPolicy, candidate: CodingPlan) -> None:
    _require(
        candidate.bindings == policy.data.bindings
        and candidate.checks == policy.checks
        and candidate.results == policy.results
        and len(candidate.steps) == len(policy.steps),
        "The candidate changed a data binding, mandatory check, or result binding from the policy.",
    )
    for step, compiled in zip(policy.steps, candidate.steps, strict=True):
        operation = OPERATIONS.get(step.method.id)
        if operation is None or step.method.version != 1:
            raise CodingRejected(f"No typed dispatcher binding for {step.id} ({step.method.id} v{step.method.version}).")
        _require(
            (compiled.id, compiled.operation, compiled.inputs, compiled.outputs, compiled.parameters, compiled.depends_on)
            == (step.id, operation, step.inputs, step.outputs, step.method.parameters, step.depends_on),
            f"Step {step.id} differs from its declared inputs, outputs, method, or dependencies.",
        )
    _require(
        len(policy.effects) == 1 and len(policy.data.source_views) == 1 and not policy.data.joins,
        "The synthetic dispatcher requires one effect on a single source with no join.",
    )
    _require(
        all(not result.dimensions and result.coverage in {"none", "scalar"} for result in policy.results),
        "The synthetic dispatcher cannot verify these indexed or joint result bindings.",
    )
    _require(
        all(check.requirement in {"unique_complete_observation_keys", "unique_observation_keys", "pre_assignment_placebo"}
            for check in policy.checks),
        "The policy requests a check outside the available synthetic verification profiles.",
    )


def _predicate_binding(reference: str, bindings: dict[str, str], column_names: dict[str, str]) -> str:
    matches = {key for key, column in bindings.items() if key == reference or column_names.get(column) == reference}
    _require(len(matches) == 1, "The roster predicate must name one unambiguous declared binding or reviewed header.")
    return matches.pop()


def _cluster(
    policy: ScientificPolicy, plan: CodingPlan, primary: AnalysisStep, column_names: dict[str, str],
) -> dict[str, object]:
    effect = policy.effects[0]
    params = _parameters(primary)
    dimensions = (params.get("cluster_count"), params.get("assigned_count"))
    _require(
        all(type(value) is int for value in dimensions) and dimensions == (4, 2)
        and params.get("assignment_law") == "uniform_complete_fixed_count"
        and params.get("weighting") == "equal_cluster"
        and params.get("inference") == "fisher_two_sided_sharp_null_inclusive"
        and effect.weighting == "equal_cluster",
        "The cluster profile requires equal cluster weighting and two-sided inclusive fixed-count Fisher inference.",
    )
    _require(
        set(params) == {"cluster_count", "assigned_count", "assignment_law", "weighting", "inference"}
        and policy.data.grain == "precomputed_eligible_unit",
        "The cluster profile contains an unsupported parameter or observation grain.",
    )
    _require(
        Counter(step.operation for step in plan.steps)["cluster_fisher"] == 1
        and all(step.operation in {"select_eligible", "check_unique_complete_keys", "cluster_fisher"}
                for step in plan.steps),
        "The cluster plan contains operations outside the verified cohort and inference workflow.",
    )
    columns = {item.id: item.column_id for item in policy.data.bindings}
    roles = {item.name: item.reference for item in primary.inputs}
    _require(
        len(policy.data.unit_keys) == 1 and roles.get("eligible_unit") == policy.data.unit_keys[0],
        "The cluster inference must use the exact pinned eligible-unit key.",
    )
    _require(
        set(roles) == {"eligible_unit", "cluster", "original_assignment", "outcome", "placebo"},
        "The cluster step must declare eligible-unit, cluster, original assignment, outcome, and placebo inputs.",
    )
    predicate = re.fullmatch(r"([a-z][a-z0-9_.-]{0,79})\s*(?:=|==)\s*1\.?", policy.data.eligible_records.strip())
    _require(predicate is not None, "The cluster roster filter must be an exact declared eligibility binding equal to 1.")
    assert predicate is not None
    predicate_binding = _predicate_binding(predicate.group(1), columns, column_names)
    _require(
        any(check.required and check.requirement == "pre_assignment_placebo" and check.step_id == primary.id
            for check in policy.checks),
        "The cluster plan must bind its mandatory pre-assignment placebo.",
    )
    bindings = {
        "unit": _role(roles, "eligible_unit", columns),
        "cluster": _role(roles, "cluster", columns),
        "assignment": _role(roles, "original_assignment", columns),
        "outcome": _role(roles, "outcome", columns),
        "placebo": _role(roles, "placebo", columns),
        "roster_flag": _role({"roster_flag": predicate_binding}, "roster_flag", columns),
    }
    _require(len(set(bindings.values())) == len(bindings), "The cluster profile requires six distinct stable bindings.")
    _require(
        all(step.id in primary.depends_on and not step.depends_on
            and all(item.reference in columns for item in step.inputs)
            for step in policy.steps if step.id != primary.id),
        "The cluster cohort checks must precede the primary step and consume the pinned source columns.",
    )
    for step in policy.steps:
        if step.id == primary.id:
            continue
        step_bindings = [item.reference for item in step.inputs]
        if step.purpose == "data_check":
            _require(
                step_bindings == policy.data.unit_keys and not step.method.parameters,
                f"Check step {step.id} must use the exact eligible-unit key without additional settings.",
            )
        else:
            _require(
                step.purpose == "transformation" and predicate_binding in step_bindings
                and _parameters(step) == {"eligibility_binding": predicate_binding, "eligible_value": 1},
                f"Filter step {step.id} must select the exact declared eligibility binding equal to 1.",
            )
    return {
        "operation": "cluster_fisher", "columns": bindings, "law": params["assignment_law"],
        "cluster_count": dimensions[0], "assigned_count": dimensions[1],
    }


def _inference(step: AnalysisStep, assignment: str, dependent: str) -> dict[str, object]:
    params = _parameters(step)
    _require(
        params.get("dependent_variable") == dependent and params.get("independent_variable") == assignment
        and params.get("include_intercept") is True and params.get("weighting") == "equal_worker"
        and str(params.get("standard_error_rule")).lower() == "hc2"
        and params.get("reference_distribution") == "normal" and params.get("confidence_level") == "0.95"
        and params.get("tails") == "two_sided",
        f"Step {step.id} must preserve its declared worker changes, admission, intercept, HC2 and two-sided normal interval.",
    )
    _require(
        set(params) == {"dependent_variable", "independent_variable", "include_intercept", "weighting",
                        "standard_error_rule", "reference_distribution", "confidence_level", "tails"},
        f"Step {step.id} adds a regression setting outside the verified profile.",
    )
    return {
        "intercept": params["include_intercept"], "covariance": str(params["standard_error_rule"]).upper(),
        "use_t": params["reference_distribution"] != "normal", "confidence": params["confidence_level"],
    }


def _periods(raw: object) -> list[str]:
    # Older sealed policies store these labels as a JSON string. Their saved
    # representation remains authoritative, and new policies can use an array.
    try:
        periods = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError as exc:
        raise CodingRejected("The worker periods must be a typed ordered list of three distinct months.") from exc
    if not isinstance(periods, list) or len(periods) != 3 or any(
        not isinstance(period, str) or not re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", period) for period in periods
    ):
        raise CodingRejected("The worker periods must be a typed ordered list of three distinct months.")
    periods = cast(list[str], periods)
    _require(periods == sorted(set(periods)), "Worker observation months must be distinct and ordered.")
    return periods


def _rollout(policy: ScientificPolicy, plan: CodingPlan, primary: AnalysisStep) -> dict[str, object]:
    _require(
        Counter(step.operation for step in plan.steps) == {"pivot_periods": 1, "calculate_changes": 1, "fit_ols": 2}
        and policy.effects[0].weighting == "equal_worker",
        "The worker profile needs a checked pivot, declared changes, primary and placebo fits, and equal worker weights.",
    )
    pivot, changes, primary_step, placebo = policy.steps
    _require(
        pivot.method.id == "data.reshape_wide" and changes.method.id == "data.calculate_differences"
        and primary_step.id == primary.id and placebo.purpose == "diagnostic"
        and not pivot.depends_on and changes.depends_on == [pivot.id]
        and primary.depends_on == [changes.id] and placebo.depends_on == [changes.id],
        "The worker plan must use the exact pivot-to-changes lineage for both regressions.",
    )
    _require(
        len(pivot.outputs) == len(changes.outputs) == 1
        and pivot.outputs[0].shape == changes.outputs[0].shape == "data"
        and [item.reference for item in changes.inputs] == [pivot.outputs[0].id]
        and all([item.reference for item in step.inputs] == [changes.outputs[0].id] for step in (primary, placebo)),
        "The worker regressions must consume the declared result of the changes step.",
    )
    settings = _parameters(pivot)
    _require(
        set(settings) == {"id_vars", "time_var", "value_var", "fixed_vars", "time_values_to_columns",
                          "output_column_prefix"},
        "The worker pivot does not match the supported typed reshape contract.",
    )
    roles = {name: str(settings[parameter]) for name, parameter in (
        ("unit", "id_vars"), ("period", "time_var"), ("outcome", "value_var"), ("assignment", "fixed_vars"),
    )}
    columns = {binding.id: binding.column_id for binding in policy.data.bindings}
    bindings = {name: _role(roles, name, columns) for name in roles}
    _require(
        set(policy.data.unit_keys) == {roles["unit"], roles["period"]}
        and len(set(bindings.values())) == 4
        and {item.reference for item in pivot.inputs} == set(roles.values()),
        "The worker cohort requires the exact composite worker-month key and distinct outcome and assignment bindings.",
    )
    periods = _periods(settings["time_values_to_columns"])
    years = {period[:4] for period in periods}
    months = [month_name[int(period[5:])] for period in periods]
    roster_description = (
        f"All worker-month rows for {months[0]}, {months[1]}, and {months[2]} "
        f"{periods[-1][:4]} for the pinned pre-policy roster of eligible and comparison workers."
    )
    _require(
        policy.data.grain in {"worker-month", "worker_month"}
        and (policy.data.eligible_records == "pinned_worker_roster_for_declared_periods"
             or (len(years) == 1 and policy.data.eligible_records.casefold() == roster_description.casefold())),
        "The worker roster must include the complete declared periods for the pinned pre-policy cohort.",
    )
    change = _parameters(changes)
    prefix = settings["output_column_prefix"]
    earlier, baseline, current = (f"{prefix}{period}" for period in periods)
    _require(
        set(change) == {"post_period_column", "pre_period_column", "pre_pre_period_column",
                        "output_column_post_pre", "output_column_pre_pre"}
        and change.get("post_period_column") == current and change.get("pre_period_column") == baseline
        and change.get("pre_pre_period_column") == earlier
        and change.get("output_column_post_pre") != change.get("output_column_pre_pre"),
        "The worker plan changed the pinned primary or placebo observation periods.",
    )
    _require(
        {("unique_complete_observation_keys", pivot.id), ("pre_assignment_placebo", placebo.id)}
        <= {(check.requirement, check.step_id) for check in policy.checks if check.required},
        "The worker plan must require complete unique worker-month observations and the pre-period placebo.",
    )
    return {
        "operation": "worker_rollout", "columns": bindings, "periods": periods,
        "inference": _inference(primary, roles["assignment"], str(change["output_column_post_pre"])),
        "placebo_inference": _inference(placebo, roles["assignment"], str(change["output_column_pre_pre"])),
    }


def lower(policy: ScientificPolicy, plan: CodingPlan, *, column_names: dict[str, str]) -> dict[str, object]:
    """Reject all changes before lowering declared data and estimator bindings."""
    _check_wiring(policy, plan)
    primary = next((step for step in policy.steps if step.id == policy.effects[0].primary_step), None)
    if primary is None:
        raise CodingRejected("The declared primary effect has no step.")
    if primary.method.id == "cluster.uniform_fixed_count":
        compiled = _cluster(policy, plan, primary, column_names)
    elif primary.method.id == "regression.linear_model":
        compiled = _rollout(policy, plan, primary)
    else:
        raise CodingRejected("The primary estimator has no verified synthetic dispatch binding.")
    try:
        wiring = bind_wiring(policy, compiled)
    except UnsupportedWiring as error:
        raise CodingRejected(str(error)) from error
    return {**compiled, "wiring": wiring, "plan": plan.model_dump(mode="json")}
