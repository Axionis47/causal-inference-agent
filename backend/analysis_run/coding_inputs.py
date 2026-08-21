"""Project the accepted policy into row-free Coding requests."""

from backend.analysis_run.design_contracts import CodingHandoff
from backend.analysis_run.policy import ResultSpec, ScientificPolicy
from backend.analysis_run.policy_bindings import anchored_parameters
from backend.analysis_run.program_contracts import (
    PROGRAM_LIBRARIES,
    blocking_statuses,
    feasibility_checks,
    period_months,
)


def _source_measures(result: ResultSpec) -> list[str]:
    derived = {"statistic", "p_value", "lower", "upper", "confidence_level"}
    wald = result.inference.wald if result.inference else None
    return [name for name in result.measures or [] if not (wald and wald.reporting_transform and name in derived)]


def _payload(handoff: CodingHandoff, *, reference: bool = False) -> dict[str, object]:
    policy = handoff.policy.scientific_policy
    result_cells = {}
    for result in policy.results:
        if result.measures is None:
            continue
        cell = {"index": [dimension.indices[0] for dimension in result.dimensions],
                "metrics": dict.fromkeys(_source_measures(result))}
        result_cells[result.id if reference else result.output_id] = [cell]
    return {
        "policy_digest": handoff.policy.digest,
        "policy": policy.model_dump(mode="json", exclude={"data": {"bindings": {"__all__": {"column_id"}}}}),
        "fixture_columns": [binding.id for binding in policy.data.bindings],
        "fixed_environment": handoff.environment.model_dump(mode="json"),
        "approved_import_roots": sorted(PROGRAM_LIBRARIES),
        "result_cells": result_cells,
        "check_ids": [check.id for check in policy.checks],
        "named_check_receipts": {
            check.id: {
                "passing": [{"outcome": label} for label in check.valid_outcomes if label not in check.adverse_outcomes],
                "adverse": [{"outcome": label} for label in check.adverse_outcomes],
            }
            for check in policy.checks if check.adverse_outcomes is not None
        },
    }


def _step_contracts(policy: ScientificPolicy) -> dict[str, object]:
    bindings = {binding.id for binding in policy.data.bindings}
    tables = set(policy.data.source_views)
    columns_by_output: dict[str, set[str]] = {}
    consumed = {result.output_id for result in policy.results}
    for step in policy.steps:
        for item in step.inputs:
            consumed.add(item.reference)
            if item.column_name and item.access in {"table_column", "table_column_name"}:
                columns_by_output.setdefault(item.reference, set()).add(item.column_name)

    contracts: dict[str, object] = {}
    for step in policy.steps:
        inputs = {}
        for item in step.inputs:
            if item.access in {"binding_name", "table_column_name"}:
                representation = "column label string"
            elif item.reference in bindings or item.access == "table_column":
                representation = "pandas Series"
            elif item.reference in tables:
                representation = "DataFrame with exactly the fixture_columns"
            else:
                representation = "predecessor output"
            inputs[item.name] = {"representation": representation, "reference": item.reference}
            if item.column_name is not None:
                inputs[item.name]["column_name"] = item.column_name
        contracts[step.id] = {
            "inputs": inputs,
            "parameter_names": [parameter.name for parameter in step.method.parameters],
            "required_outputs": [output.id for output in step.outputs if output.id in consumed],
            "check_ids": [check.id for check in policy.checks if check.step_id == step.id],
            "required_columns_by_output": {output.id: sorted(columns_by_output[output.id])
                                           for output in step.outputs if output.id in columns_by_output},
        }
    return contracts


def implementation_input(handoff: CodingHandoff, previous_source: str | None, finding: str | None) -> dict[str, object]:
    policy = handoff.policy.scientific_policy
    payload = _payload(handoff)
    payload["step_contracts"] = _step_contracts(policy)
    if finding is not None:
        payload.update(previous_source=previous_source, verifier_finding=finding)
    return payload


def reference_input(handoff: CodingHandoff, finding: str | None, library_roots: frozenset[str]) -> dict[str, object]:
    payload = _payload(handoff, reference=True)
    payload["approved_import_roots"] = sorted(library_roots)
    if finding:
        payload["reference_finding"] = finding
    policy = handoff.policy.scientific_policy
    failure_ids = [check.id for check in feasibility_checks(policy)]
    reference_contract = {
        "fixture_count": 2 + len(failure_ids),
        "first_failure_check_ids": failure_ids,
        "result_ids": [result.id for result in policy.results],
        "result_measures": {result.id: _source_measures(result) for result in policy.results if result.measures is not None},
        "checks": [
            {"id": check.id, "valid_outcomes": check.valid_outcomes, "adverse_outcomes": check.adverse_outcomes,
             "required": check.required, "kind": check.kind,
             "blocking_statuses": blocking_statuses(check)}
            for check in policy.checks
        ],
    }
    payload["reference_contract"] = reference_contract
    window = policy.data.anchored_window
    parameters = anchored_parameters(policy) if window is not None else None
    if window is not None and parameters is not None:
        periods, _ = parameters
        labels = period_months(periods)
        if labels:
            years = [int(label[:4]) for label in labels]
            offset = max(years) - min(years) + 1
            payload["calendar_fixture"] = {
                "period_binding": window.period_binding, "unit_bindings": window.unit_bindings,
                "coverage_check_id": window.check_id,
                **(
                    {"month_span": [labels[0], labels[-1]], "earlier_year_offset": offset}
                    if periods.kind == "month_span" else
                    {"anchored_to_earlier": {label: f"{int(label[:4]) - offset:04d}{label[4:]}" for label in labels}}
                ),
            }
            if window.check_id in failure_ids:
                failure_ids.remove(window.check_id)
                reference_contract["fixture_count"] = 2 + len(failure_ids)
    return payload
