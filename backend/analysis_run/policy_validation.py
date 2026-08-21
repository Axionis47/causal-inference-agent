"""Validate the structure and cross-references of proposed and saved scientific policies."""

import json
from decimal import Decimal
from functools import cache
from graphlib import CycleError, TopologicalSorter

from backend.analysis_run.policy import (
    AnalysisStep,
    ParameterValue,
    PolicyRejected,
    ResultSpec,
    ScientificPolicy,
    StepInput,
    StepOutput,
)
from backend.analysis_run.policy_bindings import (
    frozen_claim_evidence,
    require_subset,
    unique,
    validate_anchored_window,
)

Outputs = dict[str, tuple[str, StepOutput]]


def validate_policy(
    policy: ScientificPolicy, columns: set[str], evidence: set[str], *, require_execution_contract: bool = False,
) -> None:
    """Check exact study references and the common meaning of a method handoff."""
    _require_nonempty_text(policy.model_dump(mode="json"))
    bindings, views = _validate_sources(policy, columns, require_execution_contract)
    claim_ids = _validate_claims(policy, evidence)
    steps, outputs = _validate_steps(policy, bindings, views, claim_ids, require_execution_contract)
    _validate_results(policy, steps, outputs, require_execution_contract)
    _validate_checks(policy, steps, outputs, bindings, views, require_execution_contract)
    _validate_release(policy, outputs)


def _validate_release(policy: ScientificPolicy, outputs: Outputs) -> None:
    """A local gate must cover a complete branch and cannot bypass a shared prerequisite."""
    for check in policy.checks:
        release = check.partial_release
        if release is None:
            continue
        window = policy.data.anchored_window
        if (
            not check.required or check.kind != "data_check"
            or check.requirement in {"unique_observation_keys", "unique_complete_observation_keys"}
            or (window and window.check_id == check.id)
        ):
            raise PolicyRejected("Partial release requires a local mandatory data check, separate from shared keys and coverage.")
        branch = {check.step_id}
        dependencies = {step.id: step.depends_on for step in policy.steps}
        for step in TopologicalSorter(dependencies).static_order():
            if branch.intersection(dependencies[step]):
                branch.add(step)
        affected = {r.id for r in policy.results if outputs[r.output_id][0] in branch}
        if affected != unique(release.withhold, "withheld result") or len(affected) == len(policy.results):
            raise PolicyRejected(f"Partial release on {check.id} must withhold exactly one proper subset of dependent results.")
        for effect in policy.effects:
            if effect.primary_step in branch and any(
                item.effect_id == effect.id and item.id not in affected for item in policy.results
            ):
                raise PolicyRejected("A dependent secondary result cannot survive its failed primary effect.")
        if any(
            other.step_id in branch and not other.partial_release and other.required and (
                other.kind == "data_check" or "data_feasibility_failure" in (
                    other.on_failure, other.on_missing, other.on_inconclusive,
                )
            ) for other in policy.checks
        ):
            raise PolicyRejected("Run shared gates upstream of every independently reportable branch.")


def _require_nonempty_text(values: object) -> None:
    if isinstance(values, str):
        if not values.strip():
            raise PolicyRejected("Required scientific text cannot be blank.")
    elif isinstance(values, list):
        for value in values:
            _require_nonempty_text(value)
    elif isinstance(values, dict):
        for value in values.values():
            _require_nonempty_text(value)


def _dag(dependencies: dict[str, list[str]], label: str) -> None:
    declared = set(dependencies)
    for key, requires in dependencies.items():
        require_subset(requires, declared, f"{label} dependency of {key}")
    try:
        TopologicalSorter(dependencies).prepare()
    except CycleError as error:
        path = " -> ".join(error.args[1])
        raise PolicyRejected(f"A {label} cycle is not permitted: {path[:500]}.") from error


def _validate_sources(
    policy: ScientificPolicy, columns: set[str], require_execution_contract: bool,
) -> tuple[set[str], set[str]]:
    bindings = unique((binding.id for binding in policy.data.bindings), "data binding")
    views = unique(policy.data.source_views, "source view")
    if views & bindings:
        raise PolicyRejected("A source view cannot share a binding ID.")
    require_subset((binding.column_id for binding in policy.data.bindings), columns, "Column binding")
    if require_execution_contract:
        for binding in policy.data.bindings:
            if binding.value_type is None:
                raise PolicyRejected(f"Binding {binding.id} must declare its runtime value type.")
    require_subset(unique(policy.data.unit_keys, "unit key"), bindings, "Unit key")
    for rule in policy.data.joins:
        require_subset((rule.left_view, rule.right_view), views, "Join view")
        require_subset(unique(rule.key_bindings, "join key"), bindings, "Join key")
    return bindings, views


def _validate_claims(policy: ScientificPolicy, evidence: set[str]) -> set[str]:
    claim_ids = unique((claim.id for claim in policy.claims), "identification claim")
    _dag({claim.id: claim.depends_on for claim in policy.claims}, "claim")
    supported = frozen_claim_evidence(policy.claims, evidence)
    if policy.data.source_order_claim_id is not None and policy.data.source_order_claim_id not in supported:
        raise PolicyRejected("Use physical source order only when a delivered record establishes its scientific meaning.")
    for claim in policy.claims:
        if claim.basis != "conditional_assumption" and not claim.evidence_keys and claim.id not in supported:
            raise PolicyRejected(
                f"Claim {claim.id} needs exact delivered evidence for its stated basis. "
                "An interpretation can depend on claims whose full support traces to offered evidence. "
                "State a conditional basis when the conclusion depends on an unverified assumption."
            )
        require_subset(claim.evidence_keys, evidence, "Identification claim")
    return claim_ids


def _encoded_container(value: ParameterValue) -> bool:
    if not isinstance(value, str) or not value.lstrip().startswith(("{", "[")):
        return False
    try:
        return isinstance(json.loads(value), (dict, list))
    except json.JSONDecodeError:
        return False
    except RecursionError:
        return True


def _validate_steps(
    policy: ScientificPolicy, bindings: set[str], views: set[str], claim_ids: set[str], require_execution_contract: bool,
) -> tuple[dict[str, AnalysisStep], Outputs]:
    unique((step.id for step in policy.steps), "analysis step")
    steps = {step.id: step for step in policy.steps}
    _dag({step.id: step.depends_on for step in policy.steps}, "step")
    outputs = {output.id: (step.id, output) for step in policy.steps for output in step.outputs}
    unique((output.id for step in policy.steps for output in step.outputs), "step output")
    roots = bindings | views
    if set(outputs) & roots:
        raise PolicyRejected("An output cannot alias a data binding or source view.")
    for step in policy.steps:
        unique((parameter.name for parameter in step.method.parameters), "method parameter")
        if require_execution_contract and policy.data.anchored_window is None and any(
            parameter.kind == "month_span" for parameter in step.method.parameters
        ):
            raise PolicyRejected(f"Step {step.id} needs a sealed anchored window for its month span.")
        if require_execution_contract:
            for parameter in step.method.parameters:
                if parameter.kind == "text" and _encoded_container(parameter.value):
                    raise PolicyRejected(
                        f"Step {step.id} parameter {parameter.name} encodes a JSON object or array as text. "
                        "Use typed lists or separate named scalar parameters for the choices."
                    )
        seen_inputs: dict[str, StepInput] = {}
        for item in step.inputs:
            previous = seen_inputs.get(item.name)
            if previous is not None:
                first, second = sorted(
                    binding.model_dump_json(exclude={"name"}) for binding in (previous, item)
                )
                raise PolicyRejected(
                    f"Step {step.id} repeats input name {item.name}: {first} and {second}. "
                    "Use one entry per input name. If the step needs both bindings, give each its own role name."
                )
            seen_inputs[item.name] = item
        require_subset(unique(step.prerequisite_claims, "prerequisite claim"), claim_ids, "Prerequisite claim")
        for output in step.outputs:
            if output.selectable_columns is not None:
                if output.shape != "data":
                    raise PolicyRejected(f"Only a table output can declare selectable columns. Review output {output.id}.")
                unique(output.selectable_columns, f"selectable column of output {output.id}")
        for item in step.inputs:
            if item.access == "binding_name" and item.reference not in bindings:
                raise PolicyRejected(
                    f"Step {step.id} input {item.name} must reference a declared binding for binding_name access. "
                    "Use table_column_name to select a label from a declared table."
                )
            if item.access in {"table_column", "table_column_name"}:
                if item.column_name is None:
                    raise PolicyRejected(f"Step {step.id} input {item.name} needs an exact column_name.")
                if item.reference in views:
                    require_subset([item.column_name], bindings, "Source view column")
                elif item.reference not in outputs or outputs[item.reference][1].shape != "data":
                    raise PolicyRejected(f"Step {step.id} input {item.name} must select from a table output or source view.")
                else:
                    declared = outputs[item.reference][1].selectable_columns
                    if (declared is None and require_execution_contract) or (
                        declared is not None and item.column_name not in declared
                    ):
                        raise PolicyRejected(
                            f"Step {step.id} input {item.name} selects {item.column_name} from {item.reference}. "
                            "Declare its header on the producing output's selectable_columns. "
                            "To pass a cell value or treatment label, use a method parameter instead."
                        )
            elif item.column_name is not None:
                raise PolicyRejected(f"Step {step.id} input {item.name} can only use column_name with table column access.")
            if item.reference not in roots and (
                item.reference not in outputs or outputs[item.reference][0] not in step.depends_on
            ):
                raise PolicyRejected(
                    f"Step {step.id} input {item.name} uses {item.reference}. "
                    "Use an exact binding, source view, or declared output ID. "
                    f"Available binding and view IDs: {', '.join(sorted(roots))}. "
                    f"Declared output IDs: {', '.join(sorted(outputs))}."
                )
    return steps, outputs


def _validate_inference(result: ResultSpec, output: StepOutput) -> None:
    measures = set(result.measures or [])
    tests = {"statistic", "p_value"} & measures
    interval = "confidence_level" in measures or output.shape == "interval" or (
        bool({"lower", "upper"} & measures) and (output.shape != "bounds" or result.coverage != "none")
    )
    inference = result.inference
    if inference is not None and inference.wald is not None:
        needed = {"estimate", "standard_error"}
        if inference.wald.reference == "student_t":
            needed.add("degrees_of_freedom")
        if not needed <= measures or not (tests or interval) or result.coverage == "joint":
            raise PolicyRejected(
                f"Result {result.id} Wald arithmetic needs the estimate, its standard error, "
                "degrees of freedom for Student t, and a declared test or marginal interval."
            )
    if not (tests or interval or {"standard_error", "degrees_of_freedom"} & measures):
        return
    if inference is None:
        raise PolicyRejected(f"Result {result.id} must declare the exact inference procedure and interpretation.")
    if tests and not (inference.null_hypothesis and inference.tails and inference.reference_distribution):
        raise PolicyRejected(f"Result {result.id} must state the exact test null, reference distribution and tail rule.")
    if interval and (
        not inference.reference_distribution or inference.confidence_level is None
        or Decimal(inference.confidence_level) <= 0 or result.coverage == "none"
        or not {"lower", "upper"} <= measures
    ):
        raise PolicyRejected(f"Result {result.id} must state the interval reference distribution, confidence level and coverage and return both bounds.")


def _validate_results(
    policy: ScientificPolicy, steps: dict[str, AnalysisStep], outputs: Outputs, require_execution_contract: bool,
) -> None:
    assigned_primary = {effect.primary_step for effect in policy.effects}
    declared_primary = {step.id for step in policy.steps if step.purpose == "primary"}
    if unused := declared_primary - assigned_primary:
        raise PolicyRejected(
            "Every primary step must serve an explicitly declared effect. Unassigned primary steps: "
            + ", ".join(sorted(unused)) + ". Label pure input preparation as a transformation."
        )
    effects = unique((effect.id for effect in policy.effects), "effect")
    unique((result.id for result in policy.results), "result")
    results = {result.id: result for result in policy.results}
    listed: set[str] = set()
    for effect in policy.effects:
        if effect.primary_step not in steps or steps[effect.primary_step].purpose != "primary":
            raise PolicyRejected(f"Effect {effect.id} must name a declared primary step. It names {effect.primary_step}.")
        for result_id in unique(effect.result_ids, "effect result"):
            result = results.get(result_id)
            if result is None or result.effect_id != effect.id or result.output_id not in outputs:
                raise PolicyRejected("A primary result must bind its exact effect and declared output.")
            if outputs[result.output_id][0] != effect.primary_step:
                raise PolicyRejected("A primary result must come from the effect's primary step.")
            listed.add(result_id)
    output_results: dict[str, ResultSpec] = {}
    for result in policy.results:
        require_subset([result.effect_id], effects, "Result effect")
        if result.measures is not None:
            unique(result.measures, "result measure")
        elif require_execution_contract:
            raise PolicyRejected(f"Result {result.id} must declare its exact numeric measures.")
        if result.output_id not in outputs:
            raise PolicyRejected("A result must name a declared output.")
        previous_result = output_results.setdefault(result.output_id, result)
        if require_execution_contract and (
            previous_result.dimensions != result.dimensions
            or set(previous_result.measures or []) != set(result.measures or [])
        ):
            raise PolicyRejected(
                f"Results {previous_result.id} and {result.id} request incompatible cells from output {result.output_id}. "
                "Declare separate outputs on the producing step for different result indices or measures."
            )
        if outputs[result.output_id][0] in assigned_primary and result.id not in listed:
            raise PolicyRejected("A primary result cannot be omitted from its effect.")
        unique((dimension.name for dimension in result.dimensions), "result dimension")
        for dimension in result.dimensions:
            unique(dimension.indices, "result index")
        if any(len(dimension.indices) > 1 for dimension in result.dimensions) and result.coverage == "scalar":
            raise PolicyRejected("An indexed result must declare marginal, joint, or no coverage.")
        if (result.coverage == "joint") != bool(result.joint_coverage_rule):
            raise PolicyRejected("Joint coverage must state how the indexed components are covered together.")
        if result.coverage in {"marginal", "joint"} and not result.dimensions:
            raise PolicyRejected("Indexed coverage needs explicit result dimensions.")
        if require_execution_contract and outputs[result.output_id][1].selectable_columns is not None:
            raise PolicyRejected(
                f"Result {result.id} uses selectable_columns. Put numeric field names in ResultSpec.measures. "
                "Use selectable_columns only for DataFrames passed to later operations."
            )
        if require_execution_contract or result.inference is not None:
            _validate_inference(result, outputs[result.output_id][1])


def _validate_checks(
    policy: ScientificPolicy, steps: dict[str, AnalysisStep], outputs: Outputs, bindings: set[str],
    views: set[str], require_execution_contract: bool,
) -> None:
    @cache
    def source_bindings(step_id: str) -> frozenset[str]:
        found: set[str] = set()
        for item in steps[step_id].inputs:
            if item.access in {"binding_name", "table_column_name"}:
                continue
            if item.reference in bindings:
                found.add(item.reference)
            elif item.reference in views:
                found.update([item.column_name] if item.column_name is not None else bindings)
            else:
                found.update(source_bindings(outputs[item.reference][0]))
        return frozenset(found)

    unique((check.id for check in policy.checks), "check")
    receipt_types = {receipt for result in policy.results for receipt in result.receipt_types}
    for check in policy.checks:
        if check.step_id not in steps:
            raise PolicyRejected("A check must bind a declared analysis step.")
        if check.requirement in receipt_types:
            raise PolicyRejected(
                "Check requirement must name the scientific assertion, not a result receipt type. "
                "The required pre-assignment placebo assertion is pre_assignment_placebo."
            )
        if check.requirement in {"unique_observation_keys", "unique_complete_observation_keys"}:
            if not policy.data.unit_keys:
                raise PolicyRejected(f"Observation-key check {check.id} requires declared key bindings.")
            if check.required and check.kind == "data_check" and not source_bindings(check.step_id).issuperset(policy.data.unit_keys):
                raise PolicyRejected(
                    f"Required observation-key check {check.id} must receive the declared key bindings: "
                    + ", ".join(policy.data.unit_keys) + "."
                )
        if check.threshold_parameter is not None and not any(
            item.name == check.threshold_parameter and item.kind in {"integer", "decimal"}
            for item in steps[check.step_id].method.parameters
        ):
            raise PolicyRejected(f"Check {check.id} must reference a scalar numeric threshold on its own step.")
        offered = unique(check.valid_outcomes, "check outcome")
        if check.adverse_outcomes is not None:
            adverse = unique(check.adverse_outcomes, "adverse check outcome")
            require_subset(adverse, offered, "Adverse check outcome")
            if not offered - adverse:
                raise PolicyRejected(f"Check {check.id} must declare a passing outcome.")
        elif require_execution_contract:
            raise PolicyRejected(f"Check {check.id} must declare adverse_outcomes. Use an empty list for passing labels only.")

    if policy.data.anchored_window is None and any(
        check.requirement == "anchored_panel_complete" for check in policy.checks
    ):
        raise PolicyRejected("A required anchored panel check needs an explicit anchored window.")
    validate_anchored_window(policy, bindings)

    if policy.data.require_complete_keys or len(policy.data.unit_keys) > 1:
        complete = "unique_complete_observation_keys"
        required = complete if policy.data.require_complete_keys else "unique_observation_keys"
        if not any(
            check.kind == "data_check" and check.required and check.requirement in {required, complete}
            and steps[check.step_id].purpose in {"transformation", "data_check", "primary"}
            and check.on_failure == "data_feasibility_failure"
            for check in policy.checks
        ):
            raise PolicyRejected(
                f"The observation key needs a required {required} data check before use, "
                "with on_failure=data_feasibility_failure."
            )
