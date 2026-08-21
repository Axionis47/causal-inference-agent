"""Resolve policy references against frozen observations, operations and evidence."""

from collections import defaultdict
from collections.abc import Iterable

from backend.analysis_run.policy import (
    MAX_ROW_KEY_COLUMNS,
    AnalysisStep,
    ClaimSpec,
    Parameter,
    ParameterScalar,
    PolicyRejected,
    ScientificPolicy,
)


def unique[T](values: Iterable[T], label: str) -> set[T]:
    items = list(values)
    distinct = set(items)
    if len(distinct) != len(items):
        raise PolicyRejected(f"Duplicate {label}.")
    return distinct


def require_subset(selected: Iterable[str], allowed: set[str], label: str) -> None:
    if not set(selected) <= allowed:
        raise PolicyRejected(f"{label} refers outside its declared scope.")


def resolve_binding_keys(policy: ScientificPolicy) -> None:
    bindings = {item.id for item in policy.data.bindings}
    by_column: dict[str, list[str]] = {}
    for item in policy.data.bindings:
        by_column.setdefault(item.column_id, []).append(item.id)

    def resolve(keys: list[str], label: str) -> list[str]:
        result = []
        for key in keys:
            if key in bindings:
                result.append(key)
            elif len(by_column.get(key, [])) == 1:
                result.append(by_column[key][0])
            else:
                allowed = ", ".join(sorted(bindings))
                raise PolicyRejected(f"{label} must copy an exact declared binding ID ({allowed}) or its unique stable column ID.")
        return list(dict.fromkeys(result))

    policy.data.unit_keys = resolve(policy.data.unit_keys, "Unit key")
    for join in policy.data.joins:
        join.key_bindings = resolve(join.key_bindings, "Join key")
    if window := policy.data.anchored_window:
        window.period_binding = resolve([window.period_binding], "Anchored period")[0]
        window.unit_bindings = resolve(window.unit_bindings, "Anchored unit key")


def reconcile_source_row_key(policy: ScientificPolicy, columns: tuple[str, ...]) -> None:
    """Complete a proper subset only when every reviewed source column has one exact binding."""
    if len(policy.data.source_views) != 1 or policy.data.joins:
        return
    if len(columns) > MAX_ROW_KEY_COLUMNS:
        raise PolicyRejected("The reviewed key exceeds the supported column count.")
    if not policy.data.unit_keys:
        raise PolicyRejected("Use the reviewed source row key instead of treating rows as unkeyed observations.")
    bindings = {cid: [item.id for item in policy.data.bindings if item.column_id == cid] for cid in columns}
    if any(len(matches) != 1 for matches in bindings.values()):
        raise PolicyRejected("Bind every stable column in the reviewed source row key before choosing the observation grain.")
    expected = [bindings[cid][0] for cid in columns]
    recorded = set(policy.data.unit_keys)
    if recorded < set(expected):
        policy.data.unit_keys = expected
    elif recorded != set(expected):
        raise PolicyRejected("The source observation key conflicts with the exact reviewed full row key.")


def bind_step_dependencies(policy: ScientificPolicy) -> None:
    """Derive dataflow from exact output references while keeping explicit control dependencies."""
    owners = {output.id: step.id for step in policy.steps for output in step.outputs}
    step_ids = {step.id for step in policy.steps}
    roots = {binding.id for binding in policy.data.bindings} | set(policy.data.source_views)
    premise_ids = {claim.id for claim in policy.claims} - step_ids - roots - owners.keys()
    aliases: dict[str, list[str]] = defaultdict(list)
    for output, owner in owners.items():
        alias = f"{owner}.{output}"
        if alias not in roots and alias not in owners:
            aliases[alias].append(output)
    qualified_outputs = {alias: ids[0] for alias, ids in aliases.items() if len(ids) == 1}
    for step in policy.steps:
        for item in step.inputs:
            item.reference = qualified_outputs.get(item.reference, item.reference)
        # Identical references carry one input; conflicting references are still rejected.
        step.inputs = list({(item.name, item.reference, item.access, item.column_name): item for item in step.inputs}.values())
        references = {item.reference for item in step.inputs}
        output_ids = references & owners.keys()
        source_ids = references & roots
        step.prerequisite_claims = list(dict.fromkeys([
            *step.prerequisite_claims, *(dependency for dependency in step.depends_on if dependency in premise_ids),
        ]))
        if len(step.prerequisite_claims) > 16:
            raise PolicyRejected(f"Step {step.id} exceeds its prerequisite claim limit.")
        declared = [
            owners[dependency] if dependency not in step_ids and dependency in output_ids else dependency
            for dependency in step.depends_on
            if dependency not in premise_ids and (dependency in step_ids or dependency not in source_ids)
        ]
        step.depends_on = list(dict.fromkeys([*declared, *(owners[output] for output in sorted(output_ids))]))


def bind_effect_results(policy: ScientificPolicy) -> None:
    owners = {output.id: step.id for step in policy.steps for output in step.outputs}
    for effect in policy.effects:
        implicit = [
            result.id for result in policy.results
            if result.effect_id == effect.id and owners.get(result.output_id) == effect.primary_step
        ]
        complete = [*effect.result_ids, *(result_id for result_id in implicit if result_id not in effect.result_ids)]
        if len(complete) > 16:
            raise PolicyRejected(f"Effect {effect.id} exceeds its result limit.")
        effect.result_ids = complete


def _anchored_check_step(policy: ScientificPolicy) -> AnalysisStep | None:
    window = policy.data.anchored_window
    if window is None:
        return None
    check = next((item for item in policy.checks if item.id == window.check_id), None)
    if check is None or not check.required or check.kind != "data_check" or check.on_failure != "data_feasibility_failure":
        raise PolicyRejected(
            f"Anchored window check {window.check_id} must name a required data check in policy.checks. "
            "Set kind=data_check, required=true, and on_failure=data_feasibility_failure."
        )
    return next((item for item in policy.steps if item.id == check.step_id), None)


def bind_anchored_parameters(policy: ScientificPolicy) -> None:
    """Resolve omitted check inputs from the same explicitly named policy literals."""
    window = policy.data.anchored_window
    if window is None or (step := _anchored_check_step(policy)) is None:
        return
    expected = [(window.labels_parameter, {"text_list", "integer_list", "month_span"})]
    if window.roster_period_parameter is not None:
        expected.append((window.roster_period_parameter, {"text", "integer"}))
    for name, kinds in expected:
        if any(item.name == name for item in step.method.parameters):
            continue
        matching = [item for other in policy.steps for item in other.method.parameters if item.name == name]
        if matching and matching[0].kind in kinds and all(item == matching[0] for item in matching):
            if len(step.method.parameters) == 32:
                raise PolicyRejected(f"Step {step.id} has no room for its declared anchored parameter {name}.")
            step.method.parameters.append(matching[0].model_copy(deep=True))


def anchored_parameters(policy: ScientificPolicy) -> tuple[Parameter, Parameter | None] | None:
    window = policy.data.anchored_window
    if window is None:
        return None
    step = _anchored_check_step(policy)
    parameters = {item.name: item for item in step.method.parameters} if step else {}
    labels = parameters.get(window.labels_parameter)
    if labels is None or labels.kind not in {"text_list", "integer_list", "month_span"} or not isinstance(labels.value, list):
        raise PolicyRejected("An anchored window must copy the exact text_list, integer_list or month_span parameter on its required check's step.")
    if not labels.value:
        raise PolicyRejected("An anchored window requires at least one exact period label.")
    if labels.kind != "month_span":
        unique(labels.value, "anchored period label")
    roster = None
    if window.roster_period_parameter is not None:
        roster = parameters.get(window.roster_period_parameter)
        scalar_kind = "integer" if labels.kind == "integer_list" else "text"
        if not window.unit_bindings or roster is None or roster.kind != scalar_kind:
            raise PolicyRejected("A fixed anchored roster needs unit bindings and an exact scalar period parameter of the same type as its labels.")
    return labels, roster


def expand_anchored_labels(parameter: Parameter) -> list[ParameterScalar]:
    assert isinstance(parameter.value, list)
    if parameter.kind != "month_span":
        return parameter.value
    first, last = [str(label) for label in parameter.value]
    first_year, first_month = map(int, first.split("-"))
    last_year, last_month = map(int, last.split("-"))
    start = first_year * 12 + first_month - 1
    stop = last_year * 12 + last_month - 1
    return [f"{month // 12:04d}-{month % 12 + 1:02d}" for month in range(start, stop + 1)]


def validate_anchored_window(policy: ScientificPolicy, bindings: set[str]) -> None:
    window = policy.data.anchored_window
    if window is None:
        return
    if len(policy.data.source_views) != 1 or policy.data.joins:
        raise PolicyRejected("Anchored periods require one projected source panel without joins.")
    require_subset([window.period_binding, *unique(window.unit_bindings, "anchored unit key")], bindings, "Anchored window binding")
    if window.period_binding in window.unit_bindings:
        raise PolicyRejected("The anchored unit key cannot contain the period label itself.")
    claim = next((item for item in policy.claims if item.id == window.claim_id), None)
    if claim is None or claim.basis == "probe_observation":
        raise PolicyRejected("Link the anchored window to an accepted intervention timing claim. Period coverage alone cannot identify timing.")
    period = next(item for item in policy.data.bindings if item.id == window.period_binding)
    parameters = anchored_parameters(policy)
    assert parameters is not None
    labels, _ = parameters
    if (period.value_type, labels.kind) not in {("text", "text_list"), ("text", "month_span"), ("integer", "integer_list")}:
        raise PolicyRejected(
            f"The anchored period binding and ordered labels must use the same text or integer representation. "
            f"Binding {period.id} is {period.value_type}. Parameter {labels.name} is {labels.kind}."
        )


def validate_window_key_coverage(policy: ScientificPolicy) -> None:
    window = policy.data.anchored_window
    if window is None or set(policy.data.unit_keys) != {window.period_binding, *window.unit_bindings}:
        return
    combined_check = next(check for check in policy.checks if check.id == window.check_id)
    redundant_keys = [
        check.id for check in policy.checks if check.id != window.check_id and check.kind == "data_check"
        and check.required and check.requirement in {"unique_observation_keys", "unique_complete_observation_keys"}
    ]
    if combined_check.requirement != "unique_complete_observation_keys" or redundant_keys:
        raise PolicyRejected(
            "The anchored periods and units form the complete observation key. Use one required "
            "unique_complete_observation_keys check for both calendar coverage and unique keys in that sample. "
            "Reference that check from anchored_window and remove a redundant blocker on the same keys."
        )


def frozen_claim_evidence(claims: list[ClaimSpec], offered: set[str]) -> dict[str, list[str]]:
    """Resolve exact evidence through supported, nonconditional claim dependencies."""
    remaining = {
        claim.id: claim for claim in claims
        if claim.basis != "conditional_assumption"
        and set(claim.evidence_keys) <= offered
        and (claim.evidence_keys or (claim.basis == "interpretation" and claim.depends_on))
    }
    resolved: dict[str, list[str]] = {}
    while remaining:
        ready = [claim for claim in remaining.values() if set(claim.depends_on) <= resolved.keys()]
        if not ready:
            break
        for claim in ready:
            resolved[claim.id] = sorted({
                *claim.evidence_keys, *(key for premise in claim.depends_on for key in resolved[premise]),
            })
            del remaining[claim.id]
    return resolved
