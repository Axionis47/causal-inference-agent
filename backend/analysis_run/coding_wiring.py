"""Admit a finite synthetic binding for each declared result and check."""

import re
from typing import cast

from backend.analysis_run.policy import AnalysisStep, CheckSpec, ScientificPolicy, StepOutput


class UnsupportedWiring(ValueError):
    pass


def zero_imbalance_rule(check: CheckSpec) -> bool:
    """The private balance rule accepts one declared pass and an optional valid adverse result."""
    return check.valid_outcomes == ["zero_imbalance"] or (
        len(check.valid_outcomes) == 2 and set(check.valid_outcomes) == {"zero_imbalance", "balance_caution"}
    )


def _cluster_channel(output: StepOutput) -> str:
    tokens = set(re.findall(r"[a-z]+", output.meaning.casefold()))
    profile = "placebo" if "placebo" in tokens else "primary"
    if output.shape == "test" and {"fisher", "test"} <= tokens:
        return profile
    statistic = "p_value" if {"p", "value"} <= tokens else "effect" if {"effect", "estimate"} & tokens else ""
    if not statistic:
        raise UnsupportedWiring(f"Cluster output {output.id} has no explicit estimator or p-value binding.")
    if output.shape != "scalar":
        raise UnsupportedWiring(f"Cluster output {output.id} has no supported result shape.")
    return f"{profile}.{statistic}"


def _outputs(steps: list[AnalysisStep], cluster: bool) -> dict[str, str]:
    channels: dict[str, str] = {}
    for step in steps:
        for output in step.outputs:
            if cluster and step.purpose == "primary" and output.shape in {"scalar", "test"}:
                channel = _cluster_channel(output)
            elif not cluster and step.method.id == "regression.linear_model" and output.shape in {"scalar", "test"}:
                channel = "primary" if step.purpose == "primary" else "placebo"
                if output.shape == "scalar":
                    channel += ".effect"
            elif cluster and step.purpose == "data_check" and output.shape == "check":
                channel = "cohort_unique"
            elif cluster and step.method.id in {"data.filter_and_select", "data.filter_eligible"} and output.shape == "data":
                channel = "cohort"
            elif not cluster and step.method.id == "data.reshape_wide" and output.shape == "data":
                channel = "pivot"
            elif not cluster and step.method.id == "data.calculate_differences" and output.shape == "data":
                channel = "changes"
            else:
                raise UnsupportedWiring(f"Step {step.id} has no synthetic value channel for output {output.id}.")
            if channel in channels.values():
                raise UnsupportedWiring(f"Two declared outputs compete for the synthetic {channel} channel.")
            channels[output.id] = channel
    return channels


def _outcome(check: CheckSpec, cluster: bool) -> tuple[str, str]:
    if check.kind == "data_check" and check.requirement in {"unique_complete_observation_keys", "unique_observation_keys"}:
        rule, aliases = "roster_unique", {"true", "pass", "passed", "unique_complete", "complete"}
    elif check.kind == "diagnostic" and check.requirement == "pre_assignment_placebo":
        if cluster and zero_imbalance_rule(check):
            return "placebo_zero_imbalance", "zero_imbalance"
        elif cluster:
            rule, aliases = "placebo_completed", {"true", "pass", "passed", "computed"}
        else:
            rule, aliases = "placebo_not_significant", {"not_significant"}
    else:
        raise UnsupportedWiring(f"Check {check.id} has no synthetic outcome rule.")
    if len(check.valid_outcomes) != 1 or check.valid_outcomes[0] not in aliases:
        raise UnsupportedWiring(f"Check {check.id} has no synthetic mapping for its declared passing outcome.")
    return rule, check.valid_outcomes[0]


def bind_wiring(policy: ScientificPolicy, compiled: dict[str, object]) -> dict[str, object]:
    cluster = compiled["operation"] == "cluster_fisher"
    primary = policy.effects[0].primary_step
    channels = _outputs(policy.steps, cluster)
    exact_receipt = "experiment.cluster_uniform_fixed_count.v1" if cluster else "regression.linear_model.v1"
    results = {}
    for result in policy.results:
        channel = channels.get(result.output_id)
        if (
            channel is None or channel.split(".")[0] not in {"primary", "placebo"}
            or result.receipt_types != [exact_receipt]
        ):
            raise UnsupportedWiring(f"Result {result.id} does not bind a verified output and versioned receipt.")
        if result.id in policy.effects[0].result_ids and not channel.startswith("primary"):
            if not cluster or channel.split(".")[0] != "placebo":
                raise UnsupportedWiring(f"Primary result {result.id} points to the placebo calculation.")
        results[result.id] = {"output": result.output_id, "receipt_types": result.receipt_types}

    cohort_steps = {step.id for step in policy.steps if step.purpose == "data_check"} if cluster else {
        step.id for step in policy.steps if step.method.id == "data.reshape_wide"
    }
    if cluster:
        cohort_steps.add(primary)
    placebo_steps = {primary} if cluster else {step.id for step in policy.steps if step.purpose == "diagnostic"}
    checks = {}
    for check in policy.checks:
        rule, passed = _outcome(check, cluster)
        if check.step_id not in (cohort_steps if rule == "roster_unique" else placebo_steps):
            raise UnsupportedWiring(f"Check {check.id} names a step that cannot perform its declared check.")
        checks[check.id] = {
            "step": check.step_id, "rule": rule, "required": check.required, "passed": passed,
            "failure": check.on_failure, "missing": check.on_missing, "inconclusive": check.on_inconclusive,
            "alpha": None if rule != "placebo_not_significant" else 0.05,
            "adverse_outcome": "balance_caution" if rule == "placebo_zero_imbalance"
            and "balance_caution" in check.valid_outcomes else None,
        }
    return {"outputs": channels, "results": results, "checks": checks}


def assert_wiring(
    policy: ScientificPolicy, wiring: dict[str, object], output: dict[str, object],
) -> None:
    """Check every emitted binding and check consequence against the original declarations."""
    channels = cast(dict[str, str], wiring["outputs"])
    cases = cast(dict[str, dict[str, object]], output["cases"])
    known = cases["known"]
    calculation = cast(dict[str, object], known["calculation"])
    outputs = cast(dict[str, object], known["outputs"])
    results = cast(dict[str, object], known["results"])
    checks = cast(dict[str, object], known["checks"])
    if outputs.keys() != channels.keys() or results.keys() != {result.id for result in policy.results}:
        raise UnsupportedWiring("The runtime output or result identities differ from the exact accepted policy.")
    for identity, channel in channels.items():
        root, _, field = channel.partition(".")
        expected = calculation[root]
        if field:
            expected = cast(dict[str, object], expected)[field]
        if outputs[identity] != expected:
            raise UnsupportedWiring(f"Output {identity} received a different value from its verified channel.")
    for result in policy.results:
        if results[result.id] != {
            "output": result.output_id, "receipt_types": result.receipt_types, "value": outputs[result.output_id],
        }:
            raise UnsupportedWiring(f"Result {result.id} received a different value or versioned receipt.")
    probes = cast(dict[str, dict[str, object]], output["check_consequences"])
    duplicate_checks = cast(dict[str, object], cases["duplicate_key"]["checks"])
    if any(item.keys() != {check.id for check in policy.checks} for item in (checks, probes, duplicate_checks)):
        raise UnsupportedWiring("The runtime check identities differ from the exact accepted policy.")
    for check in policy.checks:
        common = {"step": check.step_id, "required": check.required}
        if checks[check.id] != {
            **common, "status": "passed",
            "outcome": "zero_imbalance" if zero_imbalance_rule(check) else check.valid_outcomes[0],
            "consequence": None,
        }:
            raise UnsupportedWiring(f"Check {check.id} did not complete with its declared passing outcome.")
        consequences = {
            "failure": check.on_failure, "missing": check.on_missing, "inconclusive": check.on_inconclusive,
        }
        expected = {
            state: {**common, "status": state, "outcome": None, "consequence": consequence}
            for state, consequence in consequences.items()
        }
        if probes[check.id] != expected:
            raise UnsupportedWiring(f"Check {check.id} changed its failure, missing, or inconclusive consequence.")
        failure_state = "failure" if check.kind == "data_check" else "missing"
        if duplicate_checks[check.id] != expected[failure_state]:
            raise UnsupportedWiring(f"Check {check.id} did not report its consequence for a rejected cohort.")

        if check.kind == "diagnostic" and (check.valid_outcomes == ["not_significant"] or zero_imbalance_rule(check)):
            alternate = cast(dict[str, object], cases["nonzero_placebo"]["checks"])
            expected_adverse = {
                **common, "status": "adverse", "outcome": "balance_caution", "consequence": None,
            } if "balance_caution" in check.valid_outcomes else expected["failure"]
            if alternate[check.id] != expected_adverse:
                raise UnsupportedWiring(f"Check {check.id} did not report its consequence for a detected placebo effect.")
