"""Check the proposed study's causal support, estimation and reporting rules before review."""

from decimal import Decimal

from backend.analysis_run.policy import (
    AnalysisStep,
    AssignmentGrain,
    ClaimSpec,
    EffectSpec,
    MethodSpec,
    PolicyRejected,
    ResultSpec,
    ScientificPolicy,
)
from backend.analysis_run.policy_bindings import require_subset


def validate_rank_gate_witnesses(policy: ScientificPolicy) -> None:
    bindings = {binding.id for binding in policy.data.bindings}
    fixed = set(policy.data.unit_keys)
    if window := policy.data.anchored_window:
        fixed.update([window.period_binding, *window.unit_bindings])
    if (assignment := policy.data.units.assignment_structure) and assignment.group_identifier:
        fixed.add(assignment.group_identifier)
    steps = {step.id: step for step in policy.steps}
    for check in policy.checks:
        uses_blocking_consequence = "data_feasibility_failure" in (
            check.on_failure, check.on_missing, check.on_inconclusive,
        )
        if (not check.required or check.requirement != "full_rank_design_matrix"
                or (check.kind != "data_check" and not uses_blocking_consequence)):
            continue
        witness = next((item for item in steps[check.step_id].method.parameters
                        if item.name == "rank_varying_bindings"), None)
        if (witness is None or witness.kind != "text_list" or not isinstance(witness.value, list)
                or not witness.value or not set(witness.value) <= bindings - fixed):
            raise PolicyRejected(
                f"Rank gate {check.id} needs an admissible failing design. Bind rank_varying_bindings "
                "as a text_list of exact raw predictor binding IDs whose variation can collapse while "
                "all earlier gates and documented timing still hold. Keep observation and calendar keys "
                "fixed. When earlier gates make rank deficiency impossible, use an internal rank assertion "
                "instead of a second blocking feasibility check."
            )


def _linked_claim(identity: str | None, claims: dict[str, ClaimSpec], primary: AnalysisStep) -> ClaimSpec | None:
    premise = claims.get(identity or "")
    if premise is not None and premise.basis != "probe_observation" and premise.id in primary.prerequisite_claims:
        return premise
    return None


def _contemporaneous_claim(effect: EffectSpec, claims: dict[str, ClaimSpec], primary: AnalysisStep) -> ClaimSpec:
    support = effect.trajectory_support
    premise = _linked_claim(support.contemporaneous_changes_claim, claims, primary) if support else None
    if premise is None:
        raise PolicyRejected(
            f"Effect {effect.id} must bind contemporaneous_changes_claim to a supported or conditional premise "
            "about other changes that could invalidate the counterfactual trajectory. Link it to the primary step "
            "and explain which competing changes would alter the causal interpretation."
        )
    return premise


def validate_causal_support(policy: ScientificPolicy, baseline_adjustment_needed: bool | None = None) -> None:
    claims = {claim.id: claim for claim in policy.claims}
    steps = {step.id: step for step in policy.steps}
    assignment = policy.data.units.assignment_structure
    diagnostics = {
        check.id for check in policy.checks
        if check.requirement == "conditional_exposure_support" and check.kind == "diagnostic"
    }
    adjusted = {effect.primary_step for effect in policy.effects if effect.adjustment_support is not None}
    if baseline_adjustment_needed and not adjusted:
        raise PolicyRejected(
            "The independent study plan identifies baseline adjustment as necessary for causal interpretation. "
            "Bind adjustment_support on the affected effect, with its exchangeability and positivity claims "
            "and the empirical conditional_exposure_support diagnostic."
        )
    for effect in policy.effects:
        primary = steps[effect.primary_step]
        if assignment and assignment.kind == "aggregate_time_series":
            _contemporaneous_claim(effect, claims, primary)
        support = effect.adjustment_support
        if support is None:
            if primary.id in adjusted:
                raise PolicyRejected(f"Effect {effect.id} must declare adjustment_support for shared fit {primary.id}.")
            continue
        identifiers = {support.exchangeability_claim, support.positivity_claim}
        if (len(identifiers) != 2 or not identifiers.issubset(primary.prerequisite_claims)
                or any(claims[identity].basis not in {"supplied_fact", "conditional_assumption"} for identity in identifiers)):
            raise PolicyRejected(
                f"Effect {effect.id} must link separate, supported or conditional exchangeability and positivity "
                "claims to its primary step before carrying out adjustment."
            )
        if support.empirical_support_check not in diagnostics:
            choices = ", ".join(sorted(diagnostics)) or "none declared"
            raise PolicyRejected(
                f"Effect {effect.id} must link an empirical diagnostic with requirement "
                f"conditional_exposure_support. Available diagnostics: {choices}. Assess whether both "
                "exposures occur in comparable baseline regions in the fitted sample and explain the "
                "consequence of poor support."
            )


def validate_serial_inference(policy: ScientificPolicy) -> None:
    assignment = policy.data.units.assignment_structure
    if assignment is None or assignment.kind != "aggregate_time_series":
        return
    by_output = {output.id: step for step in policy.steps for output in step.outputs}
    for result in policy.results:
        if not {"standard_error", "lower", "upper", "p_value"}.intersection(result.measures or ()):
            continue
        step = by_output[result.output_id]
        parameters = {item.name: item for item in step.method.parameters}
        covariance = parameters.get("serial_covariance")
        if covariance is None or covariance.kind != "text" or covariance.value not in (
            "hac", "correlated_model", "block_resampling", "conditional_independence",
        ):
            raise PolicyRejected(
                f"Result {result.id} reports uncertainty for an aggregate time series. Seal one "
                "serial_covariance text parameter on its estimation step: hac, correlated_model, "
                "block_resampling, or conditional_independence with a defensible prerequisite. "
                "Describe the exact corresponding inference recipe and its assumptions."
            )
        if covariance.value != "hac":
            continue
        lag, kernel, correction = (parameters.get(name) for name in ("hac_lags", "hac_kernel", "hac_small_sample"))
        if (
            lag is None or lag.kind != "integer" or type(lag.value) is not int or lag.value < 1
            or kernel is None or kernel.kind != "text" or kernel.value not in ("bartlett", "uniform")
            or correction is None or correction.kind != "boolean"
        ):
            raise PolicyRejected(
                f"Result {result.id} selects HAC. Bind hac_lags as a positive integer, hac_kernel "
                "as bartlett or uniform, and hac_small_sample as the exact boolean correction. "
                "Give one recipe for the original and independent fits."
            )


def validate_assignment_inference(
    policy: ScientificPolicy, independent_grain: AssignmentGrain | None, independent_groups_observed: bool | None,
) -> None:
    assignment = policy.data.units.assignment_structure
    if assignment is None:
        raise PolicyRejected(
            "Describe the actual assignment unit in data.units.assignment_structure from the frozen study facts."
        )
    if independent_grain is not None and independent_grain != assignment.kind:
        raise PolicyRejected(
            f"The independent study plan identifies {independent_grain} assignment. "
            "Use the actual recorded assignment structure and distinguish it from the outcome observation grain."
        )
    if assignment.kind != "shared_group":
        assignment.group_identifier = None
        assignment.least_groups_in_any_arm = None
        return
    if assignment.group_identifier is not None:
        if independent_groups_observed is False:
            raise PolicyRejected(
                "The independently reviewed frozen records lack the actual assignment-group identifier. "
                "Do not substitute the observation ID, cohort, or exposure label for that missing identifier."
            )
        require_subset([assignment.group_identifier], {binding.id for binding in policy.data.bindings},
                       "Assignment-group identity")
    effect_results = {result_id for effect in policy.effects for result_id in effect.result_ids}
    uncertainty = {"standard_error", "statistic", "p_value", "lower", "upper", "degrees_of_freedom"}
    for result in policy.results:
        measures = set(result.measures or [])
        if result.id not in effect_results or not measures & uncertainty:
            continue
        if assignment.group_identifier is None:
            raise PolicyRejected(
                f"Result {result.id} reports causal uncertainty for shared assignment without an observed group identifier. "
                "Retain the supported conditional point estimate and withhold the unsupported uncertainty measures. "
                "A finer observation key or an adoption cohort does not identify distinct assignment groups."
            )
        if assignment.least_groups_in_any_arm == 1 and (
            measures & {"standard_error", "lower", "upper", "degrees_of_freedom"}
            or result.inference is None or result.inference.test_calibration is None
        ):
            raise PolicyRejected(
                f"Result {result.id} lacks multiple independent assignment groups in at least one arm. "
                "Withhold ordinary regression uncertainty. A finite reference test requires "
                "its exact, justified assignment-level comparison and calibration."
            )


def validate_comparative_trajectory(policy: ScientificPolicy, pre_intervention_available: bool | None) -> None:
    diagnostic_outputs = {
        output.id for step in policy.steps if step.purpose in {"diagnostic", "sensitivity"}
        for output in step.outputs
    }
    diagnostic_checks = {check.id: check for check in policy.checks if check.kind in {"diagnostic", "sensitivity"}}
    assessments = diagnostic_checks.keys() | {
        result.id for result in policy.results if result.output_id in diagnostic_outputs
    }
    claims = {claim.id: claim for claim in policy.claims}
    steps = {step.id: step for step in policy.steps}
    for effect in policy.effects:
        support = effect.trajectory_support
        if pre_intervention_available and (
            support is None or support.pre_intervention_assessment is None or support.comparison_exposure_claim is None
        ):
            raise PolicyRejected(
                f"Effect {effect.id} uses a comparison trajectory with pre-intervention data available. "
                "Declare trajectory_support with an actual pre-intervention diagnostic and a claim "
                "about comparison-group exposure and differential shocks during follow-up."
            )
        if support is None:
            continue
        if support.pre_intervention_assessment is not None and support.pre_intervention_assessment not in assessments:
            offered = ", ".join(sorted(assessments)) or "none declared"
            raise PolicyRejected(
                f"Effect {effect.id} named {support.pre_intervention_assessment!r} as its pre-intervention "
                f"assessment. Bind the ID of a diagnostic check or published diagnostic result: {offered}. "
                "If none measures achieved pre-intervention fit, declare a diagnostic result with the "
                "actual numeric fit statistic. An input coverage check or step output ID cannot fill this role."
            )
        assessment = diagnostic_checks.get(support.pre_intervention_assessment or "")
        if assessment and len(assessment.valid_outcomes) > 1 and assessment.threshold_parameter is None:
            raise PolicyRejected(
                f"Categorical trajectory check {assessment.id} needs a threshold_parameter on its step. "
                "Alternatively report the numeric fit statistic directly."
            )
        if support.comparison_exposure_claim is None:
            continue
        exposure = claims.get(support.comparison_exposure_claim)
        if exposure is None or exposure.basis == "probe_observation":
            raise PolicyRejected(f"Effect {effect.id} must name a supported or conditional comparison-exposure claim.")
        if exposure.basis == "conditional_assumption" and exposure.id not in steps[effect.primary_step].prerequisite_claims:
            raise PolicyRejected(
                f"Effect {effect.id} must link the comparison-exposure assumption as a prerequisite of its primary step."
            )
        primary = steps[effect.primary_step]
        premises = [exposure, _contemporaneous_claim(effect, claims, primary)]
        if support.pre_intervention_assessment is not None:
            baseline = _linked_claim(support.pre_intervention_exposure_claim, claims, primary)
            if baseline is None:
                raise PolicyRejected(
                    f"Effect {effect.id} needs a pre_intervention_exposure_claim linked to the primary step. "
                    "Address exposure or anticipation in the baseline, conditionally if necessary."
                )
            premises.append(baseline)
        if len({claim.id for claim in premises}) != len(premises):
            raise PolicyRejected(
                f"Effect {effect.id} needs distinct premises for comparison exposure, competing changes "
                "and any pre-intervention exposure."
            )


def validate_instrumented_fit_support(policy: ScientificPolicy) -> None:
    steps = {step.id: step for step in policy.steps}

    def upstream(step_id: str) -> set[str]:
        resolved: set[str] = set()
        pending = [step_id]
        while pending:
            identity = pending.pop()
            if identity not in resolved:
                resolved.add(identity)
                pending.extend(steps[identity].depends_on)
        return resolved

    for step in policy.steps:
        if not step.method.uses_instruments:
            continue
        fit_steps = upstream(step.id)
        strength = [
            check for check in policy.checks
            if check.requirement == "instrument_first_stage_strength" and check.kind == "diagnostic"
            and check.step_id in fit_steps
        ]
        if not strength:
            raise PolicyRejected(
                f"Step {step.id} uses an instrumental-variable fit. Bind a diagnostic check with "
                "requirement instrument_first_stage_strength to the fit or one of its actual dependencies. "
                "Measure excluded-instrument strength in the fitted sample with the prespecified adjustment. "
                "State how weak or undefined support qualifies inference."
            )
        fit_rank = {check.step_id for check in policy.checks
                    if check.kind == "data_check" and check.required and check.step_id in fit_steps
                    and check.requirement == "full_rank_design_matrix"}
        for check in strength:
            if fit_rank and not fit_rank.intersection(upstream(check.step_id)):
                raise PolicyRejected(
                    f"Check {check.id} requires a valid first-stage design matrix. Its operation must check "
                    "first-stage rank before fitting, or depend on an operation that does. "
                    "Keep strength unevaluated when the rank prerequisite fails."
                )


def validate_finite_test_tail(result: ResultSpec) -> None:
    inference = result.inference
    if inference is None or inference.tails not in {"lower", "upper"} or inference.test_calibration is None:
        return
    allowed = {"<", "<="} if inference.tails == "lower" else {">", ">="}
    comparison = inference.test_calibration.tail_comparison
    if comparison != "analytic" and comparison not in allowed:
        raise PolicyRejected(
            f"Result {result.id} uses the {inference.tails} tail. Set tail_comparison to "
            f"{' or '.join(sorted(allowed))} comparing reference to observed, or analytic for a distribution tail."
        )


def require_solution_identification(method: MethodSpec) -> None:
    optimization = method.optimization
    if optimization is None:
        return
    identification = optimization.identification
    if identification is None:
        raise PolicyRejected(
            "Declare method.optimization.identification and the exact scientific solution selection rule."
        )
    if identification.basis == "full_rank":
        parameters = identification.max_free_parameters
        directions = identification.min_design_directions
        if parameters is None or directions is None or directions < parameters:
            raise PolicyRejected(
                "Full-rank identification requires enough design directions for every free parameter, including refits. "
                "Give both bounds, or specify a positive penalty, deterministic tie rule or other valid uniqueness proof."
            )
    elif identification.basis == "positive_quadratic_penalty":
        penalty = next(
            (value for value in method.parameters if value.name == identification.penalty_parameter), None
        )
        if penalty is None or penalty.kind not in {"integer", "decimal"} or Decimal(str(penalty.value)) <= 0:
            raise PolicyRejected("Seal the exact positive quadratic penalty as a named numerical method parameter.")


def validate_method_reporting(policy: ScientificPolicy) -> None:
    """Require explicit choices on new proposals without reinterpreting historical seals."""
    if policy.data.require_complete_keys is None:
        raise PolicyRejected("Set data.require_complete_keys to true or false for this study's observation grain.")
    for step in policy.steps:
        if step.method.uses_instruments is None:
            raise PolicyRejected(f"Step {step.id} must declare method.uses_instruments as true or false.")
        optimization = step.method.optimization
        if optimization is None:
            continue
        solver = optimization.solver
        if solver is None:
            raise PolicyRejected(
                f"Step {step.id} declares numerical optimization. Seal one exact callable, "
                "algorithm, objective gradient and scalar controls in method.optimization.solver."
            )
        require_solution_identification(step.method)
        if optimization.scaling is None:
            raise PolicyRejected(
                f"Step {step.id} must declare method.optimization.scaling and the units of its solver tolerance. "
                "Use initial objective magnitude or one exact positive fixed divisor."
            )
        if solver.callable == "scipy.optimize.minimize":
            if optimization.scaling.method != "initial_objective_magnitude":
                raise PolicyRejected(
                    f"Step {step.id} must condition the direct minimizer in every original and reference fit. "
                    "Set optimization.scaling.method to initial_objective_magnitude and state the solver tolerance "
                    "on that normalized scale. Scale the full objective and its derivatives by the same factor."
                )
            misnamed = [control.name for control in solver.controls
                        if control.name != "tol" and not control.name.startswith("options.")]
            if misnamed:
                raise PolicyRejected(
                    f"Step {step.id} uses scipy.optimize.minimize. Put "
                    + ", ".join(misnamed)
                    + " in its options dictionary. Encode each as options.<name> in solver.controls. "
                    "The generic top-level tolerance tol is distinct from options.ftol or options.gtol."
                )
    for diagnostic in policy.checks:
        if (
            diagnostic.kind in {"diagnostic", "sensitivity"}
            and len(diagnostic.valid_outcomes) > 1
            and not diagnostic.decision_rule
        ):
            raise PolicyRejected(
                f"Check {diagnostic.id} has multiple scientific outcomes. Set its decision_rule to the "
                "exact predicate for each outcome, including threshold and sample. "
                "Use a numeric diagnostic result if no categorical threshold is justified."
            )
    for result in policy.results:
        validate_finite_test_tail(result)
        measures = result.measures or []
        wald = result.inference.wald if result.inference else None
        if wald is not None and wald.reporting_transform is None:
            raise PolicyRejected(
                f"Result {result.id} must declare how Wald inference moves from the fitted scale "
                "to reporting units. Set inference.wald.reporting_transform to identity or exponential."
            )
        if "count" in measures and not result.count_rule:
            raise PolicyRejected(
                f"Result {result.id} must state the exact population and arithmetic for count in result.count_rule."
            )
        if "standard_error" in measures and (
            result.inference is None or not result.inference.standard_error_rule
        ):
            raise PolicyRejected(
                f"Result {result.id} must seal the exact standard-error formula and divisor "
                "or degrees-of-freedom correction in inference.standard_error_rule."
            )
        if "degrees_of_freedom" in measures and (
            result.inference is None or not result.inference.degrees_of_freedom_rule
        ):
            raise PolicyRejected(
                f"Result {result.id} reports degrees_of_freedom. Seal its exact calculation "
                "in inference.degrees_of_freedom_rule."
            )
        if (
            "p_value" in measures and result.inference is not None
            and result.inference.wald is None and result.inference.test_calibration is None
        ):
            raise PolicyRejected(
                f"Result {result.id} reports a p-value outside the direct Wald contract. Give the exact "
                "statistic, null reference construction and tail formula in inference.test_calibration."
            )
