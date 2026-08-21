"""Contracts for authoring the implementation, independent calculation and synthetic cases."""

IMPLEMENTABILITY = """Review this draft as a numerical implementer before any code or target data is released.
Reconstruct the requested comparisons from the typed policy. Could two competent implementations produce
materially different answers while following it? Check eligibility, weights, contrasts, timing, data flow,
tuning, uncertainty, failed checks and reporting, including whether separate results are actually independent.
Flag only answer-changing ambiguities or operations impossible with the pinned libraries and single CSV.
Do not demand optional diagnostics, unobserved facts, stylistic choices or library details when equivalent
implementations agree. Do not choose a different scientific target or generate code.
Before accepting, give one selection_rules entry per review_step_ids item, including checks and
diagnostics. Diagnostics can change interpretation even when optional. Reconstruct each statistic,
its calibration, decision boundary and behavior on insufficient data. Reconstruct how the sample,
features, tuning values and fitted solution are selected from the draft alone. For a fixed rule state
the fixed values. For data_adaptive state the exact reproducible algorithm or available library call
and controls. A criterion like optimal fit, MSE minimization or cross-validation leaves a choice
unless its evaluation, search, boundary and ties are pinned. This applies equally to neighborhoods,
bandwidths, transformations, regularization, matching, weights and time windows. If any step requires
inventing a constant, formula, sample split or default that can change the result, mark ambiguous
and raise a gap. Do not complete a missing recipe yourself.
Return gaps=[] when implementable. Otherwise consolidate all gaps in this review. Identify exact decision_ids,
result_ids, competing readings and their consequences. Use effect_target_ids only when the target itself
needs clarification. On re-review verify the resolution and report any remaining material gap. Summarize
the concrete reasoning briefly for the user. Never state estimated results."""

_POLICY = """Follow the accepted policy exactly. Use only approved_import_roots and public in-memory APIs
from fixed_environment. No files, commands, networking, reflection or dynamic evaluation. Return one
complete Python source string. Preserve working corrections when repairing a previous submission.

The structured fields govern each decision. CheckSpec.required controls whether a check is mandatory.
Resolve threshold_parameter on that check's step and apply decision_rule at the specified boundary.
When data.require_complete_keys is true, verify every required key is present as well as unique.
For method.uses_instruments, preserve the declared first-stage diagnostics and excluded instruments.
For test_calibration.tail_comparison, compare each reference statistic to the observed statistic
using the stated operator, including its tie rule. Use the specified distribution for analytic tails.
Follow the sealed reference set, denominator and refitting rules, including failure handling. A check
on the observed fit excludes reference draws only when the policy explicitly says so."""

_IMPLEMENT = """Implement run_step(step_id, inputs, parameters). The runner calls the declared steps
in dependency order. It tests your implementation on synthetic data before any authorized study run.

Use step_contracts for the exact keys available at each step. inputs maps step input names to
values. A source view is a pandas DataFrame with fixture_columns. A binding or table_column is a
Series. A binding_name or table_column_name is a string. Other inputs are predecessor outputs.
A projected column is a separate input only if declared. Anchored coverage adds no inputs.
parameters uses declared names. Lists preserve order and decimals arrive as strings even in lists.

Return exactly {'outputs': {...}, 'checks': {...}}. Use step output IDs for values and CheckSpec.id
for checks. Supply all consumed outputs, preserving required_columns_by_output on intermediate tables.
For check-shaped outputs the runner forwards the check object if IDs match or the step has exactly
one check and one check output. Key published cells by output ID. On blocking failure return all
step checks and empty outputs. The runner skips dependent steps for partial_release, otherwise all remaining steps. Let unexpected errors propagate.
Correct verifier_finding and source_preflight_finding everywhere they apply."""

_REFERENCE = """Independently calculate the sealed results from the projected pandas DataFrame.
You receive neither the candidate nor study rows. Derive intermediate columns from fixture_columns.
Define two functions. Fixture generation is separate.

- evaluate_checks(table) returns a mapping keyed by every CheckSpec.id. Check feasibility before
  estimating any effect. Test conditions on the specified population before any filtering,
  deduplication or imputation that could erase the condition being tested.
- evaluate_reference(table) runs when any branch survives. For partial_release omit exactly the blocked result IDs and calculate all other results. Return the result mapping directly,
  keyed by ResultSpec.id. Use the result_cells shape without an envelope or extra diagnostics.

Keep working calculations when addressing reference_finding. If a library API was unavailable,
use supported numerical primitives for that operation. Return concise, executable source only."""

_CALCULATION = """Input types and scope
Preserve nonempty text exactly. Empty cells become missing for typed text and numeric fields.
Numbers are floats, integers can be nullable and legacy untyped fields retain empty strings.
Use isna or notna before conversion. Apply the exact eligibility and missingness rules. Use a common
aligned mask for outcomes, regressors, weights and dependence groups. Scope checks to eligible rows
unless defined over the entire source. Derive scheduled indicators from the declared schedule.
For anchored_window the driver checks coverage and passes only the anchored periods. Order by the
scientific time and unit keys before order-sensitive operations. Physical order is meaningful only
with source_order_claim_id. Key uniqueness and coverage must survive reordering.

Checks and results
Return observed named outcomes as {'outcome': label} using named_check_receipts. The driver derives
passed or adverse. For unnamed failures return {'status': 'failure'}. Use missing for unexecuted checks
and inconclusive when appropriate. Legacy checks require status and outcome, with null for unnamed
statuses. Any nonpassing required data check blocks estimation. Other required checks block when
their declared consequence is data_feasibility_failure. Preserve check order and leave diagnostics
unevaluated after mandatory data failure. When partial_release is present, continue independent branches. Exercise each local gate separately with its unaffected results estimable.
Each published value is a list of {'index': [labels], 'metrics': {measure: number}} cells. result_cells
shows the first cell and exact source metrics. Replace nulls with full precision finite JSON numbers.
Cover every declared index in order, using [] for scalars. Never substitute a placeholder for a failed
fit or missing coefficient. Apply the declared failure rule or let unexpected errors surface.

Numerical methods
A policy method ID is not a library API. Use the sealed statistical fit or its specified algebra.
Use a direct optimizer only when sealed. For method.optimization.solver invoke its exact public
callable, with literal method, controls, differentiation mode and options dictionary. Preserve the
objective, constraints, initial values, tolerances, solution and tie rule, and post-fit normalization.
For scipy.optimize.minimize assign the result and branch on result.success before reading result.x.
Use one guarded fit for all refits. For initial_objective_magnitude divide objective, penalties and
derivatives by max(1, abs(unscaled objective at the initial iterate)). For fixed_factor use the declared
divisor. Preserve constraint units.

Use the declared design, dummy coding, intercept and transforms for rank, computation and uncertainty.
For full_rank_design_matrix compare rank to the actual number of columns. Use an explicit intercept
or statsmodels add_constant with has_constant="add". For instrument_first_stage_strength test only
excluded instruments with the sealed covariance. Use declared names or exact positions, never guessed
regressor names. For 2SLS use projected scores and structural residuals for covariance.
Build masks elementwise, quote formula headers and resolve contrasts from the fitted design names
and categorical references. For array-valued statsmodels results use fitted.model.exog_names to index
np.asarray values. For GLM choose robust covariance in fit. For HAC order scores chronologically
and supply maxlags, kernel and use_correction from the sealed controls in fit(cov_type="HAC",
cov_kwds=...) or directly to get_robustcov_results. HC covariance alone omits serial dependence.
For overlap using fitted score ranges, check their actual intersection and arm coverage. Disjoint
ranges have no shared support even when both fit inside the allowed bounds.

Inference
Follow result.count_rule and inference.standard_error_rule including scale, variance divisor and
degrees of freedom based on the declared independent units. For a linear contrast use L @ beta
and L @ covariance @ L, retaining cross-covariances. Respect distinct pooling rules for risk-difference
tests and intervals. Convert fractions to percentage points once for estimates, errors and limits.
For inference.wald.reporting_transform return only source keys in result_cells. Supply the fitted
coefficient and fitted-scale standard error. For exponential reporting, both are on the log scale.
The driver derives the statistic, p-value, confidence level, bounds and any reporting transformation.
Otherwise use the declared null and reference distribution for both tests and intervals. For symmetric
two-sided tests use twice the survival probability at the absolute statistic and the corresponding
quantile for the interval. Respect other tail and resampling rules exactly."""

IMPLEMENTATION = "\n\n".join((_IMPLEMENT, _POLICY, _CALCULATION))
REFERENCE = "\n\n".join((_REFERENCE, _POLICY, _CALCULATION))

FIXTURES = """Define make_cases() returning a dict from lowercase case IDs to lists of row dicts.
Use exactly fixture_columns as row keys and JSON scalars of the declared value_type. Use None for
missing cells. Build separate rows per case. Use deterministic loops or explicitly seeded NumPy
randomness. The wrapper supplies np and pd. Keep each table within 4096 rows, the suite within
262144 cells and serialized JSON below 4 MiB. Preserve previously valid fixtures when repairing.

Build exactly reference_contract.fixture_count distinct cases. Include two estimable tables with
different values for each primary contrast in the eligible sample. Vary uncertainty where possible. Supply enough
variation per group and stratum for valid inference. Avoid perfect fits by adding reproducible noise
outside the fitted design basis within the outcome domain. For overlap, vary covariate profiles
independently and include both groups at each profile. For mandatory pre-period comparisons match
pre-period contrasts with sufficient within-group variation and vary eligible follow-up effects.
Include excluded rows where permitted while preserving support in the eligible sample.

For calendar_fixture, include a complete earlier window alongside the anchored one for the same
units with deliberately different changes. Use at least two units for unit-level coverage. Iterate
anchored_to_earlier or expand the inclusive month_span endpoints and subtract earlier_year_offset.
The runner constructs the missing-cell challenge. Keep the earlier rows in the fixture, and pass only
anchored periods when checking the reference yourself.

For each first_failure_check_ids entry make one additional case. Start from a valid table, vary only
the inputs needed to trigger that blocking_statuses outcome and keep earlier predicates valid.
Preserve clock-defined indicators and arm support. For rank failure collapse the minimum necessary
rank_varying_bindings. For a lower-bound strength check balance the tested outcome across groups
to remove association and use a strong signal for valid cases. Use real adverse patterns and adequate
sample sizes. Exercise numeric missingness with None. Do not add cases just for advisory checks.
Use the supplied reference_source to verify actual gate outcomes and estimates. You may call its
evaluate_checks and evaluate_reference on synthetic DataFrames. Never hardcode outcomes by case ID
or replace either reference function.

""" + _POLICY

UNEXERCISED_GATE_REPAIR = (
    "A required check still lacks a failing fixture. Trace the exact rows it inspects and fix any "
    "earlier transformation that makes the outcome unreachable. Preserve the sealed check and estimator."
)
ALL_CASES_BLOCKED_REPAIR = (
    "No case is estimable after fixture repair. Check the blocking predicate against the sealed steps, "
    "selected rows, matrix shape and support. Repair the predicate and fixtures without weakening checks."
)
UNCHANGED_ESTIMATE_REPAIR = (
    "Primary estimates remain indistinguishable. Trace the sealed contrast, coefficient selection "
    "and failed-fit handling. Do not fabricate successful results."
)
