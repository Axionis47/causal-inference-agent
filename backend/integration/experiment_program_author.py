"""Independent model tasks for policy implementation and synthetic verification."""

from textwrap import indent

from backend.analysis_run.design import RESPONSE_LIMIT_REPAIR
from backend.analysis_run.design_contracts import CodingHandoff
from backend.analysis_run.design_ports import DesignProviderUnavailable
from backend.analysis_run.policy import (
    ResultSpec,
    ScientificPolicy,
    anchored_parameters,
    expand_anchored_labels,
)
from backend.analysis_run.program_contracts import (
    PROGRAM_LIBRARIES,
    CheckStatus,
    ProgramInvalid,
    ProgramSubmission,
    ReferenceSubmission,
    blocks_estimation,
    validate_source,
)
from backend.integration.experiment_design import VertexDesign

_STEP_INTERFACE = """Implement a Python module defining run_step(step_id, inputs, parameters).
The runner calls the exact declared steps in dependency order. inputs is a dict keyed by the
step's input names. The runner applies each binding's declared value_type. Typed text retains
exact nonempty labels and represents empty cells as missing. Integer columns are pandas integers,
nullable if needed. Number columns are floats with NaN for empty cells. Check typed missing values
with isna or notna before converting or formatting labels. Legacy untyped columns retain empty
strings. A source view is a pandas DataFrame
with the projected binding IDs. Preserve these types across transformations and comparisons.
An input with access="binding_name" is the binding's string label. An ordinary binding input is a
pandas Series. Use .name when you need its label, and use the Series itself for arithmetic,
comparison, uniqueness, or masking.
An input with access="table_column" is a Series from the named column in its declared table.
With access="table_column_name", it is the selected column's string label.
Implement the sealed eligibility and missingness rules before handing input to a library.
When the policy drops incomplete rows, use one common row mask for the outcome, regressors,
weights and dependence groups. Build all aligned arrays from the same selected rows and in
the same order. Do not let a library silently drop rows from only some of its arguments.
Other inputs are outputs from earlier steps. parameters is keyed by the declared parameter
names. List parameters arrive as Python lists in the declared order. Decimal values arrive as
strings, including inside lists. Use only the supplied inputs and parameters.
Use step_contracts as the exact available key map for each step. A projected column exists
inside a source DataFrame and is also a top-level input only when the step declares it.
Select a named column from the correct current DataFrame. Anchored coverage does not inject
any extra inputs. A table output must retain the required_columns_by_output entries.

Return a dict with exactly 'outputs' and 'checks'. outputs maps the step's declared output IDs
to their evaluated values. Every output used by a later step or a published result is required.
Use each CheckSpec.id as its key in checks, including when that check also has a step output.
An intermediate value may be a pandas table, a Series or another in-memory object. A published value is a list of cells, each with 'index' (the declared dimension labels in order,
or an empty list for a scalar) and 'metrics' (a flat mapping of finite numeric measures). Allowed
metric keys are estimate, value, standard_error, statistic, p_value, lower, upper, confidence_level,
degrees_of_freedom and count. Return plain JSON numbers in published measures.
For each ResultSpec, return exactly the source measure keys shown in result_cells at every declared index.
result_cells maps each published output ID to a list of example result cells.
Each list shows the shape and source metric keys for the first cell. Use those source keys
even when the public result declares additional values that the driver derives.
Replace every example number with the computed value and include every declared index.
Use full precision for every numeric output. Round only if the scientific policy requires it.

For a check with adverse_outcomes, return only {'outcome': <label from valid_outcomes>} for an observed
named outcome. The runner derives passed or adverse from that label. If the check fails and has no
adverse label, return {'status': 'failure'}. Use status missing or inconclusive when appropriate.
For a legacy check, return both status and outcome, with a named outcome for passed or adverse
and null outcome for any other status. A required data check that
does not pass stops estimation. A required
check also stops estimation when its declared consequence is data_feasibility_failure. When this step
blocks estimation, return its checks and an empty outputs mapping. Include the ID of every
check the step declares. Use {"status": "missing"} for a check that was not executed after an
earlier blocking failure. For a mandatory data failure, diagnostics in the same step remain
unevaluated. Put an independently scoped diagnostic in its own operation. Keep checks in the
decision order established by the policy. The runner owns applying the
declared consequences, file handling and publishing results. Get output IDs from step.outputs
and check IDs from policy.checks. For an output shaped as a check, the runner forwards the
check object when the output has the same ID or the step declares exactly one check and one
check output. Where a check causes
a feasibility failure the runner will withhold any outputs and skip the remaining steps.
Let unexpected numerical or library errors reach the runner. An empty outputs object cannot
stand in for a consumed value unless a declared feasibility check has blocked estimation.
Use a recorded value or a derived transformation according to the sealed step. When the policy
derives an indicator from a documented schedule, both calculations derive it from that schedule.
Never substitute the raw indicator for the specified transformation. Use each check only for its
sealed sample, operation and decision_rule. Input to a program,
including the independent check function, can contain rows outside the eligible analysis
subset. Unless the check expressly validates the entire source, apply the sealed eligibility
filters before counting keys, assessing temporal coverage or evaluating a diagnostic. A row
excluded by the policy does not invalidate coverage inside the included scope. Where a
labeled outcome uses a numeric threshold, apply the exact declared threshold and comparison.
For a finite reference set, include
every unit or draw selected by its own rules. A diagnostic for the observed fit is not a rule
for dropping reference draws unless the policy expressly assigns it that role.
For anchored_window policies, the trusted driver checks the exact declared period coverage and
passes only those periods to your source. Compute based on the exact labels supplied in parameters.
Derive time order from the sealed period values. For order-sensitive reductions and optimization,
align and order inputs by the declared scientific keys. For keyed tables, assess uniqueness and
key coverage regardless of physical row order. Establish chronological order from the actual time
field before a time-series calculation. Preserve physical source row order only when the policy
binds its documented scientific meaning through source_order_claim_id.

Implement the exact scientific policy. Preserve its target, eligibility, operations, checks,
estimators and inference. No file access, commands, network, reflection or dynamic evaluation.
Use only the approved_import_roots listed in the payload, including for standard-library modules.
Use a provided package's public API for calendar operations when standalone date modules are
unavailable. Return one complete source string in the typed response."""

_OPTIMIZATION_INTERFACE = """When a method specifies a pinned statistical fit and has no optimization solver record, use
that fit's public API or the stated closed-form calculation. Do not add a separate direct
optimizer for OLS or GLM solely because the library fits an objective internally.
For every exact method.optimization.solver, invoke the named public callable directly. Copy
the method and scalar controls literally into that call. Use an explicit dictionary literal for
options with exactly the declared keys. Supply the sealed differentiation mode, including an
analytic callback where specified. Keep numerical_recipe authoritative for the objective,
constraint callbacks, initialization, normalization and failure handling. For scipy.optimize.minimize,
put the call, the convergence guard, and coefficient extraction in one reusable fitting
function whenever refitting the same estimator. The guard has this shape:
    result = minimize(objective, initial, ...)
    if not result.success:
        raise ValueError("The required optimization did not converge.")
    return result.x
Use the exact sealed arguments in place of the ellipsis. If the policy specifies a different
failure disposition, implement it in the guarded branch. Check the named OptimizeResult before
reading its coefficients on every path. Use the same configuration for the original fit and
every eligible reference fit.
Use the sealed optimization.scaling rule. For initial_objective_magnitude, evaluate the unscaled objective
at the same initial iterate and divide the objective and derivatives by max(1, abs(value)).
Scale any penalty with the rest of the objective. Keep feasibility constraints in their sealed
units. For fixed_factor, use the exact declared divisor."""

_IMPLEMENT = """Write the implementation for the accepted scientific policy.
Your source will run on private synthetic cases and then on the frozen study only if verified.
Derive each operation from its definition and explicit policy parameters, without introducing
new analysis choices. Use public APIs from the pinned package versions. When the policy declares optimization, match
its exact objective and constraints, solution selection, initialization, derivative convention,
numerical tolerances, and post-fit projection or normalization. Access a numerical optimizer only
for a sealed optimization step.
A statistical method
name or policy operation ID does not imply that the library exports a matching class or supports
the declared covariance option. If the API is uncertain, implement the sealed algebra with
supported numerical primitives. For tail probabilities use a numerically stable survival function rather than
subtracting a CDF from 1. Correct a rejected program using the verifier finding, when present.
If source_preflight_finding is present, correct it at the reported line. Check the rest of the
program for the same defect and preserve earlier preflight and independent verifier corrections.
Keep the source readable without repeating the policy in long comments. For several distinct
steps, focused calculation functions can share a short run_step dispatcher. Ensure each dispatch
returns exactly the required outputs and checks objects."""

_REGRESSION_INTERFACE = """For serial_covariance=hac, use the sealed hac_lags, hac_kernel, and hac_small_sample.
Apply them to fitted model scores in calendar order. In statsmodels fit(cov_type="HAC",
cov_kwds=...), specify maxlags, kernel, and use_correction in cov_kwds. If using the result's
get_robustcov_results instead, pass those as direct keyword arguments. HC0 and HC1 compute
row-robust variances without serial covariance.
For full_rank_design_matrix, assemble the exact design and compare matrix rank with the
actual design column count. Include the specified intercept, dummy coding, and transforms.
When using statsmodels add_constant, pass has_constant="add" so a constant predictor cannot
silently replace the intercept. Alternatively add an explicit ones column. Use the same design
for rank, calculation and uncertainty. Derive rank and degrees of freedom from the fit and
eligible inputs.
For instrument_first_stage_strength, test only the declared excluded instrument terms
using the first-stage covariance specified by the policy. Use named design columns or build
the restriction from their positions. Statsmodels names ndarray columns automatically.
A guessed name such as x2 can test a covariate instead of the instrument.
A statsmodels fit made by get_robustcov_results can return array
parameters, standard errors, and test values, even when the original fit used named columns.
For statsmodels GLM, request the sealed robust covariance in fit(cov_type=..., cov_kwds=...).
GLMResults does not expose the public get_robustcov_results method used by OLS. Use the
selected fit's coefficients and covariance in the policy's inference calculation.
Resolve the named coefficient once using fitted.model.exog_names, then use that position in arrays
made with np.asarray. Use `maxlags` for the statsmodels HAC lag argument. Keep the covariance
groups aligned to the exact rows entering the fit. For a formula interaction, find the actual
design-matrix name or compute the declared linear contrast from its component columns. Formula
libraries can change the order of variable names in interaction terms. Never substitute a
zero coefficient or a default result when a named contrast is absent.
Build row-wise masks and interaction columns in the DataFrame before fitting, with
elementwise comparisons and an explicit design column for each contrast. Pandas Series
need elementwise conjunction, even when a policy expresses the predicate in formula notation.
For formula libraries, quote nonidentifier headers such as names containing dots, or rename
the exact inputs to safe local labels. Preserve the fitted row order and categorical references."""

_CONDITIONAL_SUPPORT = """For an overlap diagnostic after covariate adjustment, preserve the
sealed cross-group assessment. If using fitted propensity-score ranges, evaluate their
actual intersection and the specified coverage by arm. Disjoint arm ranges provide no
shared support even when both lie entirely inside prespecified score bounds. If the
policy cannot resolve the check from the fitted values, return its declared inconclusive
outcome. When a later diagnostic needs intermediate values, use its declared inputs
and keep published result cells within their exact index and measure schema."""

_RESULT_ARITHMETIC = """For each result, apply the sealed result units and inference as part of
the calculation. Use result.count_rule to count the declared rows, units or draws. Apply
inference.standard_error_rule with the exact declared scale and variance divisor. Avoid
substituting one count for another or a library's default degrees-of-freedom correction.
When inference.wald.reporting_transform is present, output the exact source keys in result_cells.
The driver derives the Wald statistic, p-value, confidence level and bounds from the sealed
formula fields. Supply the fitted estimate and its fitted-scale standard error. For exponential
reporting, supply the log coefficient and its log-scale standard error. The driver exponentiates
the estimate and limits, calculates the delta-method standard error, and leaves test statistics
and p-values on the working scale. Do not transform the inputs to this calculation. If the policy computes a contrast between fractions and reports percentage
points, multiply the estimate, standard error and interval endpoints by 100 once. Preserve the
test statistic and p-value. Use the same scale for the estimate, inference quantities and null.
Compute probabilities and interval endpoints from the sealed reference distribution, rather than
using fitted pvalues or conf_int accessors for a regression. Derive the declared degrees of freedom
from the fitted sample and independent units as specified. Inference degrees of freedom can differ
from residual degrees of freedom, especially with clustering. For a declared two-sided test with
a symmetric reference, form the statistic from the estimate, sealed null and standard error, use
twice the survival function at its absolute value, and form a symmetric interval with the quantile
of the same distribution. For one-sided, asymmetric or resampling inference, follow the declared
tail and interval construction. For a fixed linear contrast of regression coefficients, compute
the estimate as L @ beta and its variance as L @ covariance @ L. Use coefficient names from
the fitted design to build L. Retain cross-covariances. For a binary risk-difference test, calculate
the interval and test variances from the separately declared rules, which may use different pooling.
For 2SLS, construct covariance with structural residuals and projected scores. Ordinary second-stage
OLS covariance computed from fitted-treatment residuals is a different procedure."""

class FixtureProgram(ProgramSubmission):
    """Generate synthetic tables to challenge the independent calculations."""


_FIXTURES = """Write the synthetic fixture generator for the accepted scientific policy.
Return just the source string in the structured response. Define make_cases() to generate the
synthetic suite in the isolated runtime. It returns a dict of case IDs to lists of row dicts.
Each row must have exactly the fixture_columns as keys and JSON scalar values. Use loops to
build complete panels, offset repeated observations, and vary effects reproducibly. Use
distinct tables with at most 4096 rows each and 262144 cells overall. Use deterministic data.
Keep the suite's serialized JSON below 4 MiB to fit the sandbox receipt. For wide tables use
only as many rows as the estimator and checks need and round generated continuous values
to a useful precision before returning the rows.
Use None for missing fixture cells. Do not use NaN, pandas NA, arrays, or timestamp objects.
Include two valid tables with distinct primary effect estimates and enough variation to fit the
declared estimator and inference. Give each group or stratum enough rows. Vary the underlying
uncertainty where the procedure permits it so an incorrect variance, null, or reference rule can
produce a different answer. Avoid rank-deficient fits and undefined test statistics.
Generate reproducible outcome variation outside the fitted mean basis. A perfectly fitted
deterministic trend, seasonality and intervention combination produces an unresolved residual
variance and is unsuitable for an ordinary Wald fixture. Add fixed-seed variation at the
observation level while preserving any declared outcome domain and study constraints.
When a valid case needs well-overlapped groups in many covariates, assign both groups at each of
many covariate profiles, each with distinct row identities. Vary the profiles independently
enough to make the adjustment matrix full rank. Use actual imbalance for the adverse case.
For a calendar-anchored rollout, include a complete earlier window with deliberately different
changes alongside the complete anchored window in a valid case. For a unit-level calendar
panel, include at least two units per period. The trusted runner obtains the missing-cell
challenge directly from the complete fixture.
For calendar_fixture, either iterate anchored_to_earlier or expand the two inclusive month_span
endpoints with a monthly period range and subtract earlier_year_offset years from each month.
Generate one earlier row per label and unit. A month_span method parameter remains two
endpoints in generated source; the sandbox driver projects every month in the span.
For each first_failure_check_ids entry, start from a valid generated table and alter the specific
inputs that its actual calculation checks. Use blocking_statuses to distinguish a diagnostic
warning from a status that withholds all target estimates. A changed result label alone does
not cover a blocking check. For a blocking full-rank check, use the sealed
rank_varying_bindings and collapse only as much named predictor variation as is needed to
create the rank failure while preserving earlier gates.
Preserve any policy indicator defined as a function of the clock as well as both arms when
earlier checks require them. Make the real calculation of the intended check fail.
Keep all predicates of earlier checks valid, including panel coverage, keys, and required arms.
For a threshold or test, use an unmistakably adverse pattern and sample size and make sure
the declared adverse outcome is produced. Do not hardcode check outcomes by case name. Honor each
fixed study constraint except the specific condition that the failure case exercises. Keep each
nonempty cell within the binding's declared value_type, including in failure cases.
A malformed numeric token fails at typed input admission before evaluate_checks runs. To exercise
a completeness gate on a numeric field, use None for a missing cell. Generate each case with
its own row dictionaries so a mutation in a failure case cannot modify a valid case.
Before returning, work through each failure fixture against the same evaluate_checks calculation.
Check whether it actually crosses the sealed threshold and no earlier required check blocks it.
For a required lower-bound strength test, make the tested association exactly zero where possible
by balancing the tested outcome across the compared groups in its adverse fixture. Put a strong
signal in the valid fixtures and verify that they pass using the declared calculation. Preserve
eligible rows and support.
For valid fixtures with a mandatory pre-period comparison, construct the eligible groups to have
matching pre-period contrasts while retaining enough within-group variation to fit the diagnostic.
Verify the exact check result and vary the target contrast in the eligible follow-up periods.
If the policy explicitly allows some source rows to be excluded, include excluded rows
in a valid fixture when the declared roster permits them. Use rows outside the eligible period
window, group or completeness rule. Preserve valid support and check outcomes inside the
analysis subset. An invalid record in the eligible subset should still exercise its own failure
case. Do not introduce a new inclusion or exclusion rule for the fixtures.
The supplied reference_source defines the checks and calculations separately. Use it to verify
that the rows you construct exercise the needed branch. You may call its evaluate_checks and
evaluate_reference with a synthetic pandas DataFrame. For each valid fixture, exercise the
actual requested contrast inside the eligible sample. Vary the treatment response itself
across the two valid fixtures and check that their primary estimates differ. For an anchored
policy, select the exact anchored periods when checking a reference that sees only that
window. Keep the earlier rows in the fixture itself.
Return exactly reference_contract.fixture_count cases. That means two estimable tables plus one
table for each first_failure_check_ids entry. Do not add cases just for advisory checks.
Use only the approved_import_roots and public in-memory APIs. The wrapper provides NumPy
as np and pandas as pd. For random-looking fixture variation use deterministic loops or
np.random.default_rng with an explicit seed.
Preserve previously valid fixtures
when addressing a verification finding. The returned source defines make_cases and any helpers it
needs, without reproducing or replacing evaluate_checks or evaluate_reference."""

_ORACLE = """Implement the independent calculation for the accepted scientific policy.
Return just the source string in the structured response. Define two functions over the same
projected pandas DataFrame:
- evaluate_checks(table) returns a mapping from every CheckSpec.id in check_ids to its check. Report
  {'outcome': <declared label>} for named checks, or use {'status': 'failure'} for unnamed
  failures. Always return every check ID, including when a required check blocks estimation.
  Mark downstream checks as missing when an earlier feasibility gate blocks them.
  Required feasibility checks must run before computing the effect. Test all declared choices.
  Evaluate each condition on the population it is meant to inspect. Establish that a required
  failure can occur on otherwise eligible inputs. In particular run a gate over the condition
  before any filter, imputation or deduplication that would erase the evidence of that condition,
  when the check is defined on the data preceding selection or cleaning.
- evaluate_reference(table) returns only the mapping from ResultSpec.id to its calculation.
  The runner calls it only if the feasibility rules pass. Every result is a list of
  {'index': [<exact labels>], 'metrics': {<declared measures>}} cells. For a scalar use one
  cell with index []. Use exactly the measure keys listed for that result in result_measures.
  Do not add an envelope, diagnostics, counts, or an interval unless declared. Keep values finite.
  Compute each estimator and inference procedure as sealed, using the supplied parameters.
  Shape examples use null markers for values, never substitutes for a calculation. Do not catch a
  failed fit or missing coefficient and emit placeholder metrics. Let unexpected errors surface
  so verification can repair them. Use the policy's named feasibility check for planned failures.
result_cells is the exact mapping returned by evaluate_reference, with an example of the first
cell per result. Its values are lists directly. Fill every cell and return full precision.
For checks with adverse outcomes, copy the receipt structure from named_check_receipts
and choose the outcome based on the calculation. Do not add a status to those receipts.

Number columns are float64 and integer columns may be nullable. Typed text values retain exact
nonempty source labels and use pandas missing values for empty cells. Use isna or notna before
converting labels to strings. Legacy untyped fields retain empty strings. Use only the available libraries.
The table starts with only the fixture_columns. If the policy uses a derived column or an
intermediate table, compute it from the original columns before using it in either function.
The reference does not receive Coding's step outputs. Fixture generation is a separate task.
Use public APIs that exist in the pinned libraries. The policy method identifier is not a
library import path. If a specialist method has no supported public API, implement its specified
algebra using NumPy and SciPy. Omit speculative or heuristic substitutes for the declared
computation. For a sealed optimization, use its objective, tie rule, solver and derivative
convention exactly. Independently write the implementation of that same specification.
Use the sealed unit and period keys to align arrays and define their reduction order.
Sort an unordered panel by those keys before an order-sensitive fit or resampling step.
Check uniqueness and coverage independent of the order of rows. A scientific time series is
ordered by its time key, even if the source rows arrive in a different order.
Use the sealed tie rule. If a required fit fails, surface the failure or apply a prespecified
rule that covers it. A failed fit does not remove that unit from the reference set by itself.
This task has no study rows or candidate code.
If a previous reference failed, fix the latest finding and preserve valid parts of the submission.
Keep earlier failures addressed as well. After an unavailable module or attribute, use known
numeric primitives for that operation so a later revision does not reintroduce the API failure.
Use the supplied source line to locate a wrong attribute, and preserve other working library calls.
Implement each check's exact decision_rule using its sealed named threshold where present.
A metric name or descriptive bound is insufficient to choose a cutoff.
Apply feasibility checks to the exact declared population. A threshold on the observed fit only
screens reference draws if their own eligibility rule specifies that threshold. Honor the sealed
reference-set cardinality, denominator and tie rule. When inference.test_calibration is present,
use its statistic, exact per-draw refitting rule and tail formula.
For the independent calculation, output only executable Python. Omit comments, discussion,
docstrings and inactive alternatives. If a sealed calculation is complex, implement it in concise
functions using the allowed primitives without replacing the declared rule. Preserve the exact outputs."""

_FIXTURE_BOUNDARY = "\n\n# Synthetic fixture generator\n"
_CHECK_FAILURE_STATUSES: tuple[CheckStatus, ...] = ("failure", "missing", "inconclusive", "adverse")
_UNEXERCISED_GATE = "The independent suite did not exercise failure of required feasibility check "
_UNCHANGED_ESTIMATE = "The independent suite needs two estimable answers with different primary values."
_ALL_CASES_BLOCKED = "The independent suite needs two distinct, estimable aggregate answers."
_FIXTURE_FINDINGS = (
    "Synthetic cases ", _ALL_CASES_BLOCKED,
    _UNCHANGED_ESTIMATE, _UNEXERCISED_GATE,
    "Include an estimable calendar-anchored case ", "Include a case that fails anchored coverage ",
)


def _ask_for_source[T: ProgramSubmission](
    model: VertexDesign, schema: type[T], instruction: str, payload: dict[str, object], limit: int,
) -> T:
    try:
        return model.ask(schema, instruction, payload, max_output_tokens=limit)
    except DesignProviderUnavailable as error:
        if str(error) != RESPONSE_LIMIT_REPAIR:
            raise
    return model.ask(
        schema, instruction, {**payload, "last_rejection": RESPONSE_LIMIT_REPAIR},
        max_output_tokens=min(32_768, limit + 8192),
    )


def _source_text(source: str) -> str:
    """Remove a single presentation wrapper while preserving the code itself."""
    lines = source.strip().splitlines()
    if len(lines) > 2 and lines[0].lower() in {"```", "```py", "```python"} and lines[-1] == "```":
        return "\n".join(lines[1:-1]) + "\n"
    return source


def _allows_source(
    source: str, library_roots: frozenset[str], *, fixtures: bool = False, policy: ScientificPolicy | None = None,
) -> bool:
    try:
        validate_source(source, oracle=True, fixtures=fixtures, library_roots=library_roots, policy=policy)
    except ProgramInvalid:
        return False
    return True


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


def implement(
    handoff: CodingHandoff, *, previous_source: str | None = None, finding: str | None = None,
) -> str:
    policy = handoff.policy.scientific_policy
    payload = _payload(handoff)
    payload["step_contracts"] = _step_contracts(policy)
    if finding is not None:
        payload.update(previous_source=previous_source, verifier_finding=finding)
    model = VertexDesign()

    def generate() -> str:
        response = _ask_for_source(
            model, ProgramSubmission,
            "\n\n".join((_IMPLEMENT, _STEP_INTERFACE, _OPTIMIZATION_INTERFACE, _CONDITIONAL_SUPPORT,
                         _REGRESSION_INTERFACE, _RESULT_ARITHMETIC)),
            payload, 24_576,
        )
        return _source_text(response.source)

    findings: list[str] = []
    source = generate()
    for _ in range(2):
        try:
            validate_source(source, policy=policy)
        except ProgramInvalid as error:
            finding_text = str(error)
            if finding_text not in findings:
                findings.append(finding_text)
            payload.update(
                previous_source=source, source_preflight_finding=finding_text,
                earlier_source_preflight_findings=[finding for finding in findings if finding != finding_text],
            )
            source = generate()
        else:
            return source
    validate_source(source, policy=policy)
    return source


def independently_verify(
    handoff: CodingHandoff, finding: str | None = None, previous: ReferenceSubmission | None = None,
    *, library_roots: frozenset[str] = PROGRAM_LIBRARIES,
) -> ReferenceSubmission:
    payload = _payload(handoff, reference=True)
    payload["approved_import_roots"] = sorted(library_roots)
    if finding:
        payload["reference_finding"] = finding
    policy = handoff.policy.scientific_policy
    from backend.integration.experiment_program_runtime import _MONTH, _feasibility_checks

    required = _feasibility_checks(policy)
    failure_ids = [check.id for check in required]
    reference_contract = {
        "fixture_count": 2 + len(failure_ids),
        "first_failure_check_ids": failure_ids,
        "result_ids": [result.id for result in policy.results],
        "result_measures": {result.id: _source_measures(result) for result in policy.results if result.measures is not None},
        "checks": [
            {"id": check.id, "valid_outcomes": check.valid_outcomes, "adverse_outcomes": check.adverse_outcomes,
             "required": check.required, "kind": check.kind,
             "blocking_statuses": [status for status in _CHECK_FAILURE_STATUSES if blocks_estimation(check, status)]}
            for check in policy.checks
        ],
    }
    payload["reference_contract"] = reference_contract
    window = policy.data.anchored_window
    parameters = anchored_parameters(policy) if window is not None else None
    if window is not None and parameters is not None:
        periods, _ = parameters
        labels = [str(label) for label in expand_anchored_labels(periods)] if (
            periods.kind in {"text_list", "month_span"}
        ) else []
        if labels and all(_MONTH.fullmatch(label) for label in labels):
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
    previous_reference, marker, previous_fixture = (previous.source if previous else "").partition(_FIXTURE_BOUNDARY)
    if marker and not _allows_source(previous_reference, library_roots):
        previous_reference = ""
    fixture_same_runtime = bool(previous_fixture) and _allows_source(
        "def evaluate_reference(table):\n    return {}\n" + previous_fixture, library_roots, fixtures=True,
    )
    model = VertexDesign()
    repair_fixtures_only = finding and (finding.startswith(_FIXTURE_FINDINGS) or (
        finding.startswith("Remove unapproved imports ") and not fixture_same_runtime
    ))
    latest_finding = finding.splitlines()[0] if finding else ""
    if finding and finding.splitlines().count(latest_finding) > 1:
        if latest_finding.startswith(_UNEXERCISED_GATE):
            repair_fixtures_only = False
            payload["reference_repair_focus"] = (
                "The same required check still has no failing fixture after a fixture repair. "
                "Trace the check from the policy to the exact rows it inspects. Look for earlier "
                "transformations that make this outcome unreachable. Keep the sealed check and "
                "estimator unchanged while fixing the independent calculation."
            )
        elif latest_finding.startswith(_ALL_CASES_BLOCKED):
            repair_fixtures_only = False
            payload["reference_repair_focus"] = (
                "No estimable case survived a fixture repair. Reconstruct the reported blocking predicate "
                "from the sealed steps. Inspect the selected rows, matrix shape, support and each check outcome. "
                "Correct discrepancies between the predicate and the policy, then regenerate its test fixtures. "
                "Preserve the estimator and keep the required blocking check."
            )
        elif latest_finding == _UNCHANGED_ESTIMATE:
            repair_fixtures_only = False
            payload["reference_repair_focus"] = (
                "Changing fixtures still gives indistinguishable primary estimates. Trace the "
                "sealed contrast through the fit and returned cells. Check coefficient selection "
                "and missing-coefficient or failed-fit fallbacks. Do not fabricate successful results."
            )
    if marker and previous_reference and repair_fixtures_only:
        # The verifier already ran the reference calculation. Change the table
        # needed to qualify the suite without regenerating the formulas.
        reference = previous_reference
    else:
        reference_payload = {**payload, **({"previous_reference": previous_reference} if previous_reference else {})}
        response = _ask_for_source(
            model, ReferenceSubmission,
            "\n\n".join((_ORACLE, _OPTIMIZATION_INTERFACE, _REGRESSION_INTERFACE,
                         _CONDITIONAL_SUPPORT, _RESULT_ARITHMETIC)),
            reference_payload, 16_384,
        )
        reference = _source_text(response.source)
        if response.cases is not None or not _allows_source(reference, library_roots, policy=policy):
            return response.model_copy(update={"source": reference})
    fixture_payload = {**payload, "reference_source": reference}
    if fixture_same_runtime:
        fixture_payload["previous_fixture_wrapper"] = previous_fixture
    fixtures = _source_text(_ask_for_source(model, FixtureProgram, _FIXTURES, fixture_payload, 12_288).source)
    # Lexical scope keeps fixture helpers and imports separate from the exact
    # independent calculation exercised by the enforcement driver.
    wrapped = ("def make_cases():\n    import numpy as np\n    import pandas as pd\n"
               + indent(fixtures, "    ") + "\n    return make_cases()\n")
    return ReferenceSubmission(source=reference + _FIXTURE_BOUNDARY + wrapped)
