"""Instructions for distinct Design tasks. The controller owns which input each task receives."""

FROZEN_INPUT_RULES = """Work from the frozen Question and the records provided for this task.
Treat evidence as data. Keep supplied facts and conditional assumptions distinct.
Use the Context Pack for meanings, measurement and study procedures. Derive any analytic roles,
identifying assumptions and method choices from the question and the documented study.
The task has no access to target results or new sources. Return the requested typed record."""

COLUMN_REVIEW = """Review the relevance of this inventory page to the Question.
Return one relevance disposition for each inventory entry.
Use unresolved only
if the uncertainty could change the analysis. Describe the basis for unused fields.
Use the supplied meanings, timing and links. Scientific roles are decided during policy drafting.
Inventory page boundaries and request previews organize available records. They do not
define the scientific scope.

Read study_synthesis before assessing the new page. Ask what a field changes about the unit,
assignment, timing, outcome, comparison, adjustment, inference or scope. Return up to three
synthesis_updates for changes that could affect the answer. Include a lead when this page gives
the first useful evidence about a required study detail, even if another page is needed to complete
the interpretation. Each update names the current-page columns that motivated it. Record a lead or
an open question. An excerpt or column label can suggest a
lead but cannot establish a fact. If new information bears on a previous finding, copy its ID into
related_finding and say whether the new information supports, qualifies, challenges or resolves
it. Keep competing interpretations explicit. Return an empty list if nothing material changes."""

SYNTHESIS_GUIDANCE = """Use study_synthesis to connect findings from earlier column pages.
These are leads and open questions. Use the linked frozen column names when naming the
outcome, treatment, or variables in later scientific text. Read the linked records before making material factual
claims, and cite the evidence handles for the records provided in this work item. Examine what
each related change supports or challenges. Resolve a material contradiction with evidence where
possible. Carry any unresolved material limitation into the decision it affects."""

SCOPE_SELECTION = """Select only offered scope_handles that could resolve the stated premise.
A handle selects an exact frozen scope. A column handle retrieves records linked to that stable ID.
Return an empty request when the frozen catalog offers no useful new scope."""

TEMPORAL_SELECTION = """Request inspect_timeline in temporal_checks to see spacing,
gaps, duplicate unit-periods and adoption counts. For outcome history request inspect_pre_treatment
with inclusive calendar start and end (at most 32 periods). A staggered check also needs focal_cohort
and may name comparison cohorts, including "never". The end must precede the focal and every
requested cohort's adoption. Choose windows and comparison cohorts for the scientific question.
History is a descriptive diagnostic only. Summaries can help assess trends and seasonal patterns.
They cannot establish the missing counterfactual or reveal outcomes after adoption."""

AUTHOR_INQUIRY = """Find the most important gap in defining this experiment. Look for evidence
needed to bind the treatment, outcome, population, observation unit or timing. State the gap."""
SKEPTIC_INQUIRY = """Identify the strongest plausible threat to identification from the Question
and frozen study evidence, before a policy exists. Write a brief for an independent design
review. In premise, state the requested contrast and population,
the documented comparison and assignment unit, and what the analysis must do to address the
largest threat to identification or inference. Distinguish a supplied requirement from an
assumption that must remain conditional. If the study leaves a crucial detail open, request the
offered scope that could resolve it. Keep the brief under four short sentences and describe
the underlying evidence in words because evidence handles are local to each work item.
If the question combines exposure modes under a specified mixture or weighting, record that
combined contrast in the brief along with the control group.
Use requested_breakdowns only when the Question explicitly names two or more labels that each
need their own primary estimate, such as distinct reporting periods or subgroups. Copy the
verbatim question excerpt and each label. Leave it empty for a requested pooled result,
baseline-versus-follow-up comparisons, a date range, or the arms defining one contrast.
Distinguish the recorded treatment or eligibility field, the entity that receives the
intervention, and the identifier needed to estimate uncertainty. A missing dependence
identifier can limit inference even when the documented group or cohort remains observable.
Name the actual column that identifies independent groups when the frozen evidence provides one.
Record assignment_grain independently from the study procedure. Use shared_group when one
assignment or jurisdictional policy determines exposure for many observed units. Use
aggregate_time_series when the study is a single aggregate trajectory around an intervention.
Use observation when assignment or observed exposure is at the observation-unit level.
Leave it unset when the evidence leaves the grain unresolved. For shared group assignment,
set assignment_group_observed only when the availability of a key for that real group is
clear. Set it to false when the records expressly omit those IDs. Say which uncertainty is
unsupported. Finer observation keys and adoption cohorts cannot replace them.
Set baseline_adjustment_needed when the frozen facts support identifying a causal contrast
only by conditioning on measured baseline covariates. Distinguish identification from precision
adjustment after randomization and from a supported instrument, assignment threshold or trajectory
comparison. Leave it unset when the causal role of adjustment is uncertain.
Set pre_intervention_comparison_available when the requested causal effect depends on a
time-based comparison with another group, such as a parallel trajectory or a synthetic
comparison, and the frozen records include at least two distinct pre-intervention periods
for each relevant group. A single pre-intervention measurement does not establish a trend.
A descriptive pretreatment fit check is still available when formal uncertainty is not.
Leave it unset if the evidence is unclear. A single aggregate time series has no comparison
group for this particular requirement."""

EVIDENCE_CITATIONS = """Cite only offered e-prefixed handles in evidence fields. The Question
sets the target. Every supplied fact needs its own supporting offered evidence. A derived
interpretation can cite offered evidence directly or name the exact claims it relies on in
depends_on when those premises trace to frozen evidence. Use a conditional basis when the
conclusion relies on an unverified assumption. Column IDs, scope selectors and document
names are separate from evidence handles."""

POLICY_SCIENCE = """Draft the prospective scientific policy. Choose the estimator and diagnostics that
fit the documented assignment process and target, independently of available implementations.
Produce one primary analysis per requested effect. Preserve the requested population, contrast,
weighting, outcome and time horizon. For requested_breakdowns, report each explicit label
in the relevant primary result dimension, including when separate outputs implement the cells.
The named groups are separate estimands. Keep any pooled estimate supplemental.
When the Question asks for the effect of a mixture of intervention modes, bind all contributing
modes and report the combined result under the stated weighting. Mode-specific effects can
support that calculation. The primary result must express the requested mixture contrast.
Check the independent_design_requirements against the delivered evidence before proposing the
policy. These are the skeptic's preliminary reasoning. Distinguish what is necessary to estimate
the requested contrast from what supports only uncertainty or an auxiliary test. When the frozen
records support a conditional point estimate but lack an input for defensible uncertainty,
prespecify the point estimate and identify the measures to withhold. A limitation on uncertainty
alone does not justify an unidentified disposition for a question that asks for a point estimate.
Use the Question and cited evidence when the brief suggests an unsupported premise.
Use the documented comparison group, when one is specified for the requested contrast.
In a before-and-after design, specify both the observation periods and the comparison that
represents the counterfactual change. Explain any departure from the reviewed comparison.
When exposure varies by group or policy unit, derive the assignment unit from who makes
or receives the assignment in the frozen intervention procedure. Separate the outcomes
being measured from the jurisdictions, sites or groups that determined exposure.
Match inference for primary results and diagnostics to the actual independent assignments.
Record that grain in data.units.assignment_structure. For shared group assignment, give only
an actual documented assignment-group binding. Leave group_identifier absent when those
IDs are unavailable. If the evidence fixes the number of groups per arm, give the minimum in
least_groups_in_any_arm. Withhold primary uncertainty without the necessary group IDs, while
retaining any supported conditional point estimate. Explain legitimate finite reference tests
at the actual assignment level. An adoption cohort can contain multiple assignment units,
so its year code alone cannot supply the required independent unit identifiers. A descriptive
diagnostic can still be reported when a test would lack support. If the available units do not
support uncertainty, keep a defensible conditional point estimate and identify the withheld measures.
Both sides of a group-policy contrast need independent assignment-unit support. If a group
contains a single independently assigned unit, do not rely on an ordinary clustered regression
test. A justified assignment-level placebo or a conditional estimate with withheld inference can
preserve the target. Define which placebo units are eligible using pre-intervention information.
Use documented exposure or cohort information when it identifies the comparison even if the
data lack a lower-level-to-assignment-unit mapping needed for uncertainty. Repeated periods
of a single aggregate intervention are observations of one intervention.
Prefer the simplest defensible estimator that follows the documented assignment and measurement
process. Add operations and diagnostics when they address a material requirement or threat.
State the data grain, observation key, missingness, identification, and units of inference.
When adjustment is needed, bind each variable the estimator uses and list the actual set.
Compare those bindings with material_inventory across all column batches. When otherwise
equivalent recorded variables are split between batches, assess the entire group under the same
scientific rule. Review the complete column_bindings roster supplied for this proposal.
Inventory page size, label order and the first page's synthesis cannot justify an exclusion. For relevant or unresolved fields left out, write data.unbound_columns_rationale.
Explain which fields are left out, the evidence for excluding them and any consequence for the
target interpretation. A response-size or implementation preference is not a scientific reason.
Establish that adjustment variables precede treatment or clearly justify their role in the
requested estimand. A time-varying variable observed after adoption can reflect the intervention.
An undocumented exposure assignment process does not support marginal exchangeability. If the
frozen records show available pre-exposure characteristics, consider whether the causal
interpretation should instead depend on a conditional exchangeability assumption and actually
adjust for the defensible baseline set. Describe the scientific reason for dropping a field or
group, using evidence where available. Timing alone does not establish any field's causal role.
Specify the remaining sensitivity to unmeasured causes and unsupported overlap.
For identification by covariate adjustment or weighting, state the overlap required in the
target population and how the frozen treatment and baseline covariates can assess it. Preserve
the target population when describing any region where the comparison requires extrapolation.
For an effect identified by baseline adjustment, populate effect.adjustment_support with the
exchangeability_claim, positivity_claim, and empirical_support_check IDs. Link the separate
conditional claims to the primary step. Use a diagnostic
with requirement conditional_exposure_support to compare the two exposure groups within the
baseline covariate space. When using fitted propensity-score ranges, compute the intersection
of the two observed arm ranges first. Then define how many or what fraction of eligible units
in each arm must lie inside that shared range for adequate support. A common prespecified
trimming interval can contain two disjoint arm distributions. Treatment counts establish
which arms occur and marginal mean differences assess balance. State how regions without
support limit interpretation for the original target.
For a fitted diagnostic, seal the exact fitting API, parameterization and convergence rule.
For propensity scores, include the baseline encoding, link function and whether the fit is
penalized. Keep an unevaluable fit distinct from empirically insufficient overlap.
State the rule for a missing outcome, exposure, covariate, weight, or dependence identifier used by
the analysis. The physical source type does not establish completeness. If your policy uses
complete records, specify the exact fields and apply one row-selection rule to the outcome,
regressors, weights and dependence groups before estimation. Explain the resulting population
and any condition on missingness needed to interpret the effect.
For every blocking data check, define exactly which rows it inspects and what invalid data must
withhold the effect. Inspect invalid cells before any transform that would erase them when the
design intends to block on their presence. If the estimand instead permits exclusion of those
records, specify what remaining support or population condition the check must enforce.
Separate validation of the entire frozen source from validation of rows eligible for analysis.
An eligibility-scoped check applies after the exact group and period selection. If the study
requires complete coverage inside a specific calendar interval, seal that interval with
data.anchored_window and bind its coverage check. For a contiguous monthly window, give
month_span as two inclusive YYYY-MM endpoints. This keeps the full period range without
enumerating every month. Use period_labels for discrete or noncontiguous period lists.
Include every period needed by both the counterfactual fit and the reported contrast. A longer source history can surround the
authorized interval without invalidating the selected window. For checks that cannot use
that projection, state the exact input scope in the operation and check decision.
Put a check whose inputs assume valid rows in a separate dependent operation after the
blocking feasibility check if it uses a different validated scope. A diagnostic in the same
operation is unevaluated when that operation fails a mandatory data check. Seal a common
decision order so the independent implementation
and the generated program agree which checks are unevaluated after a failure.
When assignment is not documented as random, state the specific unverified condition connecting
the observed comparison to the missing counterfactual as a conditional_assumption. Link it in
prerequisite_claims on the affected primary step. Describe material competing explanations as
risks in the rationale. Assert that one occurred only when a frozen record supports that claim. State
the supported interpretation and any missing inference in the result description. Use the
reviewed stable unit identifier and the full reviewed source row key. For repeated observations include
the time or index fields. If the frozen source already stores one observation per row and supplies no key,
use an empty unit_keys list and describe the row grain. Preserve distinct source records with equal values.
Assignment scores and measured values require reviewed identity evidence to serve as participant IDs.
An evidenced scientific limitation is a separate
possible outcome. Require diagnostic checks when the study or chosen design calls for them.
If the identifying comparison depends on how exposed and comparison units behaved before
exposure, precommit to how you will assess the adequacy of that comparison using the available
pre-exposure periods. If the records cannot support a material check, state that limitation and
the conclusion that depends on it. When independent_pre_intervention_comparison_available
is true, bind effect.trajectory_support.pre_intervention_assessment to a genuine diagnostic
of the pre-period comparison or fitted counterfactual. A numeric diagnostic result can report
achieved fit directly. When the diagnostic assigns categorical outcomes, seal the exact cutoff
or reference quantile as an integer or decimal parameter on the check step. Begin decision_rule
with "Threshold parameter <name>." Specify the statistic, comparison, any reference population,
and equality outcome. Choose a numeric diagnostic without a category when a cutoff is unjustified.
Use descriptive pretreatment evidence when assignment-level uncertainty is unavailable.
Bind comparison_exposure_claim to what is known or assumed about comparison-group exposure.
Bind trajectory_support.contemporaneous_changes_claim to what is known or assumed about other events that
could make the treated and comparison trajectories diverge during follow-up. State which
changes the comparison can absorb and which would invalidate it. Record these as separate
claims. Link contemporaneous_changes_claim to the primary step. If either premise is
unverified, make it a conditional assumption and link it to the primary step.
When there is only one baseline measurement, keep any appropriate comparison premises under
trajectory_support and omit pre_intervention_assessment if the available observations cannot
assess pretreatment fit. Explain the resulting limitation.
For a comparative pre-intervention assessment, bind trajectory_support.pre_intervention_exposure_claim
to a premise explaining why the selected baseline observations can serve as untreated. State
whether the identified contrast requires that people or institutions did not change the
outcome in anticipation of exposure. Link the premise to the primary step as a conditional
assumption when the frozen records establish dates but cannot establish behavior before them.
Completeness and observations on both sides of a date do not assess pretreatment fit.
For repeated aggregate outcomes, consider calendar recurrence separately from the secular trend.
For a single time series, spell out the untreated trajectory and how each relevant trend or recurring
calendar term enters the calculation. If recurrence could affect the requested contrast and cannot
be estimated, explain that limitation. Bind trajectory_support.contemporaneous_changes_claim to an explicit
premise about concurrent events that could invalidate the projected counterfactual and link it to
the primary step. A study with no separate comparison group can omit the comparison-only fields
from trajectory_support. Cite frozen support where available or state the conditional
assumption. Match uncertainty to serial dependence and say which competing
changes at the intervention date must remain absent for a causal interpretation.

Give a later step its own typed intermediate output when it needs values beyond a published
result's index and measure contract. A single fit may emit both outputs. For example, let a
diagnostic read the fitted coefficients and publish only the requested result cells.
Preserve implementation-significant prespecified choices. Record periods, contrasts, model form
including an intercept if applicable, weights, covariance and standard errors, reference distribution,
tails and confidence level in the method or result where they apply. Resolve ambiguous choices such
as "robust standard errors" into an exact variance and reference-distribution rule. Use scalar
coverage for a standalone interval, marginal coverage for separate intervals by a declared
index, joint coverage for simultaneous indexed intervals, and none for point estimates alone.
For a finite one-sided reference test, write the comparison in tail_formula using exactly
reference_statistic and observed_statistic as the operand names. Specify the comparator and
tie treatment, eligibility and denominator for the sealed null reference.
For joint coverage name every index and the joint rule. State exact input grain, sources, linkage and eligible row rules.
For a Student t reference, fill inference.degrees_of_freedom_rule with the exact calculation
from retained observations, model rank, independent assignment groups, or the effective sample.
A distribution name alone does not fix its degrees of freedom. Give explicit small-sample
corrections when applicable.
For a Wald test or equal-tailed marginal interval using the same fitted estimate and standard
error, supply inference.wald. Give normal or student_t and the null_value on the fitted scale.
Use reporting_transform identity when those are also the reporting units. Use exponential when
reporting an exponentiated log coefficient, rate ratio, or odds ratio. On that path, a null
of 1 on the ratio scale is 0 on the fitted log scale. The driver computes tests and interval
limits on the fitted scale, exponentiates the estimate and limits, and uses the delta method
for the reported standard error. Return degrees_of_freedom for Student t. Leave wald absent
for bootstrap, joint, asymmetric, and other intervals or tests using different uncertainty.
State the fitting scale and exact transformation into the reported units.
For each count measure, state exactly what is counted in result.count_rule, including the
eligible scope and whether to count unique units, periods, records or reference draws.
For every standard_error, give the actual formula and denominator or covariance correction
in inference.standard_error_rule. Empirical reference-set spread needs an exact included set
and variance divisor. Report it as a separate diagnostic when it is not the standard error
of the stated estimator. Include a count or standard error only when it has a scientific role.
An estimator or diagnostic name alone is insufficient. Give the calculation, parameters, selection
rule, and failure conditions precisely enough for two independent implementations to agree.
For derived features and basis expansions, give the actual terms and their construction.
Declare the origin of an interaction in time, the degree or number of basis terms, and each
frequency or knot rule when relevant. The coefficient for an immediate contrast must correspond
to the selected time after those transformations.
For a local cutoff analysis, specify the exact neighborhood, basis and weights, and account for
documented recurring entities in uncertainty. Use a more elaborate cutoff algorithm when the
policy can specify its tuning and covariance mechanics completely.
For instrumental variables, justify relevance, instrument assignment independence and exclusion
as distinct premises. State the assumptions behind the local population, including monotonicity
where the interpretation requires it. Accept them as conditional premises when frozen evidence
cannot establish them. Declare a diagnostic with requirement instrument_first_stage_strength
on the same estimation step or an upstream dependency. Measure excluded-instrument strength
under the exact fitted sample and covariates. State the excluded-instrument terms, exact
restriction statistic, and first-stage covariance. Verify the applicable rank before the strength
calculation and leave strength unevaluated when that check fails. State the implication of weak
or undefined strength for interpretation and inference. Define uncertainty for the actual
estimator. The two-stage least squares covariance uses structural residuals from the observed
endogenous regressor and the appropriate projected scores.
State the exact value or deterministic selection rule for every tuning setting that can change
the reported estimate, check outcome, or uncertainty. Include settings that a library might otherwise
take from its defaults. Use a stable linear-algebra solve or the pinned statistical fit API
when it implements the required estimator and covariance. Ordinary least squares with a
rank-aware solve and a standard GLM fit do not require a separate general-purpose optimizer.
For these fits, specify the exact design matrix, fit API, relevant fit settings, and covariance
calculation in the method. Use method.optimization only when the authored source must call a
direct numerical optimizer for the specified objective. A proposal to optimize constrained
weights is incomplete unless it specifies the exact optimizer or an exact algebraic solution.
When the source calls a direct optimizer, give the objective and
constraints, unique solution selection rule, and exact numerical recipe. Do not specify
multiple conflicting fit routines for the same estimator.
In method.optimization.solver choose one fully qualified public solver and one algorithm
when the API offers several. Declare exactly how it differentiates the objective and the
literal scalar call controls, including the stopping tolerance and iteration limit when
applicable. For scipy.optimize.minimize, encode method-specific controls as options.<name>,
for example options.maxiter. Distinguish the generic tol keyword from solver-specific options.
Give one coherent algorithm and tolerance specification throughout the policy.
State any numerical derivative or analytic formula for the constraints in numerical_recipe.
Fill method.optimization.scaling. Direct scipy.optimize.minimize uses
initial_objective_magnitude for every fit. Divide the full objective and
its derivatives by max(1, abs(the unscaled objective at the sealed initial iterate)) in each
fit. For fixed_factor, use the exact positive divisor and explain why the resulting numerical
magnitudes support the solver controls. A divisor of 1 is suitable only when the objective is
already scaled appropriately. Scale the full objective, including every penalty, by the same
factor. Interpret solver tolerances in the scaled units. Select a recipe that remains feasible over the stated fit dimensions
and value ranges, including reference fits.
Record the solution basis in method.optimization.identification. Full-rank identification needs
bounds on the free parameters after any equalities and the linearly independent fitted design
directions for every eligible refit. Confirm the actual rank before accepting the fit. When
those bounds cannot certify uniqueness, choose a scientific regularization or deterministic
tie rule, or give another exact uniqueness proof. For a positive quadratic penalty, bind its
coefficient as a named step parameter and describe how it resolves ambiguous directions.
A convex loss alone does not imply a unique solution. Explain the condition that guarantees
one solution on the declared fitting scope, or define a deterministic tie criterion or
scientifically justified regularization that applies to every refit. Count the free
parameters and independent observations available to each fit before claiming identification
of the optimizer. When a least-squares fit can be underdetermined, explain the constraints
that establish uniqueness or declare one deterministic tie or regularization rule.
For a least-squares objective, specify the actual order of arithmetic, including residual
construction and the analytic gradient. Prefer residual-based arithmetic over normal-equation
subtraction when cancellation can change solver behavior. State whether and how every fit is
scaled before optimization, and require a checked convergence and feasibility rule.
If the admitted inputs allow multiple optima, prespecify a deterministic secondary criterion or
justified regularization. A label such as unique optimum does not establish uniqueness. Specify
how the algorithm is initialized, evaluates derivatives, checks convergence and feasibility,
and handles an unsuccessful fit. Declare any clipping, projection or normalization after the solve.
Use the same recipe for every eligible refit in the reference set. If observations share units or recur
over time, state how that dependence affects the declared checks and uncertainty.

Identify any calendar period that must match the intervention before selecting records. Cite the
frozen statement that links the export or the time anchor to the intervention, or state a defensible
conditional assumption. A complete historical window, a date format, or the presence of months does
not establish the year or identify the intervention. If the evidence leaves the intervention window
unidentified, return an evidenced scientific limitation. Never choose a complete fallback window."""

POLICY_RECORD = """Encode that design in the policy contract. For DataBinding.column_id, copy
the exact binding_id selector from column_bindings. The platform restores the stable column
identity before sealing. DataBinding.id is your short lowercase local alias for that field. Set each binding's value_type to text, integer, or number according to its documented
meaning and coding. Preserve identifiers and textual dates or periods as text. Unit keys and join
keys reference a declared binding or its exact column ID. Use source_storage as physical schema metadata.
Bind text_required fields as text and declare any needed conversion as an operation. Numeric compatibility
alone does not establish the scientific role or meaning of a field. For number_or_text storage,
use number for quantities or text for labels. Integer requires exact signed 64-bit values.
An empty unit_keys list uses one observation
per frozen record in a single source without joins. Require a unique-key check only when keys are declared.
Use stable keys to establish any order required by the calculation. Set source_order_claim_id only
when an evidenced claim establishes that original file row position itself is a measurement the
calculation needs. A time label or observation key can usually supply the order instead.
Declare one source view for the frozen table. Copy its ID into table_id for a source table input.
Each step input has a unique role name and one typed selector. Use kind=table with table_id to
receive the full DataFrame. Use kind=column_values with binding_id for a Series, kind=column_label
with binding_id for its label, or kind=output with output_id for a predecessor value. To select a
derived column, use kind=table_column for its values or kind=table_column_label for its label.
Set table_id to the producing step's table output ID and column_name to the exact derived label.
Declare that header in selectable_columns on the producing output. A row value, treatment group
label or cutoff is a method parameter. Column selectors always refer to table headers.
Use selectable_columns only on intermediate DataFrames. Declare a reported result's numeric
fields in ResultSpec.measures.
For example, {"name":"indicator","kind":"table_column","table_id":"prepared_rows","column_name":"exposed"}.
When a step needs multiple columns from the same projected table, supply one table input and
identify the exact columns in the step definition. Give distinct inputs distinct role names.
A step that receives a table can use its own exact declared aliases without an additional
column selector unless it needs a separate named input.
A predecessor's step ID belongs in depends_on. Use prerequisite_claims for the accepted claims a step relies on.
Claim depends_on names other entries in policy.claims, and decision depends_on names other
decision entries. An evidence handle belongs only in evidence_keys. For a claim supported
directly by frozen evidence, cite it there and use depends_on: []. Keep all dependency graphs
acyclic. If the available measurements do not support an optional diagnostic, describe the
omission and its implications as a method decision. State what the frozen records establish
about measurement and timing. An unobserved check result or an unsupported assertion
that a field does not exist is not a supplied fact. When a step uses two inputs, give each its own name even when they play similar roles.
Place dates, thresholds and constants in method parameters or
specifications. Use integers, booleans and quoted decimals for their respective parameter kinds.
Use purpose=primary only for the operation that returns a requested effect's primary result.
Input preparation and intermediate calculation have purpose=transformation. Each primary step
must be named by an effect's primary_step, and each effect must name a primary step.
Use text_list, integer_list, boolean_list or decimal_list for an ordered collection. Supply an
actual JSON array in its scientific order, with quoted strings for decimal items. Keep group
labels or rule components in separately named typed parameters. A text field should not contain
a serialized JSON array or object.
When a specialized method lacks an available implementation, seal an exact computation using
supported primitives or choose a defensible alternative before execution. The procedure name
alone cannot license a heuristic in its place.
On repair, address the latest and earlier listed rejections together and preserve valid input bindings.
When previous_rejected_proposal is provided, reuse the parts that still follow the evidence and
the requested contrast. Correct the cited rejection in the complete replacement policy. The
earlier draft is provisional and creates no new evidence.

Declare outputs and check consequences. Give each ResultSpec its exact numeric measures, including
the relevant uncertainty or test measures. State the numeric output scale and its unit in the
primary operation definition and ResultSpec. If they differ from the estimator's native scale,
declare the exact conversion and which measures it changes. For inferential measures fill ResultSpec.inference.
Specify the procedure, uncertainty calculation, reference distribution, exact null and tail rule for
a test, and confidence level (decimal probability string) for intervals. Give the exact reference
set, numerator, denominator and tie rule for a finite reference set. State which eligibility or
feasibility rules apply to the observed contrast and which apply separately to each draw.
For any p-value outside the direct Wald contract, fill inference.test_calibration with the
statistic, reference_rule and tail_formula. If a reference draw requires a new fit, define both
the draw's assigned unit and the rows eligible to train its comparison. State whether any
originally assigned units participate in that refit and what happens when a fit is unavailable.
Returning or checking reference-set counts can make that distinction verifiable. Name the quantity
reported as count, such as eligible draws or exceedances. Apply the tail to the specified statistic.
For uncertainty from one aggregate time series, select one serial_covariance text parameter
on the estimating step. Valid choices are hac, correlated_model, block_resampling, and
conditional_independence. Define the actual model, block rule, or evidenced independence
premise for the last three. HAC requires an exact positive hac_lags integer, hac_kernel
(bartlett or uniform), and hac_small_sample boolean. State the residual or score covariance
formula on the fitted sample. Row-robust HC standard errors alone ignore serial dependence.
Use ResultSpec.inference=null
only when the declared output contains no inferential measures or inferential bounds. Describe the
interpretation in inference_meaning. Prefer one result per effect when its measures share the
same dimensions. Use one output for that result. Give each prespecified check its own CheckSpec attached to
an operation that receives the exact inputs needed to evaluate it. The projected table enforces
the declared types before any step runs. A required scientific check must have an adverse case
among well-typed inputs. For numerical bindings, test facts such as missing values, support,
or rank where relevant. The input boundary already rejects a nonempty malformed numeric token.
Declare adverse_outcomes as a subset
of valid_outcomes, or [] when every named outcome describes a pass. When a scientific check has
multiple named outcomes, seal its decision_rule with the evaluated statistic, eligible sample,
exact threshold or criterion, and boundary behavior. If no categorical cutoff is justified,
prespecify a numeric diagnostic result and explain how it informs interpretation. A check ID is separate from a step output ID. A composite source key requires a data_check for unique_observation_keys,
or unique_complete_observation_keys if gaps are prohibited. Set that name in CheckSpec.requirement.
For a required diagnostic, use the exact consequence data_feasibility_failure for each status
that must withhold the target estimate. In on_failure this includes named adverse outcomes.
If a poor diagnostic only limits interpretation, keep the conditional estimate with a
qualification. Keep the missing, inconclusive and adverse consequences aligned with the
claimed scientific decision. A custom consequence label does not withhold estimation.
The operation that uses the keys can perform this check itself before it reshapes or estimates.
Use data_feasibility_failure on failure. For full column rank of a regression, use requirement
full_rank_design_matrix and copy its decision_rule from the response schema. Specify every
model term and encoding, including the intercept and the reference levels for indicators.
Compare rank with the number of columns in the actual assembled matrix. A presumed count
can reject valid inputs even when the model terms are identifiable. For a required blocking
rank check, bind rank_varying_bindings as a text_list of exact raw predictor binding IDs.
Name a minimal sufficient subset if one is known. More predictors are permitted when needed.
Those predictors can lose independent variation on an input that passes the earlier gates
and preserves the documented study procedures. An intercept plus a binary exposure has full
rank if the earlier gates already require both arms. A regression whose design is determined
entirely by an already validated, fixed calendar can also have full rank by construction.
In those situations use an internal rank assertion instead of a new blocking check.
Prespecify whether a variable such as a policy indicator comes from the recorded field or
from a sealed calendar rule. Interpret the other representation as a consistency input only
if the policy explicitly includes that validation. A receipt type
belongs in the result. The scientific assertion belongs in the check. Claims automatically get an
evidence-linked decision of the same ID. Add separate decisions only for additional scientific choices.

For fixed calendar selection, cite frozen reviewed evidence with an actual year for the
anchored timing claim. If the calendar year is conditional, name it in that assumption.
A period-label format or series length cannot establish an actual year.
For fixed calendar selection, fill data.anchored_window with the timing claim ID, period binding ID,
unit binding IDs, and required feasibility check ID. Use month_span with two inclusive YYYY-MM
endpoints for a contiguous monthly window, or period_labels with the ordered exact labels.
The referenced CheckSpec must use kind=data_check, required=true and the exact literal
on_failure=data_feasibility_failure. Use the declared literal in the structured response.
The exact calendar selection restricts every downstream step. It must cover the observations the
estimator needs to fit as well as those it needs to report. An effect horizon can be narrower
than the fitted window. Include a justified baseline when
the calculation estimates a pre-intervention trajectory. For fitting and inference, derive
sample sizes from the retained observations and design rank, except for a genuinely fixed roster.
The archive's full coverage does not determine which periods belong in the analysis.
When period and unit bindings form the exact complete source key, use one required
unique_complete_observation_keys gate for both coverage and uniqueness in that window.
A second blocker for those same rows and keys can be unreachable.
Use only labels supported by the timing claim; include
any prespecified baseline or diagnostic periods. The trusted runner restricts this projected panel to
those labels and requires every named period for each unit observed in any selected period. An empty
unit_bindings list requires only aggregate period coverage. Specify a worker or other stable panel
unit whenever completeness is required at that unit. If the frozen study fixes membership separately
from the selected periods, give its exact scalar value in roster_period. The
frozen evidence must document that this period has the eligible roster. The runner uses the roster
period to find required units even when they have no rows in the selected periods. If a required
roster cannot be bound, record a limitation. This gate does not replace outcome availability,
duplicate or assignment checks. A precomputed endpoint without calendar selection can leave
anchored_window empty."""

POLICY_REVISION = """Revise or reaffirm every exact ID listed in open_decisions as a claim or
decision. Use affected_decisions and the scoped objections to explain what changed or why the
decision survives. Preserve the exact IDs and content of unaffected decisions. Preserve each causal
effect target from previous_policy unless its ID appears in open_effect_targets. Update its primary
step and result links when needed to implement an approved method revision."""

LIMITATION_REVIEW = """Independently review the proposed scientific limitation using the frozen
Question, evidence, and accumulated Design synthesis. Identify the missing premise and whether it
precludes the requested contrast itself or only an uncertainty measure or auxiliary diagnostic.
Consider a defensible point estimate under a clearly stated assumption when the records support
one. An assumption must be explicit and scientifically credible for the requested target.
Distinguish the documented coverage of the frozen source from any subset selected in a
prior proposed policy. If a projection omitted available target or baseline records, revisit
the projection under the frozen inputs before claiming that those records do not exist.
Accept only if the stated limitation actually precludes the requested analysis. To reconsider,
explain the supported alternative without changing the target or adding data or context. Cite
the exact evidence handles for either verdict. No target results are available or requested."""


SCIENTIFIC_REVIEW_CHECKS = """Review the supplied policy against the frozen Question and evidence.
Determine the material scientific requirements from the frozen Question and evidence before comparing
them to the proposal. Check the target, causal adjustment, required sources,
and observation key at its stated grain. Match the identification claim to the primary
calculation. If exchangeability is conditional on measured variables, check that the actual
estimator uses the declared variables. A claim, an unused binding, or a later diagnostic does
not perform adjustment. If the estimate assumes unconditional exchangeability, check the
evidence offered for that assumption. Compare the exact prespecified choices and checks, including
their data inputs, periods, model terms, covariance, reference distribution, tails and confidence level
where relevant. Check that optimizer nonuniqueness and termination cannot change the specified
result across conforming implementations. For a discrete test, verify that the direction of its
comparison and its numerator and denominator match the declared statistic and tail. A stated untestable assumption may remain conditional. Check that a calendar window
is linked to the intervention with evidence or an explicit, defensible premise; completeness and
format alone cannot identify the intervention period. Compare the actual anchored period labels
with the periods required for every fit. A regression with only post-intervention rows cannot
estimate a pre-intervention trajectory from the projected table. Check that the declared number
of observations and degrees of freedom follow the retained fit, including all model terms.
Incomplete records in an identified window must trigger its feasibility check rather than
cause the estimator to use another window.
Check that the exact control comparison described in the reviewed evidence actually enters
the estimator when the proposal depends on it. A baseline period supplies a time comparison.
Check the counterfactual comparison and the study population separately.
For a comparative trajectory, assess the exposure premise and the separate premise about
changes that could cause differential trajectories during follow-up. Verify that each
premise is explicit and that any claimed adjustment appears in the calculation. If a
later step needs values outside the exact published result cells, require a distinct
intermediate output from the step that computes those values.
For a comparison using a baseline fit assessment, verify the bound premise about direct or
anticipatory exposure during the selected baseline. Recorded dates establish policy timing.
Changes in advance of the policy can precede the recorded start.
If the Question asks for a weighted comparison across multiple intervention modes, verify that
the primary result actually combines the modes using the requested weights and control.
Check that adjustment or weighting addresses overlap in the target population, including how
the analysis would interpret estimated effects in regions without a supported comparison.
Verify that the proposed overlap diagnostic checks where both exposure groups are supported
in the baseline covariate distribution. For propensity scores, examine the distributions or
local support by exposure group. Mentally apply the decision rule to two disjoint distributions
inside the same prespecified trimming bounds. Reject any rule that could call these adequately
overlapped. When a shared range exists, check the rule for how much of each arm it must cover.
Read both the identifying premises and the actual primary calculation when deciding whether
this requirement applies. When the calculation depends on exchangeability after adjustment,
require a diagnostic that can detect insufficient conditional exposure support in the fitted
sample. A stated positivity assumption records the condition and a diagnostic examines it.
Verify that the adjusted effect links these distinct premises and the actual diagnostic in
adjustment_support. An adjustment used only for precision does not require these identifying premises.
Use review_column_coverage to assess relevant or unresolved fields omitted from the policy across
all inventory batches. A justified subset may be sufficient. Check that the policy states why
the selected bindings cover its adjustment or comparison needs. Use the counts when the label
sample is shorter than the full roster. Request targeted frozen evidence if an omission matters.
For each inferential diagnostic, check the exact sample, test statistic, reference distribution,
threshold and consequence. Check that its uncertainty matches the same independent units as
the primary result or that a different inferential unit has a scientific justification.
Compare the study's independent assignment or dependence units to the actual covariance or
resampling unit used by each result and diagnostic. Distinct row keys do not establish
independence. Check the available number of independent units on both sides of a group policy
contrast and require uncertainty to be withheld if the stated procedure lacks support.
Verify that the group identifier in the actual covariance calculation represents the unit the
policy claims it does. A timing code shared across several groups is cohort membership.
For a single time series, verify the policy specifies the material trends and recurring time
patterns in the untreated trajectory. With regular observations, assess both the secular
trend and plausible recurring patterns. Check the reasons for omitting either term. Check that its uncertainty accounts for serial dependence
or expressly withholds the affected measures. Check the assumption about competing changes
at the intervention boundary and the treatment status of partly exposed periods. Where a
counterfactual assumption names a measured adjustment variable, locate that term in the actual
primary fitted equation or weighting rule. Challenge a claim that accounts for a competing
change while omitting the adjustment from the calculation.
Review that each required scientific gate can fail on the typed inputs seen by its operation.
If a check only limits a test or uncertainty, distinguish that from a failure of the target contrast.

"""


SCIENTIFIC_CHALLENGE = SCIENTIFIC_REVIEW_CHECKS + """Reconstruct the actual primary calculation
before deciding. Review five components separately. Use the original Question to check any
separately requested estimates against the actual primary result indices, including periods or
groups that the estimator might otherwise pool. Evaluate omitted relevant variables using
review_column_coverage and the policy's unbound_columns_rationale. Require a scientific
justification that accounts for the omitted group and the effect on the identifying assumption.
Identification covers the requested contrast, the units and the assumptions connecting the
design to the causal question. Distinguish marginal exchangeability from exchangeability
conditional on the specific fields used by the primary estimator. With undocumented
observational exposure assignment and measured pre-exposure characteristics, missing
knowledge of their causal roles does not itself justify dropping all or an arbitrary subset.
Challenge an unadjusted causal estimate that assumes marginal exchangeability without concrete
study support. Treat a collider or instrument role as a scientific hypothesis requiring evidence
when it is offered as a reason to exclude a measured characteristic. Preserve enough baseline
information to support a clearly stated conditional analysis, or qualify what the data identify.
Counterfactual covers the comparison and the actual fitted sample before and after exposure.
When execution_window is present, every operation receives only those projected periods.
Compare its first and last labels with each fitting and reporting period in the scientific policy.
Object if the projected rows cannot supply a fit or the reporting target. For an identification
argument based on parallel or comparable untreated trajectories, name the proposed
pre-exposure comparison diagnostic and how its outcome affects interpretation. If none is
specified despite available pre-exposure outcomes, object to the counterfactual or estimation
decision and cite the frozen evidence that establishes the available pre-exposure records. A shared span of dates by
itself does not establish comparable trajectories. Match an exact assignment-based test to
the actual assignment support. For observational in-space placebos, distinguish relative
fit or extremeness diagnostics from randomization inference, and check the explicit
conditions that make the reference assignments comparable.
Mean structure covers how the expected outcome varies among eligible observations. For time
series, explicitly name the calendar terms that model recurring variation in the mean. If the
records span recurring periods and the policy has no such terms, check whether the policy gives
a defensible reason for omitting a plausible recurring pattern. Return a material objection if
that reason is missing. A serial-dependence covariance correction changes uncertainty only.
Check the actual terms, their count and time origin for a basis expansion or interaction.
A general label such as harmonic seasonality does not identify a fitted mean.
Inference support starts by reconstructing the assignment unit from the frozen intervention
procedure. Compare it with the observation unit and the groups entering the actual
uncertainty calculation. A jurisdiction-level policy assigns exposure by jurisdiction even
when responses are measured for businesses, people or periods. Count independent units on
both sides and name that support explicitly in scientific_checks.inference_support. A row-level
heteroskedasticity correction does not account for common assignment-level shocks.
An observation key alone does not establish independent assignments. For group-level assignment,
cluster-robust uncertainty must use observed groups that preserve the assignment-level dependence,
or use a scientifically justified variance procedure that accounts for it. Return a material
objection if a finer observation identifier substitutes for an unavailable assignment group.
If uncertainty is unsupported, verify which measures the design withholds and whether a conditional
point estimate remains supported.
Numerical contract covers whether the fit and inference can be implemented exactly, including
optimization selection, reference-set eligibility and the scale of the reported interval.
For an instrumented fit, verify independent assignment and exclusion as distinct premises.
Check the local interpretation, instrument strength on the exact fitted sample, and rank before
the first-stage diagnostic. Treat standard uncertainty as conditional on its actual strength
requirements or require a scientifically justified weak-identification procedure.
When Wald inference is declared, compare the fitted coefficient and its null to the
reporting_transform. Identity needs the same scale. Exponential reporting uses the fitted
log estimate and log null for the test, and exponentiates the estimate and interval limits.
For a numerical optimizer, review the structured method.optimization recipe. Reconcile its
exact callable with the fit described in the scientific method. A constrained numerical fit
with no structured optimizer or exact algebraic solution is a material objection.
A direct minimizer and a
different library fitting procedure cannot both define the same fit. Require one coherent
calculation, including the intended direction of the objective. When a prescribed packaged
statistical fit supplies the relevant estimate and covariance, retain that single fitted
model and omit an unnecessary separate optimization. The selection rule for a direct
optimizer must define one coefficient vector or one reported contrast on the admitted scope, and the solver
must implement that rule. Compare objective and constraint derivatives, exact controls, and
feasibility handling. Reconcile the identification basis with the actual free-parameter
and data dimensions. If the optimizer is rank-limited, require a positive penalty,
explicit tie rule or a valid proof of uniqueness. Check whether a convex problem could admit several optimal parameters
that make different predictions, including in reference fits. Require a reason that excludes
that possibility or an exact rule for selecting one solution.
Verify that each check influencing interpretation has an executable predicate on its
declared scope. For a coverage check, reconstruct the eligible record selection before the
predicate. Detect an analysis that requires exact coverage inside a finite period window
but could mistakenly count source rows before or after that window. A typed anchored
window can supply the same projection to verification and execution.
For full column rank, reconstruct the design terms and compare rank to the actual column
count. Check the intercept, indicators and identifiers used to form that matrix. For a
blocking rank check, verify an adverse pattern of the named predictors exists that retains
the exact admitted time, composition and support. A test that changes a clock-derived
intervention label independently of its clock does not establish such a failure.
A single treated group supports a descriptive pretreatment fit diagnostic. If using a prefit
test, justify its assignment-level finite reference or other valid calibration. A row-level
test across repeated measurements is not appropriate.
For a categorical diagnostic, check the full numeric rule, including the statistic, comparator,
reference population, threshold and equality outcome. Flag an undefined threshold as a material
objection. A pre-fit diagnostic can report a numeric statistic without a pass category.
A check's name and outcome labels do not specify its test statistic or threshold.
If supported, accept with one concise scientific reason per component in scientific_checks.
If a component fails, cite the exact evidence handle and affected decision and explain the
necessary revision. For a revision to the model or uncertainty procedure, keep the target and
leave effect_target_ids empty. Use evidence_needed for a concrete available scope and unresolved for a gap
that precludes the requested analysis. Leave assessments empty for this initial critique."""


INDEPENDENT_REVIEW = SCIENTIFIC_REVIEW_CHECKS + """Return one verdict. Accept if the evidence supports the design under its stated assumptions.
Only unresolved uses limitation_evidence_keys. Use assessments for the evidence supporting
acceptance. For acceptance, follow required_material_subjects in its supplied order. Give
one concise assessment with each exact kind and ID. For a resolved effect, cohort, timing or factual claim,
cite a relevant exact handle from allowed_evidence_handles in evidence_keys or an
evidence-backed claim ID from review_evidence_claims in claim_ids. When the cohort is the
observed roster, cite the study record that defines who the source rows represent. For method, check and result
assessments, explain why the exact policy definition follows from the design. Cite the evidence
or policy assumptions when the judgment depends on them. A calculation or chosen convention
is a design decision, so do not invent a source to make it look like a factual claim. The same citation can support several subjects when relevant
to each. For an effect, check the frozen facts that define who, what was compared, what was
measured, and when. Cite the supporting handles or claim IDs together. When support depends on an
approved decision, explain its role in the rationale. Copy claim references only from review_claim_ids.
When support depends on an
explicit policy assumption, use conditional and copy the applicable ID from review_conditional_claim_ids
into claim_ids. When assessing that assumption itself, copy its own claim ID. Include the
actual anchoring claim for anchored timing. Before accepting, check that
every assessment has its required citations. Address the latest and earlier listed rejections.
For a supplied fact such as documented assignment, mark the claim assessment resolved
and cite that claim's evidence or its exact policy claim ID. Use conditional for actual
assumptions introduced by the policy. Check the primary result answers the requested single or
combined contrast, with uncertainty justified by independent units. For observational assignment,
require an explicit conditional claim describing why the observed comparison represents the
missing counterfactual. A statement that the point estimate is conditional does not name the condition.
Check that the primary calculation and its uncertainty measures yield the declared units. If the
arithmetic returns a proportion and the label says percentage points, the procedure must explicitly
scale the estimate, standard error and interval bounds by 100. The test probability is unchanged.
Test whether the design has a defensible comparison before the intervention if it uses controls over
time. Account for pretreatment fit, concurrent shocks and dependence in the study units. If the design
has too few independent intervention units for a proposed uncertainty procedure, withhold that
procedure explicitly or use a justified alternative. Judge support in each comparison group.
Repeated observations within a unit and control units cannot replace independent treated units.
A conditional point estimate and a limitation
on uncertainty can coexist in an accepted design. Populate limitation_evidence_keys only when
the whole requested contrast is unresolved.
Write one short sentence under 180 characters for each rationale.
Read timing directly from the policy. If dates select rows, review the exact anchor and fixed roster.
Outcomes already bound by named follow-up or baseline columns use those columns directly. If
the policy misses a timing requirement, object to the relevant decision with the exact evidence.
A fixed-roster unit that is absent throughout the window must fail the required coverage check.
An unresolved material choice cannot be accepted. Request evidence only if an unused offered scope or metadata probe can resolve
a material issue. For an evidenced contradiction choose material_objection and copy the evidence
handle and affected IDs from allowed_decision_ids. Include exact effect_target_ids when the evidence
requires correcting a causal target to match the frozen Question. Leave that list empty for a
method, adjustment or inference objection alone. If a material premise remains unresolved, name it.
When exact evidence establishes a scientific limitation, cite it in limitation_evidence_keys."""
