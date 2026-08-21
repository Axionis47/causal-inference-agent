"""Scientific policy types, field normalization and canonical identity."""

import re
from decimal import Decimal, InvalidOperation
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, StrictBool, StrictInt, StrictStr, model_validator

from backend.analysis_run.contracts import Contract, EvidenceKey, fingerprint

MAX_ROW_KEY_COLUMNS = 12
NAME_PATTERN = r"^[a-z][a-z0-9_.-]{0,79}$"
MONTH_LABEL = re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])")
Name = Annotated[str, Field(pattern=NAME_PATTERN)]
Text = Annotated[str, Field(min_length=1, max_length=2000)]
ColumnID = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
BindingReference = Annotated[str, Field(pattern=r"^(?:[a-z][a-z0-9_.-]{0,79}|[0-9a-f]{32})$")]
ResultMeasure = Literal[
    "estimate", "value", "standard_error", "statistic", "p_value", "lower", "upper",
    "confidence_level", "degrees_of_freedom", "count",
]


def _distinct_references(value: object) -> object:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(dict.fromkeys(value))
    return value


# The actual delivered work item is the tighter scope limit. The transport
# ceiling accommodates its entire bounded roster without discarding references.
EvidenceReferences = Annotated[
    list[EvidenceKey], BeforeValidator(_distinct_references), Field(max_length=96),
]


class PolicyRejected(ValueError):
    """The proposed policy does not satisfy the handoff contract."""


class TrajectorySupport(Contract):
    pre_intervention_assessment: Name | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Exact diagnostic check ID or diagnostic result ID evaluating pretreatment fit or trajectory comparability.",
    )
    comparison_exposure_claim: Name | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Exact claim about comparison-group exposure during follow-up.",
    )
    contemporaneous_changes_claim: Name | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Claim about other changes that could invalidate the effect's projected counterfactual trajectory.",
    )
    pre_intervention_exposure_claim: Name | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Claim about focal exposure or anticipation altering the observations treated as baseline.",
    )


class AdjustmentSupport(Contract):
    exchangeability_claim: Name
    positivity_claim: Name
    empirical_support_check: Name


class EffectSpec(Contract):
    id: Name
    intervention: Text
    comparator: Text
    outcome: Text
    scale: Text
    target_population: Text
    horizon: Text
    weighting: Text
    primary_step: Name
    result_ids: Annotated[list[Name], Field(min_length=1, max_length=16)]
    trajectory_support: TrajectorySupport | None = Field(default=None, exclude_if=lambda value: value is None)
    adjustment_support: AdjustmentSupport | None = Field(default=None, exclude_if=lambda value: value is None)


class DataBinding(Contract):
    id: Name
    column_id: ColumnID
    meaning: Text
    value_type: Literal["text", "integer", "number"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Runtime representation. Preserve identifiers and textual periods as text.",
    )


AssignmentGrain = Literal["observation", "shared_group", "aggregate_time_series"]


class AssignmentStructure(Contract):
    kind: AssignmentGrain
    group_identifier: Name | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Bound field that identifies the actual assignment unit for shared exposure. "
        "A finer observation key or an adoption cohort is not a substitute.",
    )
    least_groups_in_any_arm: Annotated[int, Field(ge=1)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Minimum number of independent groups among comparison arms when established by frozen evidence.",
    )


class UnitSpec(Contract):
    assignment: Text
    observation: Text
    analysis: Text
    inference: Text
    assignment_structure: AssignmentStructure | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )


class JoinRule(Contract):
    left_view: Name
    right_view: Name
    key_bindings: Annotated[list[BindingReference], Field(
        min_length=1, max_length=12, description="Use a declared DataBinding.id or its exactly matching stable column ID.",
    )]
    cardinality: Literal["one_to_one", "many_to_one", "one_to_many"]
    missing_match: Text


class AnchoredWindow(Contract):
    claim_id: Name
    period_binding: BindingReference
    unit_bindings: Annotated[list[BindingReference], Field(max_length=11)]
    check_id: Name
    labels_parameter: Name
    roster_period_parameter: Name | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Exact text or integer parameter naming the documented period from which the fixed eligible roster is drawn.",
    )


MAX_BOUND_COLUMNS = 64


class DataScope(Contract):
    bindings: Annotated[list[DataBinding], Field(min_length=1, max_length=MAX_BOUND_COLUMNS)]
    source_views: Annotated[list[Name], Field(min_length=1, max_length=12)]
    grain: Text
    eligible_records: Text
    unit_keys: Annotated[list[BindingReference], Field(
        max_length=MAX_ROW_KEY_COLUMNS,
        description="Complete source row key using binding IDs or exact stable column IDs. "
        "An empty list means each record in one pinned source is already a separate observation, without column keys or joins.",
    )]
    joins: Annotated[list[JoinRule], Field(max_length=12)] = Field(default_factory=list)
    units: UnitSpec
    time_window: Text
    missingness: Text
    require_complete_keys: StrictBool | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="True when every required observation key must be present, beyond uniqueness of observed keys.",
    )
    unbound_columns_rationale: Text | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Scientific rationale for leaving relevant or unresolved columns out of this runtime scope.",
    )
    source_order_claim_id: Name | None = Field(
        default=None, exclude_if=lambda item: item is None,
        description="Exact evidenced claim establishing that physical source row order is part of a measurement.",
    )
    anchored_window: AnchoredWindow | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Exact period selection from the projected study panel, anchored in accepted frozen evidence or a stated assumption.",
    )

    @model_validator(mode="after")
    def require_single_source_for_keyless_rows(self) -> "DataScope":
        if not self.unit_keys and (len(self.source_views) != 1 or self.joins):
            raise ValueError("Using one observation per source record requires one source view without joins.")
        return self


class ClaimSpec(Contract):
    id: Name
    statement: Text
    basis: Literal["supplied_fact", "interpretation", "conditional_assumption", "probe_observation"]
    evidence_keys: EvidenceReferences = Field(default_factory=list)
    depends_on: Annotated[list[Name], Field(max_length=12)] = Field(default_factory=list)


ParameterScalar = StrictInt | StrictBool | StrictStr
MAX_PARAMETER_ITEMS = 64
ParameterValue = ParameterScalar | Annotated[list[ParameterScalar], Field(max_length=MAX_PARAMETER_ITEMS, strict=True)]


def _normalize_parameter(kind: str, raw: ParameterScalar) -> ParameterScalar:
    if kind == "text" and isinstance(raw, str) and raw.strip():
        return raw
    if kind == "boolean" and type(raw) is bool:
        return raw
    if kind == "integer" and type(raw) is int:
        return raw
    if kind == "decimal" and isinstance(raw, str):
        try:
            value = Decimal(raw)
        except InvalidOperation:
            pass
        else:
            if value.is_finite() and len(value.as_tuple().digits) <= 200 and abs(value.adjusted()) <= 200:
                fixed = format(value, "f")
                return (fixed.rstrip("0").rstrip(".") if "." in fixed else fixed) if value else "0"
    raise ValueError("The method parameter value must match its declared type.")


class Parameter(Contract):
    name: Name
    kind: Literal[
        "text", "integer", "boolean", "decimal", "text_list", "integer_list", "boolean_list", "decimal_list", "month_span",
    ]
    value: ParameterValue = Field(description="Use a JSON array of the declared item type for list kinds, in scientific order.")

    @model_validator(mode="after")
    def normalize(self) -> "Parameter":
        if self.kind == "month_span":
            if (
                not isinstance(self.value, list) or len(self.value) != 2
                or any(not isinstance(label, str) or not MONTH_LABEL.fullmatch(label) or label.startswith("0000")
                       for label in self.value)
                or str(self.value[0]) > str(self.value[1])
            ):
                raise ValueError("A month_span has two ordered inclusive YYYY-MM endpoints.")
            return self
        scalar_kind, suffix, _ = self.kind.partition("_list")
        if suffix and isinstance(self.value, list):
            self.value = [_normalize_parameter(scalar_kind, item) for item in self.value]
        elif not suffix and not isinstance(self.value, list):
            self.value = _normalize_parameter(scalar_kind, self.value)
        else:
            raise ValueError("The method parameter value must match its declared scalar or list type.")
        return self


class StepInput(Contract):
    name: Name
    reference: Name
    access: Literal["binding_name", "table_column", "table_column_name"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Read a frozen label or select a named column from a declared table.",
    )
    column_name: Annotated[str, Field(min_length=1, max_length=160)] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Exact column label for table_column or table_column_name.",
    )


class StepOutput(Contract):
    id: Name
    meaning: Text
    shape: Literal["scalar", "series", "interval", "test", "bounds", "data", "check"]
    selectable_columns: Annotated[list[Annotated[str, Field(min_length=1, max_length=160)]],
                                 Field(min_length=1, max_length=96)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Exact DataFrame headers independently selectable by a later step.",
    )


class SolverCall(Contract):
    callable: Name = Field(description="One fully qualified public solver function.")
    algorithm: Name | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Exact lowercase algorithm selector for a solver with multiple algorithms.",
    )
    objective_gradient: Literal["analytic", "absolute_difference", "2-point", "3-point", "cs", "not_applicable"]
    controls: Annotated[list[Parameter], Field(max_length=16)] = Field(
        description="Exact scalar keyword values. Use options.<name> for settings in an options dictionary.",
    )

    @model_validator(mode="after")
    def validate_controls(self) -> "SolverCall":
        if "." not in self.callable:
            raise ValueError("Name the fully qualified public solver function.")
        if len({control.name for control in self.controls}) != len(self.controls):
            raise ValueError("Each solver control must have a unique name.")
        if any(isinstance(control.value, list) for control in self.controls):
            raise ValueError("Solver controls must be scalar.")
        if self.callable == "scipy.optimize.minimize" and (
            self.algorithm is None or self.objective_gradient == "not_applicable"
        ):
            raise ValueError("Seal the scipy.optimize.minimize method and objective differentiation mode.")
        return self


class SolutionIdentification(Contract):
    basis: Literal["full_rank", "positive_quadratic_penalty", "deterministic_tie_break", "other_proof"]
    max_free_parameters: Annotated[int, Field(ge=1)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Maximum fitted degrees of freedom after exact equality constraints, across all refits.",
    )
    min_design_directions: Annotated[int, Field(ge=1)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Minimum number of linearly independent fitted design directions required before a full-rank fit.",
    )
    penalty_parameter: Name | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Exact positive numerical step parameter used as the quadratic penalty on unresolved directions.",
    )


class SolverObjectiveScaling(Contract):
    method: Literal["initial_objective_magnitude", "fixed_factor"]
    divisor: Annotated[str, Field(pattern=r"^\d{1,16}(?:\.\d{1,16})?$")] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Exact positive constant used as the objective divisor in fixed_factor mode.",
    )
    rationale: Text

    @model_validator(mode="after")
    def validate_divisor(self) -> "SolverObjectiveScaling":
        if self.method == "fixed_factor":
            if self.divisor is None or Decimal(self.divisor) <= 0:
                raise ValueError("A fixed objective divisor must be positive.")
        elif self.divisor is not None:
            raise ValueError("Compute the divisor from the initial objective in every fit.")
        return self


class OptimizationSpec(Contract):
    objective: Text
    constraints: Text
    solver: SolverCall | None = Field(default=None, exclude_if=lambda value: value is None)
    identification: SolutionIdentification | None = Field(default=None, exclude_if=lambda value: value is None)
    scaling: SolverObjectiveScaling | None = Field(default=None, exclude_if=lambda value: value is None)
    solution_selection: Text = Field(
        description="How the fitted solution is uniquely selected, including any exact regularization or tie rule.",
    )
    numerical_recipe: Text = Field(
        description="The solver, objective scaling, derivative convention, starting point, convergence "
        "and feasibility tolerances, any post-fit projection or normalization, and action on failure.",
    )


class MethodSpec(Contract):
    id: Name
    version: Annotated[int, Field(ge=1)]
    definition: Text
    uses_instruments: StrictBool | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Whether this operation fits an instrumental-variable model requiring first-stage diagnostics.",
    )
    parameters: Annotated[list[Parameter], Field(max_length=32)] = Field(default_factory=list)
    optimization: OptimizationSpec | None = Field(default=None, exclude_if=lambda item: item is None)
    admissible_inputs: Text
    selection_rule: Text
    correctness: Text


class AnalysisStep(Contract):
    id: Name
    purpose: Literal["primary", "transformation", "diagnostic", "sensitivity", "data_check"]
    method: MethodSpec
    inputs: Annotated[list[StepInput], Field(min_length=1, max_length=MAX_BOUND_COLUMNS)]
    outputs: Annotated[list[StepOutput], Field(min_length=1, max_length=16)]
    depends_on: Annotated[list[Name], Field(max_length=16)] = Field(default_factory=list)
    prerequisite_claims: Annotated[list[Name], Field(max_length=16)] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
        description="Identification claims accepted with the policy before this step is dispatched.",
    )


class ResultDimension(Contract):
    name: Name
    indices: Annotated[list[Text], Field(min_length=1, max_length=20)]


class WaldArithmetic(Contract):
    reference: Literal["normal", "student_t"]
    null_value: Annotated[str, Field(pattern=r"^-?\d{1,15}(?:\.\d{1,12})?$")]
    reporting_transform: Literal["identity", "exponential"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Runner transformation from the fitted Wald scale into reported units. "
        "Both source programs supply the fitted estimate and its standard error before the transformation.",
    )


class TestCalibration(Contract):
    statistic: Text
    reference_rule: Text = Field(
        description="The null reference and its construction. For simulated or permuted draws, state the "
        "eligible draws and which observations to use for each refit, including failures.",
    )
    tail_formula: Text = Field(
        description="The exact p-value formula, including the tail and any denominator, ties, or observed assignment.",
    )
    tail_comparison: Literal["<", "<=", ">", ">=", "analytic"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="For one-sided tests, compare reference statistic to observed statistic. Use analytic for a distribution tail.",
    )


class InferenceSpec(Contract):
    procedure: Text
    uncertainty: Text
    standard_error_rule: Text | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Exact scale formula and finite-sample or reference-set divisor for the reported standard error.",
    )
    reference_distribution: Text | None = None
    null_hypothesis: Text | None = None
    tails: Literal["two_sided", "upper", "lower"] | None = None
    confidence_level: Annotated[str, Field(pattern=r"^0\.\d{1,10}$")] | None = None
    degrees_of_freedom_rule: Text | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Exact formula for degrees of freedom, defined over the eligible sample or inference groups.",
    )
    test_calibration: TestCalibration | None = Field(default=None, exclude_if=lambda item: item is None)
    wald: WaldArithmetic | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Wald test or equal-tailed marginal interval on one fitted scale. The runner can report "
        "the fitted coefficients directly or exponentiate their limits and estimate, retaining tests on the fitted scale.",
    )


class ResultSpec(Contract):
    id: Name
    effect_id: Name
    output_id: Name
    units: Text
    measures: Annotated[list[ResultMeasure], Field(min_length=1, max_length=10)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Exact numerical measures returned for every declared result cell.",
    )
    count_rule: Text | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Exact population and calculation for the count measure in each result cell.",
    )
    dimensions: Annotated[list[ResultDimension], Field(max_length=5)] = Field(default_factory=list)
    coverage: Literal["none", "scalar", "marginal", "joint"] = Field(
        description="Use none for point estimates without intervals, scalar for a standalone interval, "
        "marginal for separate intervals across a declared index, or joint for simultaneous indexed coverage.",
    )
    inference_meaning: Text
    inference: InferenceSpec | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Exact uncertainty, test or interval procedure for inferential measures.",
    )
    joint_coverage_rule: Text | None = None
    receipt_types: Annotated[list[Name], Field(
        min_length=1, max_length=12, description="Versioned result receipt identifiers, separate from scientific check names.",
    )]


class PartialRelease(Contract):
    withhold: Annotated[list[Name], Field(min_length=1, max_length=31)]
    justification: Text = Field(description="Why every remaining result is scientifically interpretable on its own.")


class CheckSpec(Contract):
    id: Name
    kind: Literal["diagnostic", "sensitivity", "data_check"]
    requirement: Annotated[Name, Field(
        description="Scientific assertion identifier, such as pre_assignment_placebo or unique_complete_observation_keys. Never use a result receipt type here.",
    )]
    step_id: Name
    purpose: Text
    decision_rule: Text | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Executable predicate for selecting among the declared outcomes, with the exact statistic, "
        "threshold or criterion, boundary rule, and sample scope.",
    )
    threshold_parameter: Name | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Name of the scalar numeric parameter on this check's step for a categorical pretreatment fit decision.",
    )
    required: bool
    valid_outcomes: Annotated[list[Name], Field(min_length=1, max_length=12)]
    adverse_outcomes: Annotated[list[Name], Field(max_length=11)] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Exact adverse labels from valid_outcomes. All remaining labels are passing labels.",
    )
    partial_release: PartialRelease | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Only for a local required data check. List all and only dependent result IDs. Omit to block all.",
    )
    on_failure: Text
    on_missing: Text
    on_inconclusive: Text


class ScientificPolicy(Contract):
    effects: Annotated[list[EffectSpec], Field(min_length=1, max_length=8)]
    data: DataScope
    claims: Annotated[list[ClaimSpec], Field(min_length=1, max_length=64)]
    steps: Annotated[list[AnalysisStep], Field(min_length=1, max_length=32)]
    checks: Annotated[list[CheckSpec], Field(max_length=24)]
    results: Annotated[list[ResultSpec], Field(min_length=1, max_length=32)]


def policy_digest(policy: ScientificPolicy, launch_fingerprint: str, frontier: tuple[tuple[str, int], ...]) -> str:
    science = policy.model_copy(deep=True)
    science.claims.sort(key=lambda claim: claim.id)
    for claim in science.claims:
        claim.evidence_keys.sort()
        claim.depends_on.sort()
    science.data.bindings.sort(key=lambda binding: binding.id)
    science.data.source_views.sort()
    science.checks.sort(key=lambda check: check.id)
    for check in science.checks:
        check.valid_outcomes.sort()
        if check.adverse_outcomes is not None:
            check.adverse_outcomes.sort()
    for step in science.steps:
        step.depends_on.sort()
        step.prerequisite_claims.sort()
        step.method.parameters.sort(key=lambda parameter: parameter.name)
    for result in science.results:
        result.receipt_types.sort()
        if result.measures is not None:
            result.measures.sort()
    return fingerprint({
        "contract": "experiment-policy-1",
        "launch_fingerprint": launch_fingerprint,
        "decision_frontier": sorted(frontier),
        "science": science.model_dump(mode="json"),
    })
