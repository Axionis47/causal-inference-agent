"""Scientific handoff types and validation independent of executable capabilities."""

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from functools import cache
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, StrictBool, StrictInt, StrictStr, model_validator

from backend.analysis_run.contracts import Contract, EvidenceKey, fingerprint

NAME_PATTERN = r"^[a-z][a-z0-9_.-]{0,79}$"
CALENDAR_LABEL = re.compile(r"(\d{4})-\d{2}(?:-\d{2})?")
MONTH_LABEL = re.compile(r"(\d{4})-(0[1-9]|1[0-2])")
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


def unique[T](values: Iterable[T], label: str) -> set[T]:
    items = list(values)
    if len(set(items)) != len(items):
        raise PolicyRejected(f"Duplicate {label}.")
    return set(items)


def require_subset(selected: Iterable[str], allowed: set[str], label: str) -> None:
    if not set(selected) <= allowed:
        raise PolicyRejected(f"{label} refers outside its declared scope.")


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
        max_length=12,
        description="Complete source row key using binding IDs or exact stable column IDs. "
        "An empty list means each record in one pinned source is already a separate observation, without column keys or joins.",
    )]
    joins: Annotated[list[JoinRule], Field(max_length=12)] = Field(default_factory=list)
    units: UnitSpec
    time_window: Text
    missingness: Text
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


def _encoded_container(value: ParameterValue) -> bool:
    if not isinstance(value, str) or not value.lstrip().startswith(("{", "[")):
        return False
    try:
        return isinstance(json.loads(value), (dict, list))
    except json.JSONDecodeError:
        return False
    except RecursionError:
        return True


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
    parameters: Annotated[list[Parameter], Field(max_length=32)] = Field(default_factory=list)
    optimization: OptimizationSpec | None = Field(default=None, exclude_if=lambda item: item is None)
    admissible_inputs: Text
    selection_rule: Text
    correctness: Text



_DIRECT_OPTIMIZER = re.compile(
    r"\b(?:numerical|iterative|constrained|quadratic) optimi[sz](?:ation|er|e)\b"
    r"|\b(?:quadratic|nonlinear) program(?:me?|ming)?\b"
    r"|\b(?:scipy\.optimize|slsqp|l-bfgs-b)\b",
    re.IGNORECASE,
)
_ALGEBRAIC_SOLUTION = re.compile(r"\b(?:closed[- ]form|algebraic solve|analytic solution)\b", re.IGNORECASE)
FULL_COLUMN_RANK_RULE = "Compare the rank of the fitted design matrix with its actual number of columns."


def require_declared_optimizer(step: "AnalysisStep") -> None:
    """Catch an explicit direct fit request from the authoritative selection rule."""
    method = step.method
    if (method.optimization is None and _DIRECT_OPTIMIZER.search(method.selection_rule)
            and not _ALGEBRAIC_SOLUTION.search(method.selection_rule)):
        raise PolicyRejected(
            f"Step {step.id} explicitly selects numerical optimization. Supply method.optimization "
            "with the objective, constraints, unique solution rule, scaling and exact solver, or give "
            "one complete algebraic or pinned statistical fitting recipe requiring no direct optimizer."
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
    required: bool
    valid_outcomes: Annotated[list[Name], Field(min_length=1, max_length=12)]
    adverse_outcomes: Annotated[list[Name], Field(max_length=11)] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Exact adverse labels from valid_outcomes. All remaining labels are passing labels.",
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
    finished: set[str] = set()
    active: list[str] = []

    def visit(key: str) -> None:
        if key in active:
            path = " -> ".join([*active[active.index(key):], key])
            raise PolicyRejected(f"A {label} cycle is not permitted: {path[:500]}.")
        if key in finished:
            return
        active.append(key)
        for dependency in dependencies[key]:
            if dependency not in dependencies:
                raise PolicyRejected(
                    f"Unknown {label} dependency {dependency} in {key}. "
                    f"Use only other declared {label} IDs: {', '.join(sorted(dependencies))}."
                )
            visit(dependency)
        active.pop()
        finished.add(key)

    for key in dependencies:
        visit(key)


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


def validate_row_identity(policy: ScientificPolicy, reviewed_identity_columns: set[str]) -> None:
    row_keys = set(policy.data.unit_keys)
    bound = {item.column_id for item in policy.data.bindings if item.id in row_keys}
    if reviewed_identity_columns and not (bound & reviewed_identity_columns):
        raise PolicyRejected(
            "The observation key must include a stable unit identifier supported by reviewed identity evidence. "
            "A measured or running value cannot stand in for that identifier."
        )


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


def _validate_anchored_window(policy: ScientificPolicy, bindings: set[str]) -> None:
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



_CONDITIONAL_ADJUSTMENT = re.compile(
    r"\b(?:conditional exchangeability|conditionally exchangeable|conditional unconfoundedness|conditionally unconfounded|"
    r"selection on observables|no (?:unmeasured|hidden) confound(?:ing|ers))\b",
    re.IGNORECASE,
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
    if baseline_adjustment_needed and not any(effect.adjustment_support for effect in policy.effects):
        raise PolicyRejected(
            "The independent study plan identifies baseline adjustment as necessary for causal interpretation. "
            "Bind adjustment_support on the affected effect, with its exchangeability and positivity claims "
            "and the empirical conditional_exposure_support diagnostic."
        )
    for effect in policy.effects:
        primary = steps[effect.primary_step]
        premises = [claims[identity].statement for identity in primary.prerequisite_claims]
        if assignment and assignment.kind == "aggregate_time_series":
            _contemporaneous_claim(effect, claims, primary)
        support = effect.adjustment_support
        if support is None:
            if _CONDITIONAL_ADJUSTMENT.search(" ".join([*premises, primary.method.definition])):
                raise PolicyRejected(
                    f"Effect {effect.id} relies on exchangeability after baseline adjustment. "
                    "Bind adjustment_support to the exchangeability and positivity claims and the "
                    "diagnostic that compares observed support across exposure groups."
                )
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
        if assessment is not None and len(assessment.valid_outcomes) > 1:
            rule = assessment.decision_rule or ""
            selector = re.match(r"Threshold parameter ([a-z][a-z0-9_.-]*)\.\s+\S", rule)
            parameter_name = selector[1] if selector else None
            step = steps.get(assessment.step_id)
            parameters = step.method.parameters if step else []
            if not any(item.name == parameter_name and item.kind in {"integer", "decimal"} for item in parameters):
                raise PolicyRejected(
                    f"Comparative trajectory check {assessment.id} assigns categorical outcomes to pretreatment fit. "
                    "Bind the exact threshold or reference quantile as a scalar method parameter on the check's step. "
                    "Start decision_rule with 'Threshold parameter <name>.' and give the exact comparison, "
                    "reference population if applicable, and outcome at equality. "
                    "When no categorical boundary is justified, link the actual numeric pretreatment diagnostic result."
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
        changes = _contemporaneous_claim(effect, claims, primary)
        if changes.statement == exposure.statement:
            raise PolicyRejected(
                f"Effect {effect.id} must state a separate premise about other changes that could "
                "invalidate the trajectory comparison, apart from exposure to the focal intervention."
            )
        if support.pre_intervention_assessment is not None:
            baseline = _linked_claim(support.pre_intervention_exposure_claim, claims, primary)
            if baseline is None or baseline.statement in {exposure.statement, changes.statement}:
                raise PolicyRejected(
                    f"Effect {effect.id} treats observations before the focal intervention as a baseline. "
                    "Bind pre_intervention_exposure_claim to a separate premise about whether those observations "
                    "could already reflect direct exposure or anticipation, and link it to the primary step. "
                    "If the timing cannot establish that premise, state it conditionally or justify the "
                    "prespecified selection of an unaffected baseline."
                )



_INSTRUMENTED_FIT = re.compile(
    r"\b(?:2sls|liml|two[- ]stage least squares|instrumental variables|limited[- ]information maximum likelihood)\b",
    re.IGNORECASE,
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

    for effect in policy.effects:
        primary = steps[effect.primary_step]
        method = primary.method
        fit_recipe = " ".join((method.id.replace("_", " "), method.definition, method.selection_rule))
        if not _INSTRUMENTED_FIT.search(fit_recipe):
            continue
        fit_steps = upstream(primary.id)
        strength = [
            check for check in policy.checks
            if check.requirement == "instrument_first_stage_strength" and check.kind == "diagnostic"
            and check.step_id in fit_steps
        ]
        if not strength:
            raise PolicyRejected(
                f"Effect {effect.id} uses an instrumental-variable fit. Bind a diagnostic check with "
                "requirement instrument_first_stage_strength to the primary operation or one of its actual dependencies. "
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
    calibration = inference.test_calibration
    formula = calibration.tail_formula
    supplies_draws = re.search(
        r"\b(?:permut\w+|placebo\w*|resampl\w+|randomi[sz]ation|bootstrap\w*)\b",
        " ".join((inference.reference_distribution or "", calibration.reference_rule)),
        re.IGNORECASE,
    )
    if not supplies_draws and not re.search(r"\b(?:I|indicator)\s*\(", formula):
        return
    formula = formula.replace("≤", "<=").replace("≥", ">=")
    operators = set(re.findall(r"\breference_statistic\s*(<=|>=|<|>)\s*observed_statistic\b", formula))
    valid = {"<", "<="} if inference.tails == "lower" else {">", ">="}
    if not operators or not operators <= valid:
        operators_text = " or ".join(sorted(valid))
        raise PolicyRejected(
            f"Result {result.id} uses a {inference.tails}-tail finite reference test. Write its signed "
            f"tail_formula predicate as reference_statistic {operators_text} observed_statistic, choosing the exact tie rule. "
            "The direction describes the sealed test statistic rather than the sign or interpretation of the effect. "
            "Retain the exact reference eligibility, denominator and stated null."
        )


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


def validate_policy(
    policy: ScientificPolicy, columns: set[str], evidence: set[str], *, require_execution_contract: bool = False,
) -> None:
    """Check exact study references and the common meaning of a method handoff."""
    _require_nonempty_text(policy.model_dump(mode="json"))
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
        require_subset((rule.left_view, rule.right_view), set(policy.data.source_views), "Join view")
        require_subset(unique(rule.key_bindings, "join key"), bindings, "Join key")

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
        if require_execution_contract and any(
            isinstance(value, str) and re.search(r"(?i)\b(?:yyyy|xxxx)[-/]\d{1,2}\b", value)
            for parameter in step.method.parameters
            for value in (parameter.value if isinstance(parameter.value, list) else [parameter.value])
        ):
            raise PolicyRejected(f"Step {step.id} contains a calendar placeholder. Use the intervention's exact anchored labels or record a scientific limitation.")
        if require_execution_contract and policy.data.anchored_window is None and any(
            isinstance(parameter.value, list) and len(parameter.value) > 1
            and all(isinstance(value, str) and CALENDAR_LABEL.fullmatch(value) for value in parameter.value)
            for parameter in step.method.parameters
        ):
            raise PolicyRejected(f"Step {step.id} specifies fixed calendar periods without a sealed anchored window.")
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
        if outputs[result.output_id][0] in {effect.primary_step for effect in policy.effects} and result.id not in listed:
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
        if check.required and check.requirement == "pre_assignment_placebo":
            method = steps[check.step_id].method
            description = " ".join((method.definition, method.admissible_inputs, method.selection_rule, method.correctness))
            optional_placebo = (
                r"\boptional\s+(?:(?:pre[- ]assignment|pre[- ]treatment|baseline|prior|diagnostic)\s+){0,2}placebo\b"
                r"|\bplacebo\s+(?:check\s+)?(?:(?:is|may\s+be|can\s+be)\s+)?optional\b"
            )
            if re.search(optional_placebo, description, re.I):
                raise PolicyRejected("A required pre-assignment placebo cannot be optional in the operation specification.")
        offered = unique(check.valid_outcomes, "check outcome")
        if check.adverse_outcomes is not None:
            adverse = unique(check.adverse_outcomes, "adverse check outcome")
            require_subset(adverse, offered, "Adverse check outcome")
            if not offered - adverse:
                raise PolicyRejected(f"Check {check.id} must declare a passing outcome.")
        elif require_execution_contract:
            raise PolicyRejected(f"Check {check.id} must declare adverse_outcomes. Use an empty list for passing labels only.")

    _validate_anchored_window(policy, bindings)

    if len(policy.data.unit_keys) > 1:
        strict = bool(re.search(
            r"\b(?:no missing|complete (?:coverage|observations|records|panel)|every required|each required|"
            r"must (?:be present|exist)|missing (?:records|rows|periods) (?:are|is) (?:not allowed|a failure))\b",
            policy.data.missingness, re.I,
        ))
        accepted = {"unique_complete_observation_keys"} if strict else {
            "unique_observation_keys", "unique_complete_observation_keys",
        }
        structural = [
            check for check in policy.checks if check.kind == "data_check" and check.required
            and check.requirement in accepted and steps[check.step_id].purpose in {"transformation", "data_check", "primary"}
            and check.on_failure == "data_feasibility_failure"
        ]
        if not structural:
            wanted = "unique_complete_observation_keys" if strict else "unique_observation_keys"
            raise PolicyRejected(
                f"The composite observation key requires a CheckSpec with requirement {wanted}, "
                "kind data_check, required true, and on_failure data_feasibility_failure. "
                "Attach it to the operation that validates the key before using the records."
            )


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
