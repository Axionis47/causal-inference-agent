"""Saved Design handoff views and controller work records."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, TypeAdapter, model_validator

from backend.analysis_run.contracts import (
    AnchorKind,
    Contract,
    EvidenceKey,
    EvidenceQuery,
    Fingerprint,
    UtcTime,
)
from backend.analysis_run.design_synthesis import SynthesisFinding, SynthesisUpdate
from backend.analysis_run.design_temporal import TemporalRequest
from backend.analysis_run.policy import (
    MAX_PARAMETER_ITEMS,
    MAX_ROW_KEY_COLUMNS,
    AssignmentGrain,
    ColumnID,
    EvidenceReferences,
    Name,
    ScientificPolicy,
    Text,
)

DispositionKind = Literal[
    "scientific_limitation", "operational_incomplete", "operational_failure", "data_feasibility_failure",
]
DesignStage = Literal["evidence_only", "queued", "designing", "policy_accepted", "disposition"]
DesignPhase = Literal[
    "coverage", "skeptic_plan", "author_plan", "proposal", "critique", "reconsider",
    "coding_review", "seal", "accepted", "stopped",
]


class DesignDisposition(Contract):
    kind: DispositionKind
    reason: str
    evidence_keys: list[str] = Field(default_factory=list)
    retryable: bool = False


class Coverage(Contract):
    reviewed: int = 0
    total: int = 0


class PolicySnapshot(Contract):
    run_id: UUID
    selection_sha256: Fingerprint
    question_sha256: Fingerprint
    dataset_version_id: UUID
    dataset_sha256: Fingerprint
    context_revision_id: UUID
    context_sha256: Fingerprint
    column_roster_sha256: Fingerprint
    authority: str


class DecisionRevision(Contract):
    id: Name
    revision: int


class MaterialSubject(Contract):
    kind: Literal["effect", "cohort", "timing", "claim", "method", "check", "result"]
    id: Name


class MaterialAssessment(MaterialSubject):
    status: Literal["resolved", "conditional", "unresolved"]
    rationale: Annotated[str, Field(min_length=1, max_length=512, description="One short sentence supporting this exact assessment.")]
    evidence_keys: EvidenceReferences = Field(default_factory=list)
    claim_ids: Annotated[list[Name], Field(max_length=12)] = Field(default_factory=list)


class PolicySummary(Contract):
    revision: int
    digest: Fingerprint
    created_at: UtcTime
    is_current: bool


class ImplementationGap(Contract):
    decision_ids: Annotated[list[Name], Field(min_length=1, max_length=16)]
    result_ids: Annotated[list[Name], Field(min_length=1, max_length=32)]
    effect_target_ids: Annotated[list[Name], Field(max_length=8)] = Field(default_factory=list)
    ambiguity: Text
    alternatives: Text


class SelectionRuleReview(Contract):
    step_id: Name
    kind: Literal["fixed", "data_adaptive", "ambiguous"]
    procedure: Text = Field(description="Exact selection rule from the policy. Identify any free numerical choice.")


class ImplementationReview(Contract):
    selection_rules: list[SelectionRuleReview] = Field(default_factory=list, max_length=32, exclude_if=lambda items: not items)
    summary: Text
    gaps: Annotated[list[ImplementationGap], Field(max_length=8)]


class ReviewReceipt(Contract):
    draft_sha256: Fingerprint
    requirements_sha256: Fingerprint
    review: ImplementationReview


class PolicyRecord(Contract):
    revision: int
    digest: Fingerprint
    snapshot: PolicySnapshot
    scientific_policy: ScientificPolicy
    decision_frontier: list[DecisionRevision]
    closure_sha256: Fingerprint
    coding_review: ReviewReceipt | None = Field(default=None, exclude_if=lambda item: item is None)
    created_at: UtcTime
    material_review: list[MaterialAssessment] = Field(default_factory=list, exclude_if=lambda value: not value)


class CodingEnvironment(Contract):
    python: Literal["3.12"] = "3.12"
    requirements_sha256: Fingerprint
    packages: dict[str, str]


class CodingHandoff(Contract):
    policy: PolicyRecord
    environment: CodingEnvironment
    column_names: dict[str, str] = Field(default_factory=dict)


class HistoricalHandoff(Contract):
    policy: PolicyRecord
    is_current: bool


class ColumnRelevance(Contract):
    column_ids: Annotated[list[ColumnID], Field(min_length=1, max_length=32)]
    disposition: Literal["relevant", "unused", "unresolved"]
    reason: Text


class CoverageReview(Contract):
    groups: Annotated[list[ColumnRelevance], Field(min_length=1, max_length=32)]
    synthesis_updates: Annotated[list[SynthesisUpdate], Field(max_length=3)] = Field(default_factory=list)


class Inquiry(Contract):
    kind: AnchorKind
    id: Annotated[str, Field(min_length=1, max_length=250)]


class ProbeRequest(Contract):
    name: Literal["distinct_metadata_keys", "stable_column_id_format"]
    keys: Annotated[list[EvidenceKey], Field(min_length=1, max_length=32)]


class RequestedBreakdown(Contract):
    question_excerpt: Annotated[str, Field(min_length=1, max_length=400)]
    labels: Annotated[list[Text], Field(min_length=2, max_length=20)]


class SourceRowKey(Contract):
    columns: Annotated[list[Text], Field(min_length=1, max_length=MAX_ROW_KEY_COLUMNS, description="Exact CSV column names.")]
    evidence_keys: Annotated[list[EvidenceKey], Field(min_length=1, max_length=16)]


class StudyPlan(Contract):
    source_row_key: SourceRowKey | None = Field(default=None, exclude_if=lambda value: value is None)
    premise: Text
    baseline_adjustment_needed: bool | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Whether the frozen study requires baseline covariate adjustment for causal identification.",
    )
    assignment_grain: AssignmentGrain | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Assignment grain determined independently from the frozen study procedure.",
    )
    assignment_group_observed: bool | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="For shared groups, whether the frozen records establish a source key for the actual assignment group.",
    )
    pre_intervention_comparison_available: bool | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Whether the question depends on a comparison trajectory and frozen pre-intervention observations can assess its fit.",
    )
    requested_breakdowns: Annotated[list[RequestedBreakdown], Field(max_length=4)] = Field(
        default_factory=list, exclude_if=lambda value: not value,
        description="Separate result groups with exact labels explicitly enumerated in the user's question.",
    )
    probes: Annotated[list[ProbeRequest], Field(max_length=4)] = Field(default_factory=list)
    temporal_checks: Annotated[list[TemporalRequest], Field(max_length=4)] = Field(default_factory=list)


class WorkPlan(StudyPlan):
    scope_handles: Annotated[list[Name], Field(max_length=16)] = Field(default_factory=list)


class Investigation(StudyPlan):
    inquiries: Annotated[list[Inquiry], Field(max_length=16)] = Field(default_factory=list)
    exact_keys: Annotated[list[EvidenceKey], Field(max_length=32)] = Field(default_factory=list)


class DecisionProposal(Contract):
    id: Name
    statement: Text
    evidence_keys: EvidenceReferences = Field(default_factory=list)
    depends_on: Annotated[list[Name], Field(max_length=16)] = Field(default_factory=list)


class ScientificProposal(Contract):
    policy: ScientificPolicy | None
    decisions: Annotated[list[DecisionProposal], Field(max_length=104)] = Field(default_factory=list)
    limitation: str | None = None
    evidence_keys: EvidenceReferences = Field(default_factory=list)

    @model_validator(mode="after")
    def selected_outcome(self) -> "ScientificProposal":
        if (self.policy is None) == (not self.limitation):
            raise ValueError("Submit either a scientific policy or an evidenced limitation.")
        return self


class PolicySubmission(ScientificProposal):
    policy: ScientificPolicy
    limitation: None = None


class LimitationSubmission(ScientificProposal):
    policy: None
    limitation: Text
    evidence_keys: Annotated[list[EvidenceKey], Field(min_length=1, max_length=32)]


STEP_INPUT_REFERENCES = {
    "table": "table_id", "column_values": "binding_id", "column_label": "binding_id", "output": "output_id",
    "table_column": "table_id", "table_column_label": "table_id",
}


def scientific_response_schema() -> dict[str, object]:
    schema = TypeAdapter(PolicySubmission | LimitationSubmission).json_schema()
    binding = schema["$defs"]["DataBinding"]
    binding["properties"]["column_id"] = {
        "type": "string",
        "description": "Exact column selector from column_bindings.binding_id.",
    }
    result = schema["$defs"]["ResultSpec"]
    result["required"].extend(("inference", "measures"))
    result["properties"]["measures"] = next(
        option for option in result["properties"]["measures"]["anyOf"] if option.get("type") == "array"
    )
    output = schema["$defs"]["StepOutput"]
    fields = output["properties"]
    non_table_fields = {name: value for name, value in fields.items() if name != "selectable_columns"}
    schema["$defs"]["StepOutput"] = {"anyOf": [
        {**output, "properties": {**fields, "shape": {"type": "string", "enum": ["data"]}}},
        {**output, "properties": {**non_table_fields, "shape": {
            "type": "string", "enum": [shape for shape in fields["shape"]["enum"] if shape != "data"],
        }}},
    ]}
    method = schema["$defs"]["MethodSpec"]
    for model, field in (("DataScope", "require_complete_keys"), ("MethodSpec", "uses_instruments")):
        definition = schema["$defs"][model]
        definition["required"].append(field)
        definition["properties"][field] = {"type": "boolean", "description": definition["properties"][field]["description"]}
    schema["$defs"]["EffectSpec"]["required"].append("adjustment_support")
    method["required"].append("optimization")
    method["properties"]["optimization"]["description"] = (
        "Give the complete optimization object when the implementation calls an optimizer directly. "
        "Use null for an exact algebraic calculation or a pinned statistical fit."
    )
    check = schema["$defs"]["CheckSpec"]
    check["properties"]["on_failure"]["description"] = (
        "For an anchored or other required feasibility check, use the exact literal data_feasibility_failure."
    )
    anchored = schema["$defs"]["AnchoredWindow"]
    anchored["required"].remove("labels_parameter")
    span = {
        "type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "string"},
        "description": "Two inclusive YYYY-MM endpoints covering every month between them.",
    }
    labels = {
        "description": f"The exact ordered period labels from the frozen timing premise, up to {MAX_PARAMETER_ITEMS}.",
        "anyOf": [
            {"type": "array", "items": {"type": kind}, "minItems": 1, "maxItems": MAX_PARAMETER_ITEMS}
            for kind in ("string", "integer")
        ],
    }
    anchored["properties"]["labels_parameter"]["description"] = (
        "Optional parameter name. The method parameter is filled from the declared labels or month span."
    )
    anchored["properties"]["roster_period_parameter"]["description"] = (
        "Optional parameter name. The method parameter is filled from roster_period when supplied."
    )
    anchored["properties"]["roster_period"] = {
        "description": "The exact period defining a documented fixed eligible roster, if applicable.",
        "anyOf": [{"type": kind} for kind in ("string", "integer", "null")],
    }
    anchored["properties"]["check_id"]["description"] = (
        "Exact id of the required period-coverage entry in policy.checks. "
        "That entry's step_id must reference an existing policy.steps entry."
    )
    schema["$defs"]["AnchoredWindow"] = {"anyOf": [
        {**anchored, "required": [*anchored["required"], "period_labels"],
         "properties": {**anchored["properties"], "period_labels": labels}},
        {**anchored, "required": [*anchored["required"], "month_span"],
         "properties": {**anchored["properties"], "month_span": span}},
    ]}
    inputs = schema["$defs"]["StepInput"]
    fields = inputs["properties"]
    alternatives = []
    for kind, selector in STEP_INPUT_REFERENCES.items():
        properties = {
            "name": fields["name"],
            "kind": {"type": "string", "enum": [kind]},
            selector: {"type": "string"},
        }
        if kind.startswith("table_column"):
            properties["column_name"] = {"type": "string"}
        alternatives.append({"type": "object", "required": list(properties), "properties": properties})
    schema["$defs"]["StepInput"] = {"anyOf": alternatives}
    return schema



class ScientificObjection(Contract):
    evidence_key: EvidenceKey
    decision_ids: Annotated[list[Name], Field(min_length=1, max_length=16)]
    explanation: Text
    effect_target_ids: Annotated[list[Name], Field(max_length=8)] = Field(
        default_factory=list, exclude_if=lambda value: not value,
        description="Exact effect IDs whose causal target this objection reopens.",
    )


class ScopeResolution(Contract):
    effect_id: Name
    issue: Literal["baseline_selection", "recurring_variation", "dependence"]
    resolution: Literal["modeled", "removed_by_design", "conditional"]
    procedure: Text = Field(description="Exact fitted terms or design operations that address the issue.")
    justification: Text = Field(description="Scientific support for the choice, including the consequences of any omissions.")
    claim_id: Name | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Required for a conditional resolution. Cite the effect's exact prerequisite or omit this field.",
    )


class ScientificChecks(Contract):
    scope_resolutions: list[ScopeResolution] = Field(default_factory=list, max_length=24, exclude_if=lambda items: not items)
    identification: Text
    counterfactual: Text
    mean_structure: Text
    inference_support: Text
    numerical_contract: Text


class ScientificReview(Contract):
    action: Literal["accept", "material_objection", "evidence_needed", "unresolved"]
    summary: Text
    scientific_checks: ScientificChecks | None = Field(default=None, exclude_if=lambda item: item is None)
    followup: WorkPlan | None = None
    objections: Annotated[list[ScientificObjection], Field(max_length=8)] = Field(default_factory=list)
    limitation_evidence_keys: EvidenceReferences = Field(default_factory=list)
    assessments: Annotated[list[MaterialAssessment], Field(max_length=168)] = Field(default_factory=list)
    needs_anchored_periods: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    needs_anchored_roster: bool | None = Field(default=None, exclude_if=lambda value: value is None)


class SavedDecision(DecisionProposal):
    revision: int
    dependencies: list[DecisionRevision]


class EvidenceReceipt(Contract):
    role: Literal["author", "skeptic", "followup"]
    query: Fingerprint
    request: EvidenceQuery | None = None
    response_sha256: Fingerprint
    delivered_keys: list[str]
    scope_exhausted: bool
    delivery_complete: bool
    masked: bool = False


class ScopeDisposition(Contract):
    disposition: Literal["relevant", "unused", "unresolved"]
    reason: str
    inventory_sha256: Fingerprint
    revision: int = 1


class PendingInquiry(Contract):
    role: Literal["author", "skeptic", "followup"]
    plan: Investigation


class PendingLimitation(Contract):
    originating_phase: Literal["proposal", "reconsider"]
    reason: Text
    evidence_keys: EvidenceReferences


class LimitationReview(Contract):
    action: Literal["accept", "reconsider"]
    summary: Text
    evidence_keys: EvidenceReferences


class ScientificChallengeReceipt(Contract):
    input_sha256: Fingerprint
    summary: Text
    checks: ScientificChecks


MAX_REVIEW_ITEMS = 96
InputDecision = Literal["allow", "withhold", "uncertain"]


class InputVerdict(Contract):
    item: int = Field(strict=True, ge=0)
    decision: InputDecision


class InputReview(Contract):
    verdicts: list[InputVerdict] = Field(min_length=1, max_length=MAX_REVIEW_ITEMS)


class DesignCheckpoint(Contract):
    input_reviews: dict[Fingerprint, InputDecision] = Field(default_factory=dict, exclude_if=lambda items: not items)
    phase: DesignPhase = "coverage"
    coverage: dict[str, ScopeDisposition] = Field(default_factory=dict)
    inventory_cursor: str | None = None
    inventory_pages: int = 0
    synthesis: list[SynthesisFinding] = Field(default_factory=list)
    required_evidence_keys: list[str] = Field(default_factory=list)
    probe_fingerprints: list[Fingerprint] = Field(default_factory=list)
    probe_notes: list[str] = Field(default_factory=list)
    temporal_observations: list[dict[str, object]] = Field(default_factory=list)
    receipts: list[EvidenceReceipt] = Field(default_factory=list)
    evidence: dict[str, "SafeEvidence"] = Field(default_factory=dict)
    pending_inquiry: PendingInquiry | None = None
    pending_rejected_proposal: ScientificProposal | None = Field(default=None, exclude_if=lambda value: value is None)
    plans: list[Investigation] = Field(default_factory=list)
    proposal: ScientificProposal | None = None
    pending_proposal: ScientificProposal | None = None
    pending_limitation: PendingLimitation | None = Field(default=None, exclude_if=lambda item: item is None)
    limitation_objection: LimitationReview | None = Field(default=None, exclude_if=lambda item: item is None)
    decisions: list[SavedDecision] = Field(default_factory=list)
    open_decisions: list[str] = Field(default_factory=list)
    open_effect_targets: list[Name] = Field(default_factory=list)
    objections: list[ScientificObjection] = Field(default_factory=list)
    review_digest: Fingerprint | None = None
    coding_reviews: list[ReviewReceipt] = Field(default_factory=list, max_length=2)
    scientific_challenge: ScientificChallengeReceipt | None = Field(default=None, exclude_if=lambda item: item is None)
    scientific_review: ScientificReview | None = None
    active_policy_revision: int | None = None
    disposition: DesignDisposition | None = None
    active_delivery_id: int | None = None
    model_calls: int = 0
    model_tokens_reserved: int = 0
    model_tokens_observed: int = 0
    output_cutoffs: dict[str, int] = Field(default_factory=dict, exclude_if=lambda value: not value)
    pending_model_calls: dict[str, int] = Field(default_factory=dict)
    pending_model_repairs: dict[str, list[str]] = Field(default_factory=dict)
    followups: int = 0


class SafeEvidence(Contract):
    key: str
    value: str
    status: str | None = None
    basis: str | None = None
    qualifications: str = ""
    timing: str = ""
    conditions: str = ""
    participants: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    conflicts_with: list[str] = Field(default_factory=list)
    masked: bool = False


DesignCheckpoint.model_rebuild()


class DesignView(Contract):
    scientific_challenge: ScientificChallengeReceipt | None = None
    decisions: list[SavedDecision] = Field(default_factory=list)
    objections: list[ScientificObjection] = Field(default_factory=list)
    state: DesignStage
    phase: DesignPhase | None
    coverage: Coverage
    policy: PolicyRecord | None
    coding_reviews: list[ReviewReceipt] = Field(default_factory=list)
    disposition: DesignDisposition | None
    history: list[PolicySummary]
