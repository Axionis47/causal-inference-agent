"""Scientific choices required by the current Design seal."""


import pytest
from test_analysis_run import RELATION, make_study
from test_experiment_handoff import COLUMNS, begin, draft, get_design

from backend.analysis_run.design_contracts import SafeEvidence, ScientificReview
from backend.analysis_run.handoffs import (
    material_subjects,
    require_effect_target_scope,
    validate_material_review,
    validate_temporal_evidence,
)
from backend.analysis_run.policy import (
    AnchoredWindow,
    CheckSpec,
    DataBinding,
    InferenceSpec,
    Parameter,
    PolicyRejected,
)
from backend.analysis_run.policy import (
    TestCalibration as Calibration,
)
from backend.analysis_run.policy_bindings import anchored_parameters, bind_anchored_parameters
from backend.analysis_run.policy_support import validate_instrumented_fit_support, validate_method_reporting
from backend.analysis_run.policy_validation import validate_policy
from backend.integration.experiment_design import _decode_policy_bindings


def anchor(labels=None):
    policy = draft().policy
    policy.data.bindings.append(DataBinding(id="month", column_id=COLUMNS[3], meaning="Payroll month", value_type="text"))
    policy.data.anchored_window = AnchoredWindow(
        claim_id="eligibility", period_binding="month", unit_bindings=["worker"],
        check_id="panel_complete", labels_parameter="periods", roster_period_parameter="roster_month",
    )
    policy.steps[0].method.parameters.extend([
        Parameter(name="periods", kind="text_list", value=labels or ["2026-01", "2026-02", "2026-03"]),
        Parameter(name="roster_month", kind="text", value="2025-12"),
    ])
    policy.checks.append(CheckSpec(
        id="panel_complete", kind="data_check", requirement="anchored_panel_complete", step_id="main",
        purpose="Require every eligible worker in each sealed month.", required=True,
        valid_outcomes=["complete"], adverse_outcomes=[], on_failure="data_feasibility_failure",
        on_missing="data_feasibility_failure", on_inconclusive="data_feasibility_failure",
    ))
    return policy


def assessment(policy):
    return ScientificReview.model_validate({
        "action": "accept", "summary": "The frozen design supports the exact choices.",
        "needs_anchored_periods": policy.data.anchored_window is not None,
        "needs_anchored_roster": policy.data.anchored_window is not None,
        "assessments": [
            {**item.model_dump(), "status": "resolved", "rationale": "Reviewed the exact obligation.",
             "evidence_keys": [RELATION], "claim_ids": ["eligibility"]}
            for item in material_subjects(policy)
        ],
    })


def test_calendar_labels_require_an_anchor_and_a_feasibility_gate():
    policy = anchor()
    validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)
    unanchored = policy.model_copy(deep=True)
    unanchored.data.anchored_window = None
    with pytest.raises(PolicyRejected):
        validate_policy(unanchored, set(COLUMNS), {RELATION}, require_execution_contract=True)
    policy.checks[0].required = False
    with pytest.raises(PolicyRejected):
        validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)


def test_check_step_receives_only_unambiguous_declared_anchored_literals():
    policy = anchor()
    expected = anchored_parameters(policy)
    gate = policy.steps[0].model_copy(deep=True)
    gate.id = "check_periods"
    gate.method.parameters.clear()
    policy.steps.append(gate)
    policy.checks[0].step_id = gate.id
    original = policy.model_copy(deep=True)

    bind_anchored_parameters(policy)
    assert anchored_parameters(policy) == expected
    assert gate.method.parameters[0] is not policy.steps[0].method.parameters[1]

    conflicting = original.steps[0].model_copy(deep=True)
    conflicting.method.parameters[1].value = ["2026-01"]
    original.steps.append(conflicting)
    bind_anchored_parameters(original)
    with pytest.raises(PolicyRejected):
        anchored_parameters(original)


@pytest.mark.parametrize(("kind", "labels", "roster"), [
    ("text", ["2026-03", "2026-01"], "2025-12"),
    ("integer", [2026, 2027], 2025),
])
def test_inline_anchor_parameters_preserve_order_and_type(kind, labels, roster):
    policy = anchor()
    raw = policy.model_dump(mode="json")
    raw["data"]["bindings"][-1]["value_type"] = kind
    raw["data"]["anchored_window"].update(period_labels=list(map(str, labels)), roster_period=str(roster))
    del raw["steps"][0]["method"]["parameters"][1:]
    decoded = _decode_policy_bindings({"policy": raw}, {})
    restored = type(policy).model_validate(decoded["policy"])
    validate_policy(restored, set(COLUMNS), {RELATION}, require_execution_contract=True)
    assert anchored_parameters(restored) == (
        Parameter(name="periods", kind=f"{kind}_list", value=labels),
        Parameter(name="roster_month", kind=kind, value=roster),
    )


def test_anchor_needs_reviewed_lineage_and_a_scientific_timing_decision():
    policy = anchor()
    evidence = {RELATION: SafeEvidence(key=RELATION, value="The first quarter following rollout.", status="proposed")}
    with pytest.raises(PolicyRejected):
        validate_temporal_evidence(policy, evidence)
    evidence[RELATION].status = "reviewed"
    validate_temporal_evidence(policy, evidence)
    evidence[RELATION].masked = True
    with pytest.raises(PolicyRejected):
        validate_temporal_evidence(policy, evidence)
    review = assessment(policy)
    next(item for item in review.assessments if item.kind == "timing").status = "unresolved"
    with pytest.raises(PolicyRejected, match="unresolved"):
        validate_material_review(policy, review, {RELATION})
    policy.claims[0].basis = "conditional_assumption"
    policy.claims[0].statement = "Assume the 2026 export is from the rollout."
    validate_temporal_evidence(policy, {})
    review = assessment(policy)
    with pytest.raises(PolicyRejected):
        validate_material_review(policy, review, {RELATION})
    next(item for item in review.assessments if item.kind == "timing").status = "conditional"
    validate_material_review(policy, review, {RELATION})


def test_inference_must_name_the_null_reference_and_tail_rule():
    policy = draft().policy
    result = policy.results[0]
    result.measures = ["estimate", "p_value"]
    with pytest.raises(PolicyRejected):
        validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)
    result.inference = InferenceSpec(procedure="Compare absolute office-mean differences.", uncertainty="Enumerate assignments.")
    with pytest.raises(PolicyRejected):
        validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)
    result.inference.reference_distribution = "Uniform over all six allocations of four offices to two offers."
    result.inference.null_hypothesis = "The offer has no effect for any enrolled office."
    result.inference.tails = "upper"
    result.inference.test_calibration = Calibration(
        statistic="Absolute mean difference", reference_rule="All six draws",
        tail_formula="Fraction at least as extreme as observed", tail_comparison=">=",
    )
    validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)
    policy.data.require_complete_keys = False
    policy.steps[0].method.uses_instruments = False
    validate_method_reporting(policy)
    result.inference.test_calibration.tail_comparison = "<="
    with pytest.raises(PolicyRejected):
        validate_method_reporting(policy)


def test_instrumental_fit_needs_a_linked_strength_diagnostic():
    policy = draft(method="cluster.uniform_fixed_count").policy
    method = policy.steps[0].method
    method.definition = "Compare an instrumented estimate with the result of a 2SLS sensitivity check."
    method.uses_instruments = False
    validate_instrumented_fit_support(policy)
    method.uses_instruments = True
    with pytest.raises(PolicyRejected):
        validate_instrumented_fit_support(policy)
    policy.checks[0].requirement = "instrument_first_stage_strength"
    validate_instrumented_fit_support(policy)


def test_identification_bounds_are_not_a_confidence_interval():
    policy = draft().policy
    policy.steps[0].outputs[0].shape = "bounds"
    policy.results[0].coverage = "none"
    policy.results[0].measures = ["lower", "upper"]
    policy.results[0].inference_meaning = "Identification bounds under monotone selection."
    validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)


def test_review_cannot_skip_material_subjects_or_ignore_a_fixed_roster():
    policy = anchor()
    review = assessment(policy)
    validate_material_review(policy, review, {RELATION})
    review.needs_anchored_roster = False
    with pytest.raises(PolicyRejected):
        validate_material_review(policy, review, {RELATION})
    review.needs_anchored_roster = True
    review.assessments.pop()
    with pytest.raises(PolicyRejected):
        validate_material_review(policy, review, {RELATION})


def test_calendar_selection_and_roster_require_distinct_explicit_decisions():
    policy = anchor()
    policy.data.anchored_window.roster_period_parameter = None
    review = assessment(policy)
    with pytest.raises(PolicyRejected, match="roster period"):
        validate_material_review(policy, review, {RELATION})
    review.needs_anchored_roster = False
    validate_material_review(policy, review, {RELATION})
    review.needs_anchored_periods = None
    with pytest.raises(PolicyRejected, match="Calendar selection"):
        validate_material_review(policy, review, {RELATION})


def test_a_calendar_retarget_requires_explicit_effect_reopening():
    policy = anchor()
    revised = policy.model_copy(deep=True)
    labels, _ = anchored_parameters(revised)
    labels.value = ["2025-01", "2025-02", "2025-03"]
    with pytest.raises(PolicyRejected):
        require_effect_target_scope(policy, revised, [])
    require_effect_target_scope(policy, revised, ["main_effect"])


def test_unresolved_calendar_anchor_is_visible_and_cannot_release_a_policy(owner, monkeypatch):
    assignment = "The new schedule started on March 1. The export uses YYYY-MM."
    study = make_study(owner, assignment_text=assignment)

    def inspect(response, payload):
        if not isinstance(response, ScientificReview):
            return response
        timing_evidence = next(row["evidence_handle"] for row in payload["evidence"] if row["value"] == assignment)
        return ScientificReview(
            action="unresolved", summary="The frozen export does not link a calendar year to the intervention.",
            limitation_evidence_keys=[timing_evidence],
        )

    run, _ = begin(owner, study, draft(study), monkeypatch, edit=inspect)
    view = get_design(owner, run)
    assert view["policy"] is None
    assert view["disposition"]["kind"] == "scientific_limitation"
    assert view["disposition"]["evidence_keys"] == ["dataset.study_process.assignment-law"]
