"""Scientific choices required by the current Design seal."""

import json
from types import SimpleNamespace
from uuid import UUID

import pytest
from test_analysis_run import RELATION, make_study, start
from test_experiment_handoff import draft, get_design, scripted, settings_for_design  # noqa: F401

from backend import model_access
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
    anchored_parameters,
    bind_anchored_parameters,
    validate_policy,
)
from backend.integration.experiment_design import _decode_policy_bindings, process

COLUMNS = tuple(f"{index:032x}" for index in range(1, 6))


def anchor(policy, labels=None):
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


def scientific_policy():
    return draft(SimpleNamespace(columns=COLUMNS)).policy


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


def test_ordered_calendar_labels_require_an_anchor_and_a_feasibility_gate():
    policy = anchor(scientific_policy(), ["2026-02", "2026-01", "2026-03"])
    validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)
    labels, roster = anchored_parameters(policy)
    assert labels.value == ["2026-02", "2026-01", "2026-03"]
    assert roster.value == "2025-12"
    unanchored = policy.model_copy(deep=True)
    unanchored.data.anchored_window = None
    with pytest.raises(PolicyRejected, match="fixed calendar periods without a sealed anchored window"):
        validate_policy(unanchored, set(COLUMNS), {RELATION}, require_execution_contract=True)
    policy.checks[0].required = False
    with pytest.raises(PolicyRejected, match="required data check"):
        validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)


def test_check_step_receives_only_unambiguous_declared_anchored_literals():
    policy = anchor(scientific_policy())
    gate = policy.steps[0].model_copy(deep=True)
    gate.id = "check_periods"
    gate.method.parameters.clear()
    policy.steps.append(gate)
    policy.checks[0].step_id = gate.id
    original = policy.model_copy(deep=True)

    bind_anchored_parameters(policy)
    assert anchored_parameters(policy) == anchored_parameters(anchor(scientific_policy()))
    assert gate.method.parameters[0] is not policy.steps[0].method.parameters[1]

    conflicting = original.steps[0].model_copy(deep=True)
    conflicting.method.parameters[1].value = ["2026-01"]
    original.steps.append(conflicting)
    bind_anchored_parameters(original)
    with pytest.raises(PolicyRejected, match="exact text_list, integer_list or month_span"):
        anchored_parameters(original)


def test_inline_anchor_parameters_compile_to_exact_sealed_values():
    policy = anchor(scientific_policy(), ["2026-03", "2026-01"])
    payload = {"policy": policy.model_dump(mode="json")}
    raw = payload["policy"]
    raw["data"]["anchored_window"].update(period_labels=["2026-03", "2026-01"], roster_period="2025-12")
    raw["steps"][0]["method"]["parameters"] = raw["steps"][0]["method"]["parameters"][:1]
    decoded = _decode_policy_bindings(payload, {})
    restored = type(policy).model_validate(decoded["policy"])
    validate_policy(restored, set(COLUMNS), {RELATION}, require_execution_contract=True)
    assert anchored_parameters(restored) == anchored_parameters(policy)


def test_inline_integer_anchor_uses_lossless_integer_labels():
    policy = anchor(scientific_policy())
    raw = policy.model_dump(mode="json")
    raw["data"]["bindings"][-1]["value_type"] = "integer"
    raw["data"]["anchored_window"].update(period_labels=["2026", "2027"], roster_period="2025")
    raw["steps"][0]["method"]["parameters"] = raw["steps"][0]["method"]["parameters"][:1]
    decoded = _decode_policy_bindings({"policy": raw}, {})
    restored = type(policy).model_validate(decoded["policy"])
    validate_policy(restored, set(COLUMNS), {RELATION}, require_execution_contract=True)
    assert anchored_parameters(restored) == (
        Parameter(name="periods", kind="integer_list", value=[2026, 2027]),
        Parameter(name="roster_month", kind="integer", value=2025),
    )


def test_calendar_placeholders_and_coverage_cannot_supply_an_intervention_year():
    policy = anchor(scientific_policy(), ["YYYY-01", "YYYY-02", "YYYY-03"])
    with pytest.raises(PolicyRejected, match="calendar placeholder"):
        validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)
    policy = anchor(scientific_policy())
    evidence = {RELATION: SafeEvidence(key=RELATION, value="Complete January–March coverage in YYYY-MM format.", status="reviewed")}
    with pytest.raises(PolicyRejected, match="identifies an actual year"):
        validate_temporal_evidence(policy, evidence)
    evidence[RELATION].value = "The rollout began on March 1, 2026. The roster was recorded in December 2025."
    validate_temporal_evidence(policy, evidence)
    policy.claims[0].basis = "conditional_assumption"
    policy.claims[0].statement = "Assume the 2026 export is from the rollout."
    validate_temporal_evidence(policy, {})
    review = assessment(policy)
    with pytest.raises(PolicyRejected, match="retain any conditional premise"):
        validate_material_review(policy, review, {RELATION})
    next(item for item in review.assessments if item.kind == "timing").status = "conditional"
    validate_material_review(policy, review, {RELATION})


def test_inference_must_name_the_null_reference_and_tail_rule():
    policy = scientific_policy()
    result = policy.results[0]
    result.measures = ["estimate", "p_value"]
    with pytest.raises(PolicyRejected, match="exact inference procedure"):
        validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)
    result.inference = InferenceSpec(procedure="Compare absolute office-mean differences.", uncertainty="Enumerate assignments.")
    with pytest.raises(PolicyRejected, match="test null, reference distribution and tail rule"):
        validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)
    result.inference.reference_distribution = "Uniform over all six allocations of four offices to two offers."
    result.inference.null_hypothesis = "The offer has no effect for any enrolled office."
    result.inference.tails = "two_sided"
    validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)


def test_identification_bounds_are_not_a_confidence_interval():
    policy = scientific_policy()
    policy.steps[0].outputs[0].shape = "bounds"
    policy.results[0].coverage = "none"
    policy.results[0].measures = ["lower", "upper"]
    policy.results[0].inference_meaning = "Identification bounds under monotone selection."
    validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)


def test_review_cannot_skip_material_subjects_or_ignore_a_fixed_roster():
    policy = anchor(scientific_policy())
    review = assessment(policy)
    validate_material_review(policy, review, {RELATION})
    review.needs_anchored_roster = False
    with pytest.raises(PolicyRejected, match="fixed roster"):
        validate_material_review(policy, review, {RELATION})
    review.needs_anchored_roster = True
    review.assessments.pop()
    with pytest.raises(PolicyRejected, match="one independent material assessment"):
        validate_material_review(policy, review, {RELATION})


def test_a_calendar_retarget_requires_explicit_effect_reopening():
    policy = anchor(scientific_policy())
    revised = policy.model_copy(deep=True)
    labels, _ = anchored_parameters(revised)
    labels.value = ["2025-01", "2025-02", "2025-03"]
    with pytest.raises(PolicyRejected, match="main_effect"):
        require_effect_target_scope(policy, revised, [])
    require_effect_target_scope(policy, revised, ["main_effect"])


def test_unresolved_calendar_anchor_is_visible_and_cannot_release_a_policy(owner, monkeypatch):
    study = make_study(owner, assignment_text="The new schedule started on March 1. The export uses YYYY-MM.")
    scripted(monkeypatch, draft(study))
    original = model_access.structured

    def inspect(request):
        if request.response_model is not ScientificReview:
            return original(request)
        payload = json.loads(request.payload_json)
        timing_evidence = next(row["evidence_handle"] for row in payload["evidence"] if "March 1." in row["value"])
        return ScientificReview(
            action="unresolved", summary="The frozen export does not link a calendar year to the intervention.",
            limitation_evidence_keys=[timing_evidence],
        )

    monkeypatch.setattr(model_access, "structured", inspect)
    run = start(owner, study)
    process(UUID(run["id"]))
    view = get_design(owner, run)
    assert view["policy"] is None
    assert view["disposition"]["kind"] == "scientific_limitation"
    assert view["disposition"]["evidence_keys"] == ["dataset.study_process.assignment-law"]
