"""Recover duplicate Design input names without changing scientific bindings."""

from uuid import UUID

from test_analysis_run import ROOT, independent, make_study, start
from test_experiment_handoff import begin, draft, get_design, scripted, settings_for_design  # noqa: F401

from backend import model_access
from backend.analysis_run.design_contracts import ScientificProposal, ScientificReview
from backend.analysis_run.policy import AnalysisStep, StepInput, StepOutput
from backend.config import settings
from backend.integration.experiment_design import process, read_coding_handoff
from backend.integration.experiment_program_candidate import make_plan


def test_exact_step_input_repeats_seal_once_and_keep_separate_roles(owner, monkeypatch):
    study = make_study(owner)
    proposed = draft(study)
    primary = proposed.policy.steps[0]
    prepare = AnalysisStep(
        id="prepare_offices", purpose="transformation", method=primary.method,
        inputs=[StepInput(name="assignment", reference="assignment")],
        outputs=[StepOutput(id="office_rows", meaning="Prepared office observations", shape="data")],
    )
    proposed.policy.steps.insert(0, prepare)
    primary.inputs.extend([
        StepInput(name="office_table", reference="prepare_offices.office_rows"),
        primary.inputs[0].model_copy(),
        StepInput(name="office_table", reference="office_rows"),
        StepInput(name="assignment_label", reference="assignment", access="binding_name"),
    ])

    run, seen = begin(owner, study, proposed, monkeypatch)
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    assert len([payload for schema, payload in seen if schema is ScientificProposal]) == 1
    policy = view["policy"]
    handoff = read_coding_handoff(
        study.owner, UUID(run["id"]), expected_revision=1, expected_digest=policy["digest"],
    )
    first, last = make_plan(handoff).steps
    assert first.inputs == prepare.inputs
    assert last.inputs == [
        *primary.inputs[:3],
        StepInput(name="office_table", reference="office_rows"),
        StepInput(name="assignment_label", reference="assignment", access="binding_name"),
    ]
    assert last.depends_on == ["prepare_offices"]
    with independent(owner) as reopened:
        saved = reopened.get(f"{ROOT}/{run['id']}/design/policies/1")
        assert saved.status_code == 200
        assert saved.json()["policy"] == policy


def test_different_conflicting_input_names_get_distinct_repairs_before_sealing(owner, monkeypatch):
    study = make_study(owner)
    seen = scripted(monkeypatch, draft(study))
    valid_response = model_access.structured
    proposal_attempts = 0

    def conflicting_response(request):
        nonlocal proposal_attempts
        response = valid_response(request)
        if request.response_model is ScientificProposal:
            proposal_attempts += 1
            inputs = response.policy.steps[0].inputs
            if proposal_attempts == 1:
                inputs.append(StepInput(name="assignment", reference="hours"))
            elif proposal_attempts == 2:
                inputs.append(StepInput(name="worker", reference="worker", access="binding_name"))
            else:
                inputs.append(StepInput(name="worker_label", reference="worker", access="binding_name"))
        return response

    monkeypatch.setattr(model_access, "structured", conflicting_response)
    run = start(owner, study)
    process(UUID(run["id"]))
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    proposals = [payload for schema, payload in seen if schema is ScientificProposal]
    assert len(proposals) == 3
    reference_conflict, access_conflict = (payload["last_rejection"] for payload in proposals[1:])
    assert all(text in reference_conflict for text in ("main", "assignment", "hours"))
    assert all(text in access_conflict for text in ("main", "worker", "binding_name"))
    assert reference_conflict != access_conflict
    assert proposals[2]["earlier_rejections"] == [reference_conflict]
    (critique,) = (payload for schema, payload in seen if schema is ScientificReview and payload["review_mode"] == "assessment")
    reviewed_inputs = critique["scientific_policy"]["steps"][0]["inputs"]
    assert reviewed_inputs == view["policy"]["scientific_policy"]["steps"][0]["inputs"]
    assert reviewed_inputs[-1] == {"name": "worker_label", "reference": "worker", "access": "binding_name"}


def test_repeated_unresolved_input_conflict_never_reaches_coding(owner, monkeypatch):
    monkeypatch.setattr(settings(), "experiment_coding_enabled", True)
    monkeypatch.setattr(settings(), "experiment_live_enabled", False)
    study = make_study(owner)
    proposed = draft(study)
    proposed.policy.steps[0].inputs.append(StepInput(name="assignment", reference="hours"))
    seen = scripted(monkeypatch, proposed)
    conflicting_response = model_access.structured

    def reordered_response(request):
        response = conflicting_response(request)
        if request.response_model is ScientificProposal and "last_rejection" in request.payload:
            response.policy.steps[0].inputs.reverse()
        return response

    monkeypatch.setattr(model_access, "structured", reordered_response)

    run = start(owner, study)
    process(UUID(run["id"]))
    view = get_design(owner, run)
    assert view["policy"] is None
    assert view["disposition"]["kind"] == "operational_incomplete"
    assert all(text in view["disposition"]["reason"] for text in ("main", "assignment", "hours"))
    _, retry = [payload for schema, payload in seen if schema is ScientificProposal]
    assert view["disposition"]["reason"] == retry["last_rejection"]
    assert all(schema is not ScientificReview for schema, _ in seen)
    assert owner.get(f"{ROOT}/{run['id']}/coding").json()["state"] == "waiting_for_policy"


def test_proposal_input_kinds_compile_to_unambiguous_step_arguments():
    from backend.integration.experiment_design import _decode_policy_bindings

    identity = "1" * 32
    fields = [
        {"name": "rows", "reference": "source_rows", "kind": "table"},
        {"name": "values", "reference": identity, "kind": "column_values"},
        {"name": "label", "reference": "assigned", "kind": "column_label"},
        {"name": "previous", "reference": "prepared", "kind": "output"},
        {"name": "renamed", "reference": "prepared", "kind": "table_column", "column_name": "flag"},
    ]
    raw = {"policy": {
        "data": {"bindings": [{"id": "assigned", "column_id": identity}], "source_views": ["source_rows"]},
        "steps": [{"inputs": fields, "outputs": [{"id": "prepared", "shape": "data"}]}],
    }}
    _decode_policy_bindings(raw, {identity: "assignment"})
    decoded = [StepInput.model_validate(item) for item in fields]
    assert [(item.reference, item.access, item.column_name) for item in decoded] == [
        ("source_rows", None, None), ("assigned", None, None), ("assigned", "binding_name", None),
        ("prepared", None, None), ("prepared", "table_column", "flag"),
    ]


def test_proposal_transport_rejects_using_a_table_as_a_column_label():
    import pytest

    from backend.integration.experiment_design import _decode_policy_bindings

    raw = {"policy": {
        "data": {"bindings": [], "source_views": ["source_rows"]},
        "steps": [{"inputs": [{"name": "rows", "reference": "source_rows", "kind": "column_label"}]}],
    }}
    with pytest.raises(ValueError, match="column_label for a bound column"):
        _decode_policy_bindings(raw, {})


def test_redundant_table_column_selector_preserves_exact_bound_column():
    from backend.integration.experiment_design import _decode_policy_bindings

    identity = "1" * 32
    item = {
        "name": "values", "reference": "Score", "kind": "table_column", "column_name": "column_1",
    }
    raw = {"policy": {
        "data": {"bindings": [{"id": "measurement", "column_id": "column_1"}], "source_views": ["source_rows"]},
        "steps": [{"inputs": [item]}],
    }}
    _decode_policy_bindings(raw, {identity: "column_1"}, {"Score": identity})
    assert raw["policy"]["data"]["bindings"][0]["column_id"] == identity
    assert StepInput.model_validate(item) == StepInput(name="values", reference="measurement")
