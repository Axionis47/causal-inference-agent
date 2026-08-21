"""Typed policy literals across Design, Coding, and independent verification."""

import json
from types import SimpleNamespace
from uuid import UUID

import pytest
from pydantic import ValidationError
from test_analysis_run import make_study
from test_experiment_handoff import begin, draft, get_design

from backend import model_access
from backend.analysis_run import coding_author
from backend.analysis_run.policy import Parameter, ScientificPolicy, policy_digest
from backend.analysis_run.program_contracts import ProgramSubmission, ReferenceSubmission
from backend.config import settings
from backend.integration import experiment_program_candidate, experiment_program_runtime
from backend.integration.experiment_design import VertexDesign, read_coding_handoff

_PROGRAM = "def run_step(step_id, inputs, parameters):\n    return {}\n"
_REFERENCE = "def evaluate_reference(table):\n    return {}\n"


@pytest.mark.parametrize(("kind", "values", "normalized"), [
    ("text_list", ["March", "January", "March"], ["March", "January", "March"]),
    ("boolean_list", [False, True], [False, True]),
    ("decimal_list", ["1E-2", "-0.000", "98.0"], ["0.01", "0", "98"]),
    ("text_list", [], []),
])
def test_parameter_normalization_preserves_order(kind, values, normalized):
    assert Parameter(name="settings", kind=kind, value=values).value == normalized


@pytest.mark.parametrize(("kind", "value"), [
    ("text_list", '["March", "January"]'),
    ("text_list", ["March", " "]),
    ("text_list", ["March", ["January"]]),
    ("text_list", ["March"] * 65),
    ("integer_list", [1, True]),
    ("integer_list", [1, "2"]),
    ("boolean_list", [True, 1]),
    ("decimal_list", ["0.95", 1]),
    ("decimal_list", ["NaN"]),
    ("text", ["March"]),
])
def test_parameter_list_rejects_incompatible_values(kind, value):
    with pytest.raises(ValidationError):
        Parameter(name="settings", kind=kind, value=value)


def test_legacy_scalar_policy_keeps_its_digest_and_meaning():
    original = draft(SimpleNamespace(columns=("a" * 32, "b" * 32, "c" * 32))).policy
    restored = ScientificPolicy.model_validate_json(original.model_dump_json())
    assert restored.steps[0].method.parameters[0].model_dump(mode="json") == {
        "name": "confidence_level", "kind": "decimal", "value": "0.95",
    }
    assert policy_digest(restored, "f" * 64, (("eligibility", 1),)) == (
        "9fec27c6acbf8ab3c8e89ca73cdccbc3d6166b285a3d9ab8adb047869712d8de"
    )


def test_exact_parameter_list_reopens_and_reaches_each_consumer(owner, monkeypatch):
    monkeypatch.setattr(settings(), "experiment_coding_enabled", True)
    study = make_study(owner)
    proposed = draft(study)
    levels = {"name": "contrast_order", "kind": "integer_list", "value": [1, 0]}
    proposed.policy.steps[0].method.parameters.append(Parameter.model_validate(levels))
    run, _ = begin(owner, study, proposed, monkeypatch)
    policy = get_design(owner, run)["policy"]
    handoff = read_coding_handoff(
        study.owner, UUID(run["id"]), expected_revision=policy["revision"], expected_digest=policy["digest"],
    )
    assert policy["scientific_policy"]["steps"][0]["method"]["parameters"][-1] == levels

    def structured(request):
        payload = request.payload
        assert payload["policy"]["steps"][0]["method"]["parameters"][-1] == levels
        assert payload["policy_digest"] == policy["digest"]
        assert payload["fixed_environment"] == handoff.environment.model_dump(mode="json")
        if request.response_model is ProgramSubmission:
            return ProgramSubmission(source=_PROGRAM)
        assert request.response_model is ReferenceSubmission
        return ReferenceSubmission.model_validate({"source": _REFERENCE, "cases": [
            {"id": "one", "rows": [["1", "0", "4"]]}, {"id": "two", "rows": [["1", "0", "7"]]},
        ]})

    monkeypatch.setattr(model_access, "structured", structured)
    model = VertexDesign()
    candidate = experiment_program_candidate.author(handoff, model=model)
    assert candidate.plan.steps[0].parameters[-1].model_dump(mode="json") == levels
    assert experiment_program_candidate.bind(handoff, candidate)[0] == _PROGRAM
    reference = coding_author.independently_verify(handoff, model=model)
    for mode, source in [("run", _PROGRAM), ("reference", reference.source)]:
        _, bundle = experiment_program_runtime.program_bundle(handoff.policy.scientific_policy, source, mode=mode)
        assert json.loads(bundle["request.json"])["policy"]["steps"][0]["method"]["parameters"][-1] == levels

    reversed_policy = handoff.policy.scientific_policy.model_copy(deep=True)
    reversed_policy.steps[0].method.parameters[-1].value = [0, 1]
    frontier = tuple((item.id, item.revision) for item in handoff.policy.decision_frontier)
    launch = handoff.policy.snapshot.selection_sha256
    assert policy_digest(handoff.policy.scientific_policy, launch, frontier) == policy["digest"]
    assert policy_digest(reversed_policy, launch, frontier) != policy["digest"]
