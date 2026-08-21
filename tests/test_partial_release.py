"""Predeclared effects can survive a branch failure without weakening shared checks."""

import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_experiment_handoff import RELATION, draft

from backend.analysis_run.policy import CheckSpec, PartialRelease, PolicyRejected
from backend.analysis_run.policy_validation import validate_policy
from backend.analysis_run.program_contracts import ProgramInvalid, ProgramResult, validate_result
from backend.analysis_run.program_inputs import BoundTable
from backend.config import settings
from backend.execution import runner
from backend.integration import experiment_live_runtime as live
from backend.integration import experiment_program_runtime as runtime


def two_effects():
    policy = draft().policy
    other = policy.steps[0].model_copy(deep=True)
    other.id = "followup"
    other.outputs[0].id = "later_effect"
    policy.steps.append(other)
    policy.results.append(policy.results[0].model_copy(update={
        "id": "later", "effect_id": "followup_effect", "output_id": "later_effect",
    }))
    policy.effects.append(policy.effects[0].model_copy(update={
        "id": "followup_effect", "primary_step": other.id, "result_ids": ["later"], "horizon": "Later period",
    }))
    policy.checks.append(CheckSpec(
        id="support", requirement="later_support", purpose="Verify later population support.",
        step_id="followup", kind="data_check", required=True,
        valid_outcomes=["enough", "insufficient"], adverse_outcomes=["insufficient"],
        on_failure="Withhold later result", on_missing="Withhold later result", on_inconclusive="Withhold later result",
        partial_release=PartialRelease(withhold=["later"], justification="The first cohort has separate follow-up."),
    ))
    return policy


def validate(policy):
    validate_policy(policy, {item.column_id for item in policy.data.bindings}, {RELATION})


def test_release_scope_must_match_graph_and_keep_global_gates():
    policy = two_effects()
    validate(policy)
    gate = policy.checks[0]
    gate.partial_release.withhold = ["primary"]
    with pytest.raises(PolicyRejected, match="dependent results"):
        validate(policy)
    gate.partial_release.withhold = ["later"]
    policy.steps[0].depends_on = ["followup"]
    with pytest.raises(PolicyRejected, match="dependent results"):
        validate(policy)
    policy.steps[0].depends_on = []
    gate.requirement = "unique_observation_keys"
    with pytest.raises(PolicyRejected, match="shared keys"):
        validate(policy)


def test_partial_receipt_exactness_publication_and_global_default(monkeypatch):
    policy = two_effects()
    row = [{"metrics": {"estimate": 2.5}}]
    result = ProgramResult(source_rows=4, checks={"support": {"status": "adverse", "outcome": "insufficient"}},
                           results={"primary": row})
    validate_result(policy, result, 4)
    monkeypatch.setattr(runtime, "read_result", lambda *args: result)
    published = live.result_from_receipt({"request_hash": "abc"}, policy, SimpleNamespace(runtime_sha256="ok"),
                                         BoundTable(b"", 4), "abc")
    assert [r.id for r in published.results] == ["primary"]
    assert published.withheld[0].id == "later" and "insufficient" in published.withheld[0].reason
    for key in ("later", "unknown"):
        with pytest.raises(ProgramInvalid):
            validate_result(policy, result.model_copy(update={"results": {key: row, **result.results}}), 4)
    with pytest.raises(ProgramInvalid):
        validate_result(policy, result.model_copy(update={"results": {}}), 4)
    policy.checks[0].partial_release = None
    with pytest.raises(ProgramInvalid, match="withhold all"):
        validate_result(policy, result, 4)


def test_verification_exercises_each_primary_and_the_specific_failure():
    policy = two_effects()

    def receipt(first, later=None):
        supported = later is not None
        results = {"primary": [{"metrics": {"estimate": first}}]}
        if supported:
            results["later"] = [{"metrics": {"estimate": later}}]
        return ProgramResult(
            source_rows=6, results=results,
            checks={"support": {"status": "passed" if supported else "adverse",
                                "outcome": "enough" if supported else "insufficient"}},
        )

    suite = {"one": receipt(1, 3), "two": receipt(2, 3), "local": receipt(1)}
    with pytest.raises(ProgramInvalid, match="Vary the independent primary contrast for later"):
        runtime.require_expected_suite(policy, suite)
    suite["two"] = receipt(2, 4)
    runtime.require_expected_suite(policy, suite)
    del suite["local"]
    with pytest.raises(ProgramInvalid, match="Exercise failure"):
        runtime.require_expected_suite(policy, suite)


@pytest.mark.skipif(not os.getenv("EXPERIMENT_TEST_SANDBOX_QUEUE"), reason="Requires an enforcing test sandbox.")
def test_partial_release_in_enforced_driver_and_reference(monkeypatch):
    monkeypatch.setattr(settings(), "sandbox_queue", Path(os.environ["EXPERIMENT_TEST_SANDBOX_QUEUE"]))
    policy = two_effects()
    policy.steps.reverse()
    table = BoundTable(b"worker,assignment,hours\na,0,2\nb,1,5\n", 2)
    runtime_hash = runner.ready()["runtime_hash"]
    candidate = """
def run_step(step_id, inputs, parameters):
    if step_id == "followup":
        return {"outputs": {}, "checks": {"support": {"outcome": "insufficient"}}}
    values = inputs["hours"].astype(float)
    return {"outputs": {"effect_output": [{"metrics": {"estimate": float(values.max()-values.min())}}]}, "checks": {}}
"""
    reference = """
def evaluate_checks(table):
    return {"support": {"outcome": "insufficient"}}
def evaluate_reference(table):
    return {"primary": [{"metrics": {"estimate": 3.0}}]}
"""
    for partial in (True, False):
        if not partial:
            policy.checks[0].partial_release = None
        observed = runtime.run_program(uuid4(), policy, candidate, table, runtime_hash)
        expected = runtime.run_program(uuid4(), policy, reference, table, runtime_hash, reference=True)
        runtime.check_program(expected, observed, "two effects")
        assert set(observed.results) == ({"primary"} if partial else set())
