"""Run a known-answer policy through the real sandbox when a test supervisor is supplied."""

import os
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session
from test_analysis_run import ROOT, make_study, start
from test_experiment_handoff import draft, scripted

from backend.analysis_run.policy import AnalysisStep, CheckSpec, MethodSpec, StepInput, StepOutput
from backend.analysis_run.program_contracts import PROGRAM_LIBRARIES, ReferenceSubmission
from backend.config import settings
from backend.db import engine
from backend.integration import (
    experiment_coding,
    experiment_design,
    experiment_live,
    experiment_program_author,
)
from backend.models import ExperimentArtifact, ExperimentCandidate, ExperimentLiveIntent

QUEUE = os.environ.get("EXPERIMENT_TEST_SANDBOX_QUEUE")
pytestmark = pytest.mark.skipif(not QUEUE, reason="Requires an enforcing test sandbox.")

_IMPLEMENTATION = """
def run_step(step_id, inputs, parameters):
    if step_id == "prepare":
        return {"outputs": {"modeled_table": inputs["rows"].rename(columns={"hours": "modeled_hours"})}, "checks": {}}
    keys = inputs["worker"]
    assert keys.name == inputs["worker_name"]
    assert inputs["hours"].name == inputs["hours_name"]
    if len(set(keys)) != len(keys):
        return {"outputs": {}, "checks": {"keys_outcome": {"outcome": "duplicate_keys"}}}
    means = []
    for arm in (0, 1):
        values = inputs["hours"][inputs["assignment"] == arm]
        means.append(sum(values) / len(values))
    return {
        "outputs": {"effect_output": [{"metrics": {"estimate": means[1] - means[0]}}]},
        "checks": {"keys_outcome": {"outcome": "keys_valid"}},
    }
"""

_REFERENCE = """
import numpy as np
from statistics import mean

def evaluate_reference(table):
    grouped = table.groupby("assignment")["hours"].apply(mean)
    contrast = grouped[1] - grouped[0]
    unique = table["worker"].is_unique
    check = {"status": "passed", "outcome": "keys_valid"} if unique else {"status": "adverse", "outcome": "duplicate_keys"}
    return {
        "results": {"primary": [{"metrics": {"estimate": np.float64(contrast)}}]},
        "checks": {"distinct_keys": check},
    }
"""


_STAGED_REFERENCE = """
def evaluate_checks(table):
    outcome = "keys_valid" if table["worker"].is_unique else "duplicate_keys"
    return {"distinct_keys": {"outcome": outcome}}

def evaluate_reference(table):
    if not table["worker"].is_unique:
        raise ValueError("The reference estimator must not run on failed support.")
    means = table.groupby("assignment")["hours"].mean()
    return {"primary": {"estimate": means[1] - means[0]}}
"""


@pytest.mark.parametrize(
    ("duplicate", "live"), [(False, False), (False, True), (True, True)],
    ids=["pre-live", "estimable", "duplicate-key"],
)
def test_unregistered_policy_through_enforcing_sandbox(owner, monkeypatch, tmp_path, duplicate, live):
    monkeypatch.setattr(settings(), "storage_dir", tmp_path)
    monkeypatch.setattr(settings(), "sandbox_queue", Path(QUEUE))
    monkeypatch.setattr(settings(), "experiment_design_enabled", True)
    monkeypatch.setattr(settings(), "experiment_coding_enabled", True)
    monkeypatch.setattr(settings(), "experiment_live_enabled", live)
    study = make_study(owner, width=5, rows=[
        ["01", "0", "2", "unused", "unused"], ["01" if duplicate else "1", "0", "4", "unused", "unused"],
        ["b1", "1", "8", "unused", "unused"], ["b2", "1", "10", "unused", "unused"],
    ])
    proposed = draft(study, "pilot.randomized_offer_mean_difference")
    proposed.policy.data.bindings[1].value_type = "integer"
    proposed.policy.data.bindings[2].value_type = "number"
    primary = proposed.policy.steps[0]
    primary.inputs[2:] = [
        StepInput(name="worker_name", reference="worker", access="binding_name"),
        StepInput(name="hours", reference="modeled_table", access="table_column", column_name="modeled_hours"),
        StepInput(name="hours_name", reference="modeled_table", access="table_column_name", column_name="modeled_hours"),
    ]
    primary.depends_on = ["prepare"]
    primary.outputs.append(StepOutput(id="keys_outcome", meaning="Observation key check", shape="check"))
    primary.method.definition = "Mean hours among offered units minus mean hours among unoffered units."
    proposed.policy.steps.insert(0, AnalysisStep(
        id="prepare", purpose="transformation",
        method=MethodSpec(
            id="rename_outcome", version=1, definition="Rename hours to modeled_hours.",
            admissible_inputs="The bound table.", selection_rule="Keep every row.", correctness="Preserve outcome values.",
        ),
        inputs=[StepInput(name="rows", reference="pinned_dataset")],
        outputs=[StepOutput(id="modeled_table", meaning="Table with the modeled outcome label", shape="data",
                            selectable_columns=["worker", "assignment", "modeled_hours"])],
    ))
    proposed.policy.checks.append(CheckSpec(
        id="distinct_keys", kind="data_check", requirement="unique_observation_keys", step_id="main",
        purpose="Verify one source record per participant.", required=True, valid_outcomes=["keys_valid", "duplicate_keys"],
        adverse_outcomes=["duplicate_keys"],
        on_failure="data_feasibility_failure", on_missing="data_feasibility_failure", on_inconclusive="data_feasibility_failure",
    ))
    scripted(monkeypatch, proposed)
    run_id = UUID(start(owner, study)["id"])
    experiment_design.process(run_id)
    design = owner.get(f"{ROOT}/{run_id}/design").json()
    assert design["state"] == "policy_accepted", design
    sealed = design["policy"]

    written = []

    def author(handoff, *, previous_source, finding):
        assert handoff.policy.digest == sealed["digest"]
        written.append(finding)
        if len(written) == 1:
            return _IMPLEMENTATION.replace('"estimate"', '"value"')
        if len(written) == 2:
            return _IMPLEMENTATION.replace("means[1] - means[0]", "0.0")
        return _IMPLEMENTATION.replace('[{"metrics": {"estimate": means[1] - means[0]}}]', "means[1] - means[0]")

    monkeypatch.setattr(experiment_program_author, "implement", author)
    reference_calls = []

    def reference(handoff, finding, previous, *, library_roots):
        assert library_roots == PROGRAM_LIBRARIES
        reference_calls.append(finding)
        higher = {"id": "higher", "rows": [["a", 0, 3], ["b", 1, 9]]}
        lower = {"id": "lower", "rows": [["c", 0, 12], ["d", 1, 8]]}
        duplicate = {"id": "duplicate", "rows": [["e", 0, 5], ["e", 1, 10]]}
        cases = [higher, lower, duplicate] if previous else [higher, {**higher, "id": "lower"}, duplicate]
        return ReferenceSubmission.model_validate({"source": _STAGED_REFERENCE if duplicate else _REFERENCE, "cases": cases})

    monkeypatch.setattr(experiment_program_author, "independently_verify", reference)
    experiment_coding.process(run_id, 1, sealed["digest"])
    assert len(reference_calls) == 2 and "higher and lower have identical data" in reference_calls[1]
    assert len(written) == 3
    assert "exactly these measures for result primary: estimate" in written[1]
    assert "disagreed on estimate" in written[2]
    with Session(engine()) as db:
        attempts = list(db.scalars(select(ExperimentCandidate).order_by(ExperimentCandidate.attempt)))
        assert [row.attempt for row in attempts] == [1, 2, 3]
        intent = db.scalar(select(ExperimentLiveIntent).where(ExperimentLiveIntent.candidate_id == attempts[2].id))
        if not live:
            assert intent is None
            assert db.scalar(select(ExperimentArtifact.id)) is None
            assert db.scalar(text("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'experiment.live'")) == 0
        else:
            assert intent is not None
            intent_id = intent.id
    if not live:
        coding = owner.get(f"{ROOT}/{run_id}/coding").json()
        assert coding["state"] == "verified", coding
        candidate, receipt = coding["candidate"], coding["receipt"]
        assert receipt["candidate_id"] == candidate["id"] == str(attempts[2].id)
        assert receipt["plan_sha256"] == candidate["plan_sha256"]
        assert receipt["requirements_sha256"] == candidate["requirements_sha256"]
        assert receipt["policy_digest"] == candidate["policy_digest"] == sealed["digest"]
        assert receipt["profile"]["id"] == "independent-policy-v2"
        assert all(check["passed"] for check in receipt["checks"])
        assert sealed["snapshot"]["dataset_version_id"] == str(study.version)
        assert sealed["snapshot"]["context_revision_id"] == str(study.revision)
        assert owner.get(f"{ROOT}/{run_id}/execution").json()["state"] == "not_authorized"
        return
    experiment_live.process(intent_id)
    execution = owner.get(f"{ROOT}/{run_id}/execution").json()
    if duplicate:
        assert execution["state"] == "blocked", execution
        assert execution["artifact"] is None
        assert execution["blocker"]["code"] == "data_feasibility_failure"
        assert "distinct keys (duplicate keys)" in execution["blocker"]["detail"]
        return
    assert execution["state"] == "published", execution
    artifact = execution["artifact"]
    response = owner.get(
        f"/api/conversations/{study.conversation}/analysis-runs/{run_id}/artifacts/{artifact['id']}/{artifact['version']}",
        params={"kind": artifact["kind"]},
    )
    assert response.status_code == 200, response.text
    saved = response.json()["result"]
    assert saved["results"][0]["cells"][0]["metrics"]["estimate"] == 6.0
