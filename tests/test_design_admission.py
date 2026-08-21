"""The harness binds admission to the frozen input and never guesses its meaning from words."""

import json
from uuid import UUID, uuid4

import pytest
from sqlalchemy.orm import Session
from test_analysis_run import RELATION, make_study
from test_experiment_handoff import COLUMNS, begin, draft, get_design

from backend.analysis_run.design_contracts import InputReview, ScientificReview
from backend.analysis_run.design_evidence import Passage, input_decisions
from backend.analysis_run.policy import Parameter, PolicyRejected
from backend.analysis_run.policy_validation import validate_policy
from backend.analysis_run.program_contracts import validate_source
from backend.db import engine
from backend.integration.experiment_design_store import ExperimentDesignStore


def set_question(owner, study, question):
    owner.post("/api/conversations/" + study.conversation + "/questions", json={
        "expected_context_revision_id": str(study.revision), "expected_question_id": None,
        "submission_id": str(uuid4()), "question": question,
    }).raise_for_status()


@pytest.mark.parametrize("text", [
    "What is the effect of 2006 state minimum wage increases?",
    "What is the effect of the 2006 state minimum wage increases?",
    "What was the effect of a 7% increase in the hourly wage?",
])
def test_admitted_question_and_critique_preserve_exact_wording(owner, monkeypatch, text):
    study = make_study(owner)
    set_question(owner, study, text)

    def with_date(reply, payload):
        if isinstance(reply, ScientificReview):
            reply.summary = "The effect of 2006 legislation requires a valid counterfactual."
        return reply

    run, calls = begin(owner, study, draft(study), monkeypatch, edit=with_date)
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view.get("disposition")
    assert calls[0][0] is InputReview
    assert calls[0][1]["items"][0] == {"item": 0, "kind": "question", "value": text}
    assert all(body["question"] == text for schema, body in calls if schema is not InputReview)
    assert view["scientific_challenge"]["summary"].startswith("The effect of 2006")


@pytest.mark.parametrize("verdict", ["withhold", "uncertain"])
def test_question_disclosure_stops_before_scientific_calls(owner, monkeypatch, verdict):
    study = make_study(owner)
    set_question(owner, study, "Employment rose seven points. Confirm that gain.")

    def classify(reply, payload):
        assert isinstance(reply, InputReview)
        reply.verdicts[0].decision = verdict
        return reply

    run, calls = begin(owner, study, draft(study), monkeypatch, edit=classify)
    view = get_design(owner, run)
    assert len(calls) == 1 and view["policy"] is None
    assert view["disposition"]["kind"] == "scientific_limitation"
    assert "seven points" not in json.dumps(view)


@pytest.mark.parametrize("indices", [[0], [0, 0], [0, 2], [1, 0, 1]])
def test_decisions_cover_the_exact_supplied_items(indices):
    review = InputReview.model_validate({"verdicts": [{"item": i, "decision": "allow"} for i in indices]})
    with pytest.raises(PolicyRejected, match="one decision"):
        input_decisions([Passage.column("a", "A"), Passage.column("b", "B")], review)


def test_failed_review_cannot_default_to_allow(owner, monkeypatch):
    study = make_study(owner)

    def missing(reply, payload):
        assert isinstance(reply, InputReview)
        reply.verdicts.pop()
        return reply

    run, calls = begin(owner, study, draft(study), monkeypatch, edit=missing)
    assert len(calls) == 2
    view = get_design(owner, run)
    assert view["policy"] is None and view["disposition"]["kind"] == "operational_incomplete"


def test_masking_covers_inventory_hints_exact_reads_and_saved_state(owner, monkeypatch):
    leak = "The intervention lifted employment by seven percent."
    finding = "Across all workers the treated group gained an extra hour."
    study = make_study(owner, column_definitions={2: leak}, assignment_text=finding)
    blocked = {leak, finding, "extra_12"}

    def classify(reply, payload):
        if isinstance(reply, InputReview):
            for verdict in reply.verdicts:
                if payload["items"][verdict.item]["value"] in blocked:
                    verdict.decision = "withhold"
        return reply

    run, calls = begin(owner, study, draft(study), monkeypatch, edit=classify)
    assert get_design(owner, run)["state"] == "policy_accepted"
    for schema, body in calls:
        text = json.dumps(body)
        assert "never-expose-rows" not in text and "Eligibility protocol" not in text
        if schema is not InputReview:
            assert not any(value in text for value in blocked)
    reviewed = [entry["value"] for schema, body in calls if schema is InputReview for entry in body["items"]]
    assert all(reviewed.count(value) == 1 for value in blocked)
    with Session(engine()) as db:
        _, state = ExperimentDesignStore(db).checkpoint(UUID(run["id"]))
        assert state.evidence["dataset.study_process.assignment-law"].masked
        assert any(r.masked for r in state.receipts)
        assert not any(value in state.model_dump_json() for value in blocked)


def test_required_withheld_premise_stops_before_proposal(owner, monkeypatch):
    study = make_study(owner)

    def classify(reply, payload):
        if isinstance(reply, InputReview):
            for verdict in reply.verdicts:
                if payload["items"][verdict.item]["value"] == "Eligibility preceded assignment.":
                    verdict.decision = "uncertain"
        return reply

    run, calls = begin(owner, study, draft(study), monkeypatch, edit=classify)
    view = get_design(owner, run)
    assert view["policy"] is None and view["disposition"]["evidence_keys"] == [RELATION]
    assert all("Eligibility preceded assignment." not in json.dumps(body)
               for schema, body in calls if schema is not InputReview)


@pytest.mark.parametrize("index", [True, 1.0, "1", -1])
def test_decisions_require_literal_nonnegative_integer_ids(index):
    with pytest.raises(ValueError):
        InputReview.model_validate({"verdicts": [{"item": index, "decision": "allow"}]})


def test_text_parameters_and_regressor_names_have_no_inferred_scientific_role():
    policy = draft().policy
    policy.steps[0].method.parameters.extend([
        Parameter(name="display_format", kind="text", value="YYYY-01"),
        Parameter(name="category_codes", kind="text_list", value=["2024-01", "2024-06"]),
    ])
    validate_policy(policy, set(COLUMNS), {RELATION}, require_execution_contract=True)
    policy = draft(method="cluster.uniform_fixed_count").policy
    policy.checks[0].requirement = "instrument_first_stage_strength"
    validate_source("""def run_step(step_id, inputs, parameters):
    return inputs["fitted"].f_test("x1 = 0")
""", policy=policy)
