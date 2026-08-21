"""The Design-to-Coding boundary on the authenticated API and PostgreSQL."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import pytest
from conftest import PASSWORD
from pydantic import ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from test_analysis_run import RELATION, ROOT, apply, independent, make_study, proposal, start

from backend import model_access
from backend.analysis_run import capabilities
from backend.analysis_run.contracts import CAPABILITY_SCOPE, DESIGN_SCOPE, canonical_bytes
from backend.analysis_run.design_contracts import (
    CoverageReview,
    DesignCheckpoint,
    DesignDisposition,
    ImplementationReview,
    InputReview,
    ScientificChecks,
    ScientificObjection,
    ScientificProposal,
    ScientificReview,
    ScopeResolution,
    WorkPlan,
)
from backend.analysis_run.design_evidence import Passage, ScopeReader, safe_record
from backend.analysis_run.design_ports import DesignConflict
from backend.analysis_run.design_synthesis import (
    SYNTHESIS_VIEW_BYTES,
    SYNTHESIS_VIEW_FINDINGS,
    SynthesisFinding,
    synthesis_view,
)
from backend.analysis_run.handoffs import (
    Handoffs,
    decision_frontier,
    require_effect_target_scope,
    review_obligations,
    validate_resolutions,
    validate_selection_rules,
)
from backend.analysis_run.policy import (
    AdjustmentSupport,
    AnalysisStep,
    AssignmentStructure,
    CheckSpec,
    ClaimSpec,
    DataBinding,
    InferenceSpec,
    PolicyRejected,
    ScientificPolicy,
    TrajectorySupport,
)
from backend.analysis_run.policy_bindings import reconcile_source_row_key, resolve_binding_keys
from backend.analysis_run.policy_validation import validate_policy
from backend.analysis_run.ports import RunNotFound
from backend.config import settings
from backend.db import engine
from backend.integration import experiment_design
from backend.integration.analysis_run import ExperimentTransaction
from backend.integration.experiment_design import (
    VertexDesign,
    mark_failed,
    process,
    read_coding_handoff,
    register_material_finding,
)
from backend.integration.experiment_design_store import ExperimentDesignStore
from backend.models import ExperimentPolicy, ExperimentReadiness
from backend.storage import LocalFiles

COLUMNS = tuple(f"{index:032x}" for index in range(1, 6))


def draft(study=None, method="panel.difference_in_differences", *, indexed=False):
    columns = study.columns if study else COLUMNS
    cluster = method == "cluster.uniform_fixed_count"
    weighting = "equal_cluster" if cluster else "one weight per eligible worker"
    if cluster:
        input_names = ("eligible_unit", "cluster", "original_assignment", "outcome", "placebo")
        parameters = [
            ("cluster_count", "integer", 4),
            ("assigned_count", "integer", 2),
            ("assignment_law", "text", "uniform_complete_fixed_count"),
            ("weighting", "text", "equal_cluster"),
            ("inference", "text", "fisher_two_sided_sharp_null_inclusive"),
        ]
        checks = [{
            "id": "pre_placebo", "kind": "diagnostic", "requirement": "pre_assignment_placebo",
            "step_id": "main", "purpose": "Check pre-assignment divergence", "required": True,
            "valid_outcomes": ["passed", "adverse", "inconclusive"], "adverse_outcomes": ["adverse"],
            "on_failure": "Qualify interpretation",
            "on_missing": "Withhold verified publication", "on_inconclusive": "Report no corroboration",
        }]
    else:
        input_names = ("worker", "assignment", "hours")
        parameters = [("confidence_level", "decimal", "0.9500")]
        checks = []
    result_id = "primary_series" if indexed else "primary"
    receipt = "experiment.cluster_uniform_fixed_count.v1" if cluster else "experiment.worker_policy.v1"
    claims = [
        {"id": "eligibility", "statement": "Eligibility preceded assignment", "basis": "supplied_fact",
         "evidence_keys": [RELATION]},
        {"id": "analysis_rule", "statement": "Use the prespecified eligible population",
         "basis": "conditional_assumption", "depends_on": ["eligibility"]},
        {"id": "outcome_definition", "statement": "Define the outcome at the agreed clock",
         "basis": "conditional_assumption"},
    ]
    return ScientificProposal(
        policy=ScientificPolicy.model_validate({
            "effects": [{
                "id": "main_effect", "intervention": "Original assignment", "comparator": "Comparator group",
                "outcome": "Change in the requested measure", "scale": "Contrast in original units",
                "target_population": "Preassigned eligible units",
                "horizon": "One fixed follow-up window", "weighting": weighting,
                "primary_step": "main", "result_ids": [result_id],
            }],
            "data": {
                "bindings": [
                    {"id": name, "column_id": cid, "meaning": name, "value_type": "text"}
                    for name, cid in zip(input_names, columns, strict=False)
                ],
                "source_views": ["pinned_dataset"],
                "grain": "precomputed_eligible_unit" if cluster else "one worker-period",
                "eligible_records": "Use the preassigned roster", "unit_keys": [input_names[0]],
                "units": {"assignment": "group", "observation": "unit", "analysis": "group", "inference": "group"},
                "time_window": "Compare the agreed pre- and post-windows.", "missingness": "Decline incomplete roster.",
            },
            "claims": claims,
            "steps": [{
                "id": "main", "purpose": "primary",
                "method": {"id": method, "version": 1, "definition": "Prespecified study contrast",
                           "admissible_inputs": "Frozen preassigned records", "selection_rule": "Fixed design",
                           "correctness": "Preserve the original contrast and unit",
                           "parameters": [{"name": n, "kind": k, "value": v} for n, k, v in parameters]},
                "inputs": [{"name": name, "reference": name} for name in input_names],
                "outputs": [{"id": "effect_output", "meaning": "Requested effect", "shape": "series" if indexed else "scalar"}],
            }],
            "checks": checks,
            "results": [{
                "id": result_id, "effect_id": "main_effect", "output_id": "effect_output", "units": "study units",
                "measures": ["estimate"],
                "dimensions": [{"name": "horizon", "indices": ["7 days", "28 days"]}] if indexed else [],
                "coverage": "joint" if indexed else "scalar",
                "joint_coverage_rule": "One band jointly covers both named horizons." if indexed else None,
                "inference_meaning": "Prespecified uncertainty", "receipt_types": [receipt],
            }],
        }),
        decisions=[
            {k: v for k, v in claim.items() if k != "basis"} for claim in claims
        ],
    )


def scripted(monkeypatch, proposed, *, relevant_labels=(), edit=None):
    monkeypatch.setattr(settings(), "experiment_design_enabled", True)
    seen = []

    def structured(request):
        payload = request.payload
        seen.append((request.response_model, payload))
        reply = respond(request.response_model, payload)
        return edit(reply, payload) if edit else reply

    def respond(schema, payload):
        if schema is InputReview:
            return InputReview.model_validate({
                "verdicts": [{"item": entry["item"], "decision": "allow"} for entry in payload["items"]],
            })
        if schema is CoverageReview:
            meaningful = {"assignment", "eligible", "audit_clock", "extra_0", "extra_1", *relevant_labels}
            groups = [
                {"column_ids": [item["id"] for item in payload["inventory"] if (item["label"] in meaningful) == relevant],
                 "disposition": "relevant" if relevant else "unused",
                 "reason": "Relevance to the frozen scoped question."}
                for relevant in (True, False)
            ]
            return CoverageReview(groups=[group for group in groups if group["column_ids"]])
        if schema is WorkPlan:
            handles = [scope["handle"] for scope in payload["offered_scopes"] if scope["id"] == RELATION]
            return WorkPlan(premise="Verify the frozen eligible roster.", scope_handles=handles)
        if schema is ScientificProposal:
            draft = proposed.model_copy(deep=True)
            handles = [row["evidence_handle"] for row in payload["evidence"]
                       if row["value"] == "Eligibility preceded assignment."]
            assert handles
            if draft.policy:
                policy = draft.policy
                if policy.data.require_complete_keys is None:
                    policy.data.require_complete_keys = False
                for step in policy.steps:
                    if step.method.uses_instruments is None:
                        step.method.uses_instruments = False
                if policy.data.units.assignment_structure is None:
                    group = next((binding.id for binding in policy.data.bindings if binding.id == "cluster"), None)
                    policy.data.units.assignment_structure = AssignmentStructure(
                        kind="shared_group" if group else "observation", group_identifier=group,
                    )
                if policy.data.unbound_columns_rationale is None:
                    policy.data.unbound_columns_rationale = (
                        "Omitted fixture fields describe audit timing or are placeholders. "
                        "The prespecified assignment contrast uses the bound population and outcome."
                    )
                for check in policy.checks:
                    if check.requirement == "pre_assignment_placebo" and check.decision_rule is None:
                        check.decision_rule = (
                            "Use the eligible roster before assignment. Report passed for exact zero, "
                            "adverse for a nonzero contrast, and inconclusive if either arm is missing."
                        )
                for claim in policy.claims:
                    if claim.evidence_keys:
                        claim.evidence_keys = handles[:1]
            for decision in draft.decisions:
                if decision.evidence_keys:
                    decision.evidence_keys = handles[:1]
            return draft
        if schema is ImplementationReview:
            return ImplementationReview.model_validate({
                "summary": "The frozen procedure has a unique implementation.", "gaps": [],
                "selection_rules": [{"step_id": key, "kind": "fixed", "procedure": "Use the frozen cohort."}
                                    for key in payload["review_step_ids"]],
            })
        assert schema is ScientificReview
        if payload.get("review_mode") == "challenge":
            return ScientificReview.model_validate({
                "action": "accept",
                "summary": "The fixed fixture supports the conditional contrast.",
                "scientific_checks": {
                    "scope_resolutions": [
                        {**issue, "resolution": "modeled", "procedure": "Use the declared grouping.",
                         "justification": "The fixture follows the declared sampling structure."}
                        for issue in payload.get("required_scope_resolutions", [])
                    ],
                    "identification": "Use the prespecified assignment contrast conditional on eligible scope.",
                    "counterfactual": "Use the assigned comparison roster.",
                    "mean_structure": "Apply the declared estimand to the declared outcomes.",
                    "inference_support": "Restrict inference to the method and units recorded in the policy.",
                    "numerical_contract": "Check the typed inputs, declared method, and independent reference.",
                },
            })
        window = payload["scientific_policy"]["data"].get("anchored_window")
        return ScientificReview.model_validate({
            "action": "accept", "summary": "The exact frozen scope supports this conditional design.",
            "needs_anchored_periods": window is not None,
            "needs_anchored_roster": bool(window and window.get("roster_period_parameter")),
            "assessments": [
                {**subject, "status": "resolved", "rationale": "Checked the exact frozen design obligation.",
                 "evidence_keys": payload["allowed_evidence_handles"][:1],
                 "claim_ids": [window["claim_id"]] if window and subject["kind"] == "timing" else []}
                for subject in payload["required_material_subjects"]
            ],
        })

    monkeypatch.setattr(model_access, "structured", structured)
    return seen


def get_design(client, run):
    response = client.get(f"{ROOT}/{run['id']}/design")
    assert response.status_code == 200, response.text
    return response.json()


def begin(owner, study, proposed, monkeypatch, *, edit=None):
    seen = scripted(monkeypatch, proposed, edit=edit)
    run = start(owner, study)
    process(UUID(run["id"]))
    return run, seen


def test_design_receives_frozen_storage_types_and_rejects_incompatible_bindings(owner, monkeypatch):
    private_label = "source-private-group"
    study = make_study(owner, width=3, rows=[[private_label, "1", "2025"]])

    def author(proposal, payload):
        if isinstance(proposal, ScientificProposal) and "last_rejection" not in payload:
            proposal.policy.data.bindings[0].value_type = "number"
        return proposal

    run, seen = begin(owner, study, draft(study), monkeypatch, edit=author)
    result = get_design(owner, run)
    assert result["state"] == "policy_accepted", result
    assert result["policy"]["scientific_policy"]["data"]["bindings"][0]["value_type"] == "text"
    proposals = [payload for schema, payload in seen if schema is ScientificProposal]
    assert {item["label"]: item["source_storage"] for item in proposals[0]["column_bindings"]} == {
        "assignment": "text_required", "eligible": "numeric_compatible", "audit_clock": "numeric_compatible",
    }
    assert len(proposals) == 2 and proposals[1]["last_rejection"]
    assert private_label not in json.dumps([payload for _, payload in seen])


def test_cluster_policy_reopens_from_its_historical_source(owner, monkeypatch):
    study = make_study(owner)
    run, seen = begin(owner, study, draft(study, "cluster.uniform_fixed_count"), monkeypatch)
    ready = get_design(owner, run)
    assert ready["state"] == "policy_accepted", ready
    policy = ready["policy"]
    assert "readiness" not in ready
    assert policy["snapshot"]["context_revision_id"] == str(study.revision)
    assert policy["decision_frontier"] and ready["coverage"] == {"reviewed": 20, "total": 20}
    first_skeptic = next(payload for schema, payload in seen if schema is WorkPlan)
    assert first_skeptic["role"] == "skeptic" and "proposal" not in first_skeptic
    for _, payload in seen:
        assert "never-expose-rows" not in json.dumps(payload)
        assert "Eligibility protocol" not in json.dumps(payload)
    original_call_count = len(seen)

    apply(owner, study, proposal(study))
    process(UUID(run["id"]))
    assert len(seen) == original_call_count
    with independent(owner) as reopened:
        assert get_design(reopened, run) == ready
        history = reopened.get(f"{ROOT}/{run['id']}/design/policies/1").json()
        assert history["is_current"] and history["policy"] == policy
    with Session(engine()) as db:
        assert db.scalar(select(func.count()).select_from(ExperimentPolicy)) == 1
        assert db.scalar(select(func.count()).select_from(ExperimentReadiness)) == 0
        assert db.scalar(text("select count(*) from procrastinate_jobs where task_name = 'experiment.run'")) == 1
        assert db.scalar(text("select count(*) from procrastinate_jobs")) == 1


@pytest.mark.parametrize("standalone", [False, True])
def test_cluster_handoff_preserves_roster_requirement(owner, monkeypatch, standalone):
    study = make_study(owner)
    proposed = draft(study, "cluster.uniform_fixed_count")
    policy = proposed.policy
    if standalone:
        policy.steps[0].depends_on = ["roster_guard"]
        policy.steps.insert(0, AnalysisStep.model_validate({
            "id": "roster_guard",
            "purpose": "data_check",
            "method": {
                "id": "data_integrity.unique_complete_observation_keys", "version": 1,
                "definition": "Verify each eligible unit has one complete response.",
                "admissible_inputs": "Eligible unit identifiers.",
                "selection_rule": "Use the pinned eligible roster.",
                "correctness": "Reject missing or duplicate eligible responses.",
            },
            "inputs": [{"name": "keys", "reference": "eligible_unit"}],
            "outputs": [{"id": "roster_check_output", "meaning": "Roster check status", "shape": "check"}],
        }))
    policy.checks.append(CheckSpec(
        id="complete_roster", kind="data_check", requirement="unique_complete_observation_keys",
        step_id="roster_guard" if standalone else "main", purpose="Verify the complete eligible roster",
        required=True, valid_outcomes=["true"] if standalone else ["passed"], adverse_outcomes=[],
        on_failure="data_feasibility_failure", on_missing="data_feasibility_failure",
        on_inconclusive="data_feasibility_failure",
    ))
    run, _ = begin(owner, study, proposed, monkeypatch)
    saved = get_design(owner, run)["policy"]
    handoff = read_coding_handoff(study.owner, UUID(run["id"]), expected_revision=1, expected_digest=saved["digest"])
    science = handoff.policy.scientific_policy
    (primary,) = (step for step in science.steps if step.purpose == "primary")
    (eligible_unit,) = (item for item in primary.inputs if item.name == "eligible_unit")
    assert eligible_unit.reference == science.data.unit_keys[0] == "eligible_unit"
    assert science.checks[-1] == policy.checks[-1]
    if standalone:
        assert primary.depends_on == ["roster_guard"]
        assert science.steps[0].id == "roster_guard"


@pytest.mark.parametrize(("method", "indexed"), [
    ("cluster.uniform_fixed_count", False),
    ("panel.difference_in_differences", False), ("discontinuity.fuzzy_local", False),
    ("panel.difference_in_differences", True),
])
def test_coding_gets_the_exact_policy_and_fixed_libraries_with_registry_off(owner, monkeypatch, tmp_path, method, indexed):
    study = make_study(owner)
    monkeypatch.setattr(capabilities, "_RECORD", tmp_path / "unavailable-registry.json")

    def fail_registry(*args, **kwargs):
        pytest.fail("Design and Coding delivery must complete while qualification is unavailable.")

    monkeypatch.setattr(capabilities, "qualified_cluster", fail_registry)
    run, _ = begin(owner, study, draft(study, method, indexed=indexed), monkeypatch)
    identity = UUID(run["id"])
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    assert "readiness" not in view
    digest = view["policy"]["digest"]
    handoff = read_coding_handoff(study.owner, identity, expected_revision=1, expected_digest=digest)
    assert handoff.policy.model_dump(mode="json") == view["policy"]
    assert handoff.policy.scientific_policy.steps[0].method.id == method
    if indexed:
        assert handoff.policy.scientific_policy.results[0].dimensions[0].indices == ["7 days", "28 days"]
    lock = Path("docker/explore.requirements.txt").read_bytes()
    pins = dict(line.split("==") for line in lock.decode().splitlines() if line and not line.startswith("#"))
    assert handoff.environment.python == "3.12"
    assert handoff.environment.packages == pins
    assert handoff.environment.requirements_sha256 == sha256(lock).hexdigest()
    with pytest.raises(DesignConflict):
        read_coding_handoff(study.owner, identity, expected_revision=1, expected_digest="0" * 64)
    with pytest.raises(RunNotFound):
        read_coding_handoff(UUID(int=0), identity, expected_revision=1, expected_digest=digest)
    assert owner.post(f"{ROOT}/{identity}/execute", json=handoff.model_dump(mode="json")).status_code == 404


def test_late_material_evidence_blocks_old_actionable_handoff(owner, monkeypatch, tmp_path):
    study = make_study(owner)
    run, _ = begin(owner, study, draft(study), monkeypatch)
    saved = get_design(owner, run)["policy"]
    with Session(engine()) as db:
        transaction = ExperimentTransaction(db, LocalFiles(tmp_path))
        record = transaction.owned_run(study.owner, UUID(run["id"]))
        store = ExperimentDesignStore(db)
        version, state = store.checkpoint(record.id)
        stale = state.model_copy(deep=True)
        finding = ScientificObjection(
            evidence_key=RELATION, decision_ids=["eligibility"], explanation="Review downstream consequences.",
            effect_target_ids=["main_effect"],
        )
        assert register_material_finding(record.id, version, decision_frontier(state), finding)
        new_version, reopened = store.checkpoint(record.id)
        assert new_version > version and reopened.open_decisions == ["analysis_rule", "eligibility"]
        assert reopened.open_effect_targets == ["main_effect"]
        assert reopened.active_delivery_id != state.active_delivery_id
        original = Handoffs().historical(store, record, 1)
        assert not original.is_current and original.policy.digest == saved["digest"]
        with pytest.raises(DesignConflict):
            Handoffs().read_handoff(store, record, expected_revision=1, expected_digest=saved["digest"])
        with pytest.raises(DesignConflict):
            Handoffs().seal(
                store, record, transaction.frozen(study.owner, study.version, study.revision), version,
                stale, original.policy.scientific_policy,
            )


def test_effect_targets_require_their_own_explicit_reopening():
    original = draft().policy
    updated = original.model_copy(deep=True)
    updated.effects[0].primary_step = "new_estimator"
    require_effect_target_scope(original, updated, [])

    updated.effects[0].outcome = "A different outcome measure"
    updated.effects[0].horizon = "Four weeks"
    with pytest.raises(PolicyRejected):
        require_effect_target_scope(original, updated, ["other_effect"])
    require_effect_target_scope(original, updated, ["main_effect"])


def test_evidence_only_authority_is_not_expanded(owner, monkeypatch):
    study = make_study(owner)
    monkeypatch.setattr(settings(), "experiment_design_enabled", False)
    old = start(owner, study)
    assert old["capability_scope"] == CAPABILITY_SCOPE
    monkeypatch.setattr(settings(), "experiment_design_enabled", True)
    process(UUID(old["id"]))
    assert get_design(owner, old)["state"] == "evidence_only"
    with pytest.raises(DesignConflict):
        read_coding_handoff(study.owner, UUID(old["id"]), expected_revision=1, expected_digest="0" * 64)
    with independent(owner) as stranger:
        stranger.post("/api/auth/login", json={"email": "other@example.com", "password": PASSWORD})
        assert stranger.get(f"{ROOT}/{old['id']}/design").status_code == 404


def test_common_policy_rejects_orphan_primary_and_wrong_joint_shape():
    procedure = draft(indexed=True).policy
    validate_policy(procedure, set(COLUMNS), {RELATION})
    procedure.results[0].joint_coverage_rule = None
    with pytest.raises(PolicyRejected):
        validate_policy(procedure, set(COLUMNS), {RELATION})
    procedure.results[0].joint_coverage_rule = "Joint band."
    validate_policy(procedure, set(COLUMNS), {RELATION})
    alternative = procedure.steps[0].model_copy(deep=True)
    alternative.id = "undeclared_alternative"
    alternative.outputs[0].id = "undeclared"
    procedure.steps.append(alternative)
    with pytest.raises(PolicyRejected):
        validate_policy(procedure, set(COLUMNS), {RELATION})


def test_policy_assembler_resolves_exact_declared_outputs_and_effect_results(owner, monkeypatch):
    study = make_study(owner, width=5)
    proposed = draft(study)
    policy = proposed.policy
    primary = policy.steps[0]
    preparation = primary.model_copy(deep=True)
    preparation.id = "prepare"
    preparation.purpose = "transformation"
    preparation.outputs[0].id = "aligned"
    policy.steps.insert(0, preparation)
    primary.inputs[0].reference = "prepare.aligned"
    primary.depends_on = ["eligibility"]
    primary.outputs.append(primary.outputs[0].model_copy(update={"id": "effect_uncertainty"}))
    policy.results.append(policy.results[0].model_copy(update={
        "id": "uncertainty", "output_id": "effect_uncertainty",
    }))
    run, _ = begin(owner, study, proposed, monkeypatch)
    ready = get_design(owner, run)
    assert ready["state"] == "policy_accepted", ready
    sealed = ready["policy"]["scientific_policy"]
    assert sealed["steps"][1]["inputs"][0]["reference"] == "aligned"
    assert sealed["steps"][1]["depends_on"] == ["prepare"]
    assert sealed["steps"][1]["prerequisite_claims"] == ["eligibility"]
    assert sealed["effects"][0]["result_ids"] == ["primary", "uncertainty"]


def test_program_receipt_rejects_passing_label_with_adverse_status():
    from backend.analysis_run.program_contracts import ProgramInvalid, ProgramResult, validate_result

    policy = draft(method="cluster.uniform_fixed_count").policy
    result = ProgramResult.model_validate({
        "source_rows": 1,
        "results": {"primary": [{"metrics": {"estimate": 2.0}}]},
        "checks": {"pre_placebo": {"status": "adverse", "outcome": "passed"}},
    })
    with pytest.raises(ProgramInvalid):
        validate_result(policy, result, 1)
    result.checks["pre_placebo"].outcome = "adverse"
    validate_result(policy, result, 1)


def test_redaction_withholds_prior_estimates_and_source_names():
    from backend.analysis_run.contracts import EvidenceRecord

    state = DesignCheckpoint()
    item = EvidenceRecord(kind="statement", key=RELATION, value="The intervention lifted employment by 7%.")
    assert safe_record(item, state).masked
    state.input_reviews[Passage.statement(item.key, item).digest] = "withhold"
    assert safe_record(item, state).masked
    item.value = "The effect of 2006 regulations is the target."
    state.input_reviews[Passage.statement(item.key, item).digest] = "allow"
    assert safe_record(item, state).value == item.value
    item.qualifications = "In fact the change was up seven percent."
    assert safe_record(item, state).masked
    assert safe_record(EvidenceRecord(
        kind="source", key="sources.record", value="raw_private-filename.csv",
    ), state).value == "[Pinned source]"


def test_author_and_skeptic_repair_only_offered_selectors(owner, monkeypatch):
    study = make_study(owner, width=8)

    def adversarial(value, payload):
        if isinstance(value, WorkPlan) and payload["role"] == "skeptic" and "last_rejection" not in payload:
            value.scope_handles = ["s99999"]
        if isinstance(value, ScientificProposal):
            if "last_rejection" not in payload:
                value.policy.claims[0].evidence_keys = ["not_an_offered_reference"]
            elif "earlier_rejections" not in payload:
                value.policy.steps[0].inputs[0].reference = "undeclared_input"
        return value

    run, seen = begin(owner, study, draft(study), monkeypatch, edit=adversarial)
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    assert view["policy"]["scientific_policy"]["claims"][0]["evidence_keys"] == [RELATION]
    assert [schema for schema, payload in seen if "last_rejection" in payload] == [
        WorkPlan, ScientificProposal, ScientificProposal,
    ]
    inputs = view["policy"]["scientific_policy"]["steps"][0]["inputs"]
    assert all(item["reference"] != "undeclared_input" for item in inputs)


def test_sealed_policy_survives_late_worker_failure_and_legacy_readiness(owner, monkeypatch, tmp_path, fail_delivery):
    study = make_study(owner)
    run, _ = begin(owner, study, draft(study), monkeypatch)
    identity = UUID(run["id"])
    accepted = get_design(owner, run)
    assert accepted["state"] == "policy_accepted"
    digest = accepted["policy"]["digest"]
    with Session(engine()) as db:
        record = ExperimentTransaction(db, LocalFiles(tmp_path)).owned_run(study.owner, identity)
        store = ExperimentDesignStore(db)
        version, checkpoint = store.checkpoint(record.id)
        assert checkpoint.active_delivery_id is not None
        mark_failed_id = checkpoint.active_delivery_id
        db.add(ExperimentReadiness(
            run_id=identity, policy_revision=1, revision=1,
            record={"policy_digest": digest, "status": "gap"},
        ))
        checkpoint.disposition = DesignDisposition(
            kind="operational_failure", reason="An older worker failed after accepting the policy.",
        )
        store.save(record, version, checkpoint, "Saved a legacy post-seal failure.")
    mark_failed(fail_delivery(mark_failed_id))
    assert get_design(owner, run) == accepted
    handoff = read_coding_handoff(study.owner, identity, expected_revision=1, expected_digest=digest)
    assert handoff.policy.model_dump(mode="json") == accepted["policy"]
    with Session(engine()) as db:
        assert db.scalar(select(func.count()).select_from(ExperimentReadiness)) == 1


@pytest.mark.parametrize("width, oversized", [(5, False), (8, True), (10, False)])
def test_design_budget_follows_evidence_and_reopens_the_exact_handoff(owner, monkeypatch, width, oversized):
    study = make_study(owner, width, oversized=oversized)
    run, seen = begin(owner, study, draft(study), monkeypatch)
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    assert view["coverage"] == {"reviewed": width, "total": width}
    identity = UUID(run["id"])
    with Session(engine()) as db:
        _, checkpoint = ExperimentDesignStore(db).checkpoint(identity)
        assert checkpoint.required_evidence_keys == [RELATION]
        assert set(checkpoint.coverage) == set(study.columns)
        assert RELATION in checkpoint.evidence
        requests = [receipt for receipt in checkpoint.receipts if receipt.request is not None]
        assert requests[0].request.keys == [RELATION]
        assert all(receipt.request.mode == "exact" for receipt in requests)
        assert len({receipt.query for receipt in requests}) == len(requests)
        assert sum(RELATION in receipt.delivered_keys for receipt in requests) == 1
        assert (sum(RELATION in receipt.request.keys for receipt in requests) > 1) == oversized
    policy = view["policy"]
    assert read_coding_handoff(study.owner, identity, expected_revision=1, expected_digest=policy["digest"]).policy.digest == policy["digest"]
    assert any(schema is ScientificReview for schema, _ in seen)


def test_design_automatically_resumes_same_run_and_fences_duplicate_delivery(owner, monkeypatch):
    study = make_study(owner, 8, oversized=True)
    seen = scripted(monkeypatch, draft(study))
    run = start(owner, study)
    assert run["capability_scope"] == DESIGN_SCOPE
    assert get_design(owner, run)["state"] == "queued"
    identity = UUID(run["id"])

    def checkpoint():
        with Session(engine()) as db:
            return ExperimentDesignStore(db).checkpoint(identity)

    _, initial = checkpoint()
    # Allow the inventory and exact record reviews to finish, then yield on the completed read.
    times = iter((0, 0, 0, 0, settings().experiment_design_slice_seconds + 1))
    monkeypatch.setattr(experiment_design, "monotonic", lambda: next(times))
    process(identity, initial.active_delivery_id)
    version, paused = checkpoint()
    assert paused.phase == "skeptic_plan"
    assert paused.active_delivery_id != initial.active_delivery_id
    assert len(paused.receipts) > 1
    assert RELATION in paused.evidence
    with Session(engine()) as db:
        queued = db.execute(
            text("SELECT task_name, args FROM procrastinate_jobs WHERE id = :id"),
            {"id": paused.active_delivery_id},
        ).one()
        assert queued.task_name == "experiment.run" and queued.args["run_id"] == str(identity)
    monkeypatch.setattr(experiment_design, "monotonic", lambda: 0)
    process(identity, initial.active_delivery_id)
    assert checkpoint()[0] == version
    process(identity, paused.active_delivery_id)
    final_version, completed = checkpoint()
    process(identity, paused.active_delivery_id)
    assert checkpoint()[0] == final_version
    assert completed.phase == "accepted"
    assert completed.receipts[:len(paused.receipts)] == paused.receipts
    assert len({receipt.query for receipt in completed.receipts}) == len(completed.receipts)
    assert [schema for schema, _ in seen].count(ScientificProposal) == 1
    assert len(get_design(owner, run)["history"]) == 1


class WorkerCrash(RuntimeError):
    pass


def test_interrupted_exact_scope_recovers_without_partial_records(owner, monkeypatch):
    study = make_study(owner, 5, oversized=True)
    scripted(monkeypatch, draft(study))
    run = start(owner, study)
    identity = UUID(run["id"])
    read_page = ScopeReader.read_page

    def interrupt(reader, query):
        if query.mode == "exact" and query.cursor is not None:
            raise WorkerCrash()
        return read_page(reader, query)

    monkeypatch.setattr(ScopeReader, "read_page", interrupt)
    with pytest.raises(WorkerCrash):
        process(identity)
    with Session(engine()) as db:
        _, checkpoint = ExperimentDesignStore(db).checkpoint(identity)
        assert len(checkpoint.coverage) == 5
        assert not checkpoint.receipts and not checkpoint.evidence
    monkeypatch.setattr(ScopeReader, "read_page", read_page)
    process(identity, checkpoint.active_delivery_id)
    assert get_design(owner, run)["state"] == "policy_accepted"


def test_key_checks_reject_an_unrelated_binding_for_any_method(owner, monkeypatch):
    study = make_study(owner, width=5)
    proposed = draft(study)
    policy = proposed.policy
    policy.steps[0].inputs = [item for item in policy.steps[0].inputs if item.reference != policy.data.unit_keys[0]]
    policy.checks.append(CheckSpec(
        id="unique_source_rows", kind="data_check", requirement="unique_observation_keys",
        step_id=policy.steps[0].id, purpose="Check that the input key identifies one row.",
        required=True, valid_outcomes=["passed"], adverse_outcomes=[], on_failure="data_feasibility_failure",
        on_missing="data_feasibility_failure", on_inconclusive="data_feasibility_failure",
    ))
    run, _ = begin(owner, study, proposed, monkeypatch)
    view = get_design(owner, run)
    assert view["state"] == "disposition"
    assert view["policy"] is None and view["disposition"]["kind"] == "operational_incomplete"


def test_design_reports_spending_ceiling_separately_from_scientific_limitation(owner, monkeypatch):
    study = make_study(owner, 5)
    monkeypatch.setattr(settings(), "experiment_design_token_ceiling", 1)
    run, seen = begin(owner, study, draft(study), monkeypatch)
    view = get_design(owner, run)
    assert not seen
    assert view["state"] == "disposition"
    assert view["disposition"]["kind"] == "operational_incomplete"
    assert view["policy"] is None


@pytest.mark.parametrize("width", [20, 200, 2000])
def test_design_preserves_scope_at_each_width(owner, monkeypatch, width):
    monkeypatch.setattr(settings(), "max_columns", 2000)
    monkeypatch.setattr(experiment_design, "monotonic", lambda: 0)
    study = make_study(owner, width)
    run, seen = begin(owner, study, draft(study), monkeypatch)
    view = get_design(owner, run)
    if view["state"] == "designing":
        identity = UUID(run["id"])
        with Session(engine()) as db:
            checkpoint = ExperimentDesignStore(db).checkpoint(identity)
            assert checkpoint is not None
            delivered = checkpoint[1].active_delivery_id
        process(identity, delivered)
        view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    assert view["coverage"] == {"reviewed": width, "total": width}
    batches = [payload["inventory"] for schema, payload in seen if schema is CoverageReview]
    keys = [item["id"] for page in batches for item in page]
    assert len(keys) == len(set(keys)) == width
    assert all(len(page) <= 32 for page in batches)
    audit = next(item for page in batches for item in page if item["id"] == study.columns[2])
    assert audit["reviewed_meaning_timing"] == [
        {"field": "collection_time", "text": "Audits use occurrence time."},
    ]
    for step in view["policy"]["scientific_policy"]["steps"]:
        assert step["method"]["id"] == "panel.difference_in_differences"


@pytest.mark.parametrize("reverse", [False, True])
def test_design_carries_cross_page_synthesis_through_draft_and_review(owner, monkeypatch, reverse):
    facts = (
        "County-year records do not include a separate state identifier.",
        "The adoption field records the first policy year of the county's state.",
    )
    positions = (55, 2) if reverse else (2, 55)
    study = make_study(owner, 56, column_definitions=dict(zip(positions, facts, strict=True)))
    field_for_column = {study.columns[position]: fact for position, fact in zip(positions, facts, strict=True)}
    original_save = ExperimentDesignStore.save
    interrupted = False

    def with_synthesis(reply, payload):
        if not isinstance(reply, CoverageReview):
            return reply
        findings = payload["study_synthesis"]["findings"]
        updates = []
        for entry in payload["inventory"]:
            if entry["id"] in field_for_column:
                updates.append({
                    "topic": "assignment", "kind": "lead", "statement": field_for_column[entry["id"]],
                    "column_ids": [entry["id"]],
                    **({"related_finding": findings[0]["id"], "relationship": "qualifies"} if findings else {}),
                })
        return CoverageReview.model_validate({**reply.model_dump(), "synthesis_updates": updates})

    def interrupt_once(store, run, version, state, summary, *args, **kwargs):
        nonlocal interrupted
        if state.inventory_pages == 1 and state.synthesis and not interrupted:
            interrupted = True
            raise WorkerCrash()
        return original_save(store, run, version, state, summary, *args, **kwargs)

    seen = scripted(monkeypatch, draft(study), edit=with_synthesis)
    monkeypatch.setattr(ExperimentDesignStore, "save", interrupt_once)
    run = start(owner, study)
    identity = UUID(run["id"])
    with pytest.raises(WorkerCrash):
        process(identity)
    with Session(engine()) as db:
        _, checkpoint = ExperimentDesignStore(db).checkpoint(identity)
        assert checkpoint.inventory_pages == 0 and checkpoint.inventory_cursor is None
        assert checkpoint.synthesis == [] and checkpoint.coverage == {}

    process(identity)
    assert get_design(owner, run)["state"] == "policy_accepted"
    with Session(engine()) as db:
        _, checkpoint = ExperimentDesignStore(db).checkpoint(identity)
        first, second = checkpoint.synthesis
        assert second.related_finding == first.id and second.relationship == "qualifies"
        assert len(set(item.inventory_sha256 for item in checkpoint.synthesis)) == 2
        assert {item.statement for item in checkpoint.synthesis} == set(facts)
        assert all(item.evidence_keys for item in checkpoint.synthesis)

    later_work = [(schema, payload) for schema, payload in seen if schema in (ScientificProposal, ScientificReview)]
    assert {schema for schema, _ in later_work} == {ScientificProposal, ScientificReview}
    for _, payload in later_work:
        findings = payload["study_synthesis"]["findings"]
        assert {item["statement"] for item in findings} == set(facts)
        full_evidence = {item["evidence_handle"]: item["value"] for item in payload["evidence"]}
        assert all(item["statement"] in [full_evidence[key] for key in item["evidence_keys"]] for item in findings)
        assert "never-expose-rows" not in json.dumps(payload["study_synthesis"])


def test_coverage_transport_restores_current_page_columns_in_synthesis(monkeypatch):
    column_id = "a" * 32

    def transport(request):
        assert request.model == "gemini-3.8-flash"
        assert request.thinking_level == "MEDIUM"
        encoded = request.schema
        assert "synthesis_updates" in encoded["required"]
        assert encoded["$defs"]["SynthesisUpdate"]["properties"]["column_ids"]["items"]["enum"] == ["c1"]
        raw = {"dispositions": {"c1": "relevant"}, "reason": "The field describes assignment.",
               "synthesis_updates": [{"topic": "assignment", "kind": "lead",
                                      "statement": "Group c1 could record first policy adoption.", "column_ids": ["c1"]}]}
        assert request.reference_decoder is not None
        reply = CoverageReview.model_validate(request.reference_decoder(raw))
        raw["synthesis_updates"][0]["column_ids"] = ["c2"]
        with pytest.raises(experiment_design.SelectionError):
            request.reference_decoder(raw)
        return reply

    monkeypatch.setattr(model_access, "structured", transport)
    reply = VertexDesign().ask(CoverageReview, "Review", {"inventory": [{"id": column_id, "label": "assignment"}]})
    assert reply.synthesis_updates[0].column_ids == [column_id]
    assert reply.synthesis_updates[0].statement == "Group c1 could record first policy adoption."


def test_synthesis_keeps_a_late_challenge_with_its_early_premise_in_the_bounded_view():
    first = SynthesisFinding(id="f1", topic="assignment", kind="open_question",
                             statement="Can the cohort be identified from the recorded columns?",
                             column_ids=["a" * 32], evidence_keys=["columns.early"], inventory_sha256="1" * 64)
    middle = [
        SynthesisFinding(id=f"f{page}", topic="scope", kind="lead", statement="Additional field " + "雪" * 220,
                         column_ids=["b" * 32], evidence_keys=[f"columns.scope{page}"], inventory_sha256="2" * 64)
        for page in range(2, 80)
    ]
    last = SynthesisFinding(id="f80", topic="assignment", kind="lead",
                            statement="The first year records the county's state adoption.",
                            column_ids=["c" * 32], evidence_keys=["columns.adoption"], inventory_sha256="3" * 64,
                            related_finding=first.id, relationship="resolves")
    view = synthesis_view([first, *middle, last])
    assert {first.id, last.id} <= {finding.id for finding in view}
    assert len(view) <= SYNTHESIS_VIEW_FINDINGS
    assert len(canonical_bytes([item.preview() for item in view])) <= SYNTHESIS_VIEW_BYTES


def test_provider_repair_uses_declared_paths_without_model_content():
    with pytest.raises(ValidationError) as rejected:
        WorkPlan.model_validate({"unexpected_private_value": "never-expose-raw", "scope_handles": [42]})
    error = model_access.InvalidModelOutput("never-expose-raw", rejected.value)
    correction = experiment_design._validation_hint(error, WorkPlan)
    assert "scope_handles.0" in correction
    assert "<field>" in correction
    assert "unexpected_private_value" not in correction
    assert "never-expose-raw" not in correction


@pytest.mark.parametrize("obstructed", [False, True])
def test_critic_cannot_repeat_finished_scope_or_hide_a_material_gap(owner, monkeypatch, obstructed):
    study = make_study(owner)

    def critique(response, payload):
        if not isinstance(response, ScientificReview):
            return response
        menu = payload["offered_scopes"]
        assert not any(item["id"] == RELATION for item in menu)
        assert not any(item["kind"] == "source" and item["id"] == str(study.source) for item in menu)
        if obstructed:
            return ScientificReview(action="unresolved", summary="A material premise remains unsupported.")
        return response.model_copy(update={"followup": WorkPlan(premise="No additional scope is needed.")})

    run, seen = begin(owner, study, draft(study), monkeypatch, edit=critique)
    view = get_design(owner, run)
    assert len([schema for schema, _ in seen if schema is ScientificReview]) == (1 if obstructed else 2)
    if obstructed:
        assert view["state"] == "disposition" and view["policy"] is None
        assert view["disposition"]["kind"] == "operational_incomplete"
    else:
        assert view["state"] == "policy_accepted", view


def test_claims_supply_exact_decision_frontier_before_skeptical_review(owner, monkeypatch):
    study = make_study(owner)
    declared = draft(study)
    declared.decisions = []
    run, seen = begin(owner, study, declared, monkeypatch)
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    claims = {item["id"] for item in view["policy"]["scientific_policy"]["claims"]}
    assert {item["id"] for item in view["policy"]["decision_frontier"]} == claims
    skeptic = next(payload for schema, payload in seen if schema is ScientificReview)
    assert {item["id"] for item in skeptic["decisions"]} == claims
    with Session(engine()) as db:
        _, state = ExperimentDesignStore(db).checkpoint(UUID(run["id"]))
        eligibility = next(item for item in state.decisions if item.id == "eligibility")
        assert eligibility.statement == declared.policy.claims[0].statement
        assert eligibility.evidence_keys == [RELATION]


def test_fuzzy_unit_key_normalizes_only_exact_identity_and_keeps_all_citations():
    policy = draft(method="discontinuity.fuzzy_local").policy
    bind = policy.data.bindings[0]
    policy.data.unit_keys = [bind.column_id]
    resolve_binding_keys(policy)
    assert policy.data.unit_keys == [bind.id]
    policy.data.unit_keys = ["label_not_a_binding"]
    with pytest.raises(PolicyRejected):
        resolve_binding_keys(policy)

    identifiers = [f"e{i}" for i in range(20)]
    claim = ClaimSpec(
        id="linked_eligibility", statement="Evidence links the eligible unit.",
        basis="supplied_fact", evidence_keys=identifiers + identifiers,
    )
    assert claim.evidence_keys == identifiers


def test_design_reads_unused_column_definitions_only_when_needed(owner, monkeypatch):
    description = "Color of the tray holding the printed payroll copy."
    study = make_study(owner, 6, column_definitions={5: description})
    unused = study.columns[-1]
    run, seen = begin(owner, study, draft(study), monkeypatch)
    assert get_design(owner, run)["state"] == "policy_accepted"
    inventory = next(payload["inventory"] for schema, payload in seen if schema is CoverageReview)
    assert any(item["id"] == unused and item["reviewed_meaning_timing"][0]["text"] == description for item in inventory)
    for schema, payload in seen:
        if schema in {ScientificProposal, ScientificReview}:
            assert all(item["value"] != description for item in payload["evidence"])
    with Session(engine()) as db:
        _, checkpoint = ExperimentDesignStore(db).checkpoint(UUID(run["id"]))
        assert checkpoint.coverage[unused].disposition == "unused"
        assert all(not key.startswith(f"columns.{unused}.") for key in checkpoint.evidence)


@pytest.mark.parametrize("lookup", ["requested", "bound"])
def test_reviewed_unit_identity_reopens_unused_column_for_fuzzy_design(owner, monkeypatch, lookup):
    description = "Each person gets one number, and each number is used for only one person."
    study = make_study(owner, column_definitions={7: description})
    true_identity = study.columns[7]

    def retry_with_reviewed_identity(output, payload):
        if isinstance(output, WorkPlan) and lookup == "requested" and payload["role"] == "author":
            scope = next(item for item in payload["offered_scopes"] if item["kind"] == "column" and item["id"] == true_identity)
            assert scope["safe_hint"] == "extra_4"
            return WorkPlan(premise="Confirm the participant number.", scope_handles=[scope["handle"]])
        if isinstance(output, ScientificReview):
            assert any(item["value"] == description for item in payload["evidence"])
        if not isinstance(output, ScientificProposal):
            return output
        assert any(item["value"] == description for item in payload["evidence"]) == (lookup != "bound")
        assert true_identity in payload["allowed_column_ids"]
        output.policy.data.bindings.append(DataBinding(
            id="participant", column_id=true_identity, meaning="Reviewed unique participant identity", value_type="text",
        ))
        output.policy.data.unit_keys = ["participant"]
        return output

    run, _ = begin(owner, study, draft(study, method="discontinuity.fuzzy_local"), monkeypatch, edit=retry_with_reviewed_identity)
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    data = view["policy"]["scientific_policy"]["data"]
    assert data["unit_keys"] == ["participant"]
    assert next(item["column_id"] for item in data["bindings"] if item["id"] == "participant") == true_identity


@pytest.mark.parametrize("alias", ["1" * 32, "Observation key"])
def test_transport_resolves_exact_frozen_column_references_before_policy_validation(alias):
    candidate = draft().model_dump(mode="json")
    policy = candidate["policy"]
    binding = policy["data"]["bindings"][0]
    identity = "1" * 32
    binding.update(id=alias, column_id=identity)
    policy["data"]["unit_keys"] = [identity]
    policy["steps"][0]["inputs"][0]["reference"] = alias
    with pytest.raises(ValueError):
        ScientificProposal.model_validate(candidate)
    decoded = experiment_design._decode_policy_bindings(candidate, {identity: "column_1"})
    result = ScientificProposal.model_validate(decoded).policy
    assert result is not None
    assert result.data.bindings[0].column_id == identity
    assert result.data.unit_keys == ["column_1"]
    assert result.steps[0].inputs[0].reference == "column_1"
    assert result.steps[0].method.id == policy["steps"][0]["method"]["id"]


def test_paired_source_records_can_reach_coding_without_column_keys(owner, monkeypatch):
    study = make_study(owner, width=5)
    proposed = draft(study)
    proposed.policy.data.unit_keys = []
    proposed.policy.data.grain = "One restaurant in each source record with both measurements already aligned."
    run, _ = begin(owner, study, proposed, monkeypatch)
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    policy = view["policy"]
    handoff = read_coding_handoff(study.owner, UUID(run["id"]), expected_revision=1, expected_digest=policy["digest"])
    assert handoff.policy.scientific_policy.data.unit_keys == []


def test_keyless_rows_cannot_replace_a_reviewed_key_or_require_a_key_check():
    proposed = draft()
    policy = proposed.policy
    policy.data.unit_keys = []
    with pytest.raises(PolicyRejected):
        reconcile_source_row_key(policy, COLUMNS[:2])

    policy.checks.append(CheckSpec(
        id="distinct_keys", kind="data_check", requirement="unique_observation_keys", step_id="main",
        purpose="Verify distinct observation keys.", required=True, valid_outcomes=["valid"], adverse_outcomes=[],
        on_failure="data_feasibility_failure", on_missing="data_feasibility_failure", on_inconclusive="data_feasibility_failure",
    ))
    with pytest.raises(PolicyRejected):
        validate_policy(policy, set(COLUMNS), {RELATION})

    data = policy.data.model_dump(mode="json")
    with pytest.raises(ValidationError):
        type(policy.data).model_validate({**data, "source_views": ["pinned_dataset", "other_view"]})


def add_grain_guard(panel):
    guard = panel.steps[0].model_copy(deep=True, update={"id": "verify_grain", "purpose": "data_check"})
    guard.outputs[0].id = "grain_reconciled"
    panel.steps.insert(0, guard)
    panel.checks = [CheckSpec(
        id="grain_integrity", kind="data_check", requirement="unique_complete_observation_keys",
        step_id="verify_grain", purpose="Require unique normalized rows and complete windows.", required=True,
        valid_outcomes=["passed", "invalid"], adverse_outcomes=["invalid"], on_failure="data_feasibility_failure",
        on_missing="withhold_verified_publication", on_inconclusive="withhold_verified_publication",
    )]
    return guard


def test_check_assertions_keep_receipts_separate_and_enforce_declared_panel_grain():
    cluster = draft(method="cluster.uniform_fixed_count").policy
    validate_policy(cluster, set(COLUMNS), {RELATION})
    cluster.checks[0].requirement = cluster.results[0].receipt_types[0]
    with pytest.raises(PolicyRejected):
        validate_policy(cluster, set(COLUMNS), {RELATION})

    panel = draft().policy
    panel.data.unit_keys = ["worker", "assignment"]
    panel.data.require_complete_keys = True
    with pytest.raises(PolicyRejected):
        validate_policy(panel, set(COLUMNS), {RELATION})
    guard = add_grain_guard(panel)
    validate_policy(panel, set(COLUMNS), {RELATION})
    panel.checks[0].requirement = "unique_observation_keys"
    with pytest.raises(PolicyRejected):
        validate_policy(panel, set(COLUMNS), {RELATION})
    panel.data.require_complete_keys = False
    panel.steps.remove(guard)
    panel.checks[0].step_id = "main"
    validate_policy(panel, set(COLUMNS), {RELATION})


def test_reviewed_compound_key_proves_complete_source_grain_without_changing_inference(owner, monkeypatch):
    definition = "Chaque couple (assignment, eligible) identifie une seule observation."
    study = make_study(owner, column_definitions={0: definition})
    proposed = draft(study)
    panel = proposed.policy
    panel.data.units.inference = "one independent worker"
    panel.data.require_complete_keys = True
    add_grain_guard(panel)

    def specify_key(output, payload):
        if isinstance(output, WorkPlan) and payload["role"] == "skeptic":
            assert payload["column_names"][study.columns[0]] == "assignment"
            witness = next(row for row in payload["frozen_study_evidence"] if row["value"] == definition)
            return WorkPlan(premise=output.premise, source_row_key={
                "columns": ["assignment", "eligible"],
                "evidence_keys": [witness["evidence_handle"] if "last_rejection" in payload else "unknown"],
            })
        if isinstance(output, ScientificProposal):
            output.policy.claims.append(ClaimSpec(
                id="record_key", statement=definition, basis="supplied_fact",
                evidence_keys=payload["independent_source_row_key"]["evidence_keys"],
            ))
        return output

    run, seen = begin(owner, study, proposed, monkeypatch, edit=specify_key)
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    reviewed = view["policy"]["scientific_policy"]
    assert reviewed["data"]["unit_keys"] == ["worker", "assignment"]
    assert reviewed["data"]["units"]["inference"] == "one independent worker"
    witness = f"columns.{study.columns[0]}.definition.study-field-0"
    claim = next(item for item in reviewed["claims"] if item["id"] == "record_key")
    assert claim["evidence_keys"] == [witness]
    skeptic = next(payload for schema, payload in seen if schema is ScientificReview)
    assert skeptic["independent_source_row_key"]["columns"] == ["assignment", "eligible"]


@pytest.mark.parametrize("applied_question", [False, True], ids=["historical", "applied"])
def test_existing_author_and_skeptic_calls_get_exact_prespecified_comparison_scope(owner, monkeypatch, applied_question):
    prespecified = "Use an intercept and HC2 with a two-sided 95% normal-reference interval."
    study = make_study(owner, comparison_text=prespecified, applied_question=applied_question)
    run, seen = begin(owner, study, draft(study), monkeypatch)
    assert get_design(owner, run)["state"] == "policy_accepted"
    calls = [(schema, payload) for schema, payload in seen if schema in {ScientificProposal, ScientificReview}]
    assert [schema for schema, _ in calls] == [ScientificProposal, ScientificReview, ScientificReview]
    for _, payload in calls:
        [ref] = payload["prespecified_comparison_evidence"]
        assert payload["evidence"][0]["evidence_handle"] == ref
        assert payload["evidence"][0]["value"] == prespecified


def test_coding_must_reconstruct_every_step_including_diagnostics():
    policy = draft().policy
    rule = {"step_id": policy.effects[0].primary_step, "kind": "fixed", "procedure": "Use all eligible records."}

    def validate(*rules):
        validate_selection_rules(policy, ImplementationReview.model_validate({
            "summary": "No remaining gaps.", "selection_rules": list(rules), "gaps": [],
        }))

    validate(rule)
    for rules in ([], [rule, rule], [{**rule, "kind": "ambiguous"}], [{**rule, "step_id": "different"}]):
        with pytest.raises(PolicyRejected, match="selection rule"):
            validate(*rules)

    policy.steps.append(policy.steps[0].model_copy(update={"id": "diagnostic"}))
    with pytest.raises(PolicyRejected, match="selection rule"):
        validate(rule)
    validate(rule, {**rule, "step_id": "diagnostic"})


def test_science_review_resolves_omissions_for_the_exact_effect():
    policy = draft().policy
    effect = policy.effects[0]
    columns = len(policy.data.bindings)
    effect.adjustment_support = AdjustmentSupport(
        exchangeability_claim="exchangeability", positivity_claim="support", empirical_support_check="overlap",
    )
    assert not review_obligations(policy, columns)
    obligations = review_obligations(policy, columns + 1)
    assert obligations == [{"effect_id": effect.id, "issue": "baseline_selection"}]
    checks = ScientificChecks(
        identification="Conditional on baseline exchangeability.", counterfactual="Concurrent controls.",
        mean_structure="Use baseline covariates.", inference_support="Independent clusters.",
        numerical_contract="Fixed adjustment set.",
    )
    with pytest.raises(PolicyRejected, match="exactly once"):
        validate_resolutions(policy, obligations, checks)
    decision = {
        **obligations[0], "resolution": "conditional", "procedure": "Exclude follow-up covariates.",
        "justification": "These may be affected by assignment.", "claim_id": "not_a_premise",
    }
    checks.scope_resolutions = [ScopeResolution.model_validate(decision)]
    with pytest.raises(PolicyRejected, match="conditional premise"):
        validate_resolutions(policy, obligations, checks)
    checks.scope_resolutions = [ScopeResolution.model_validate({
        **decision, "resolution": "removed_by_design", "claim_id": None,
    })]
    validate_resolutions(policy, obligations, checks)
    policy.data.units.assignment_structure = AssignmentStructure(kind="aggregate_time_series")
    assert review_obligations(policy, columns) == [{"effect_id": effect.id, "issue": "recurring_variation"}]


def test_inferential_effect_requires_its_own_dependence_review():
    policy = draft().policy
    result = policy.results[0]
    result.inference = InferenceSpec(procedure="Average paired differences.", uncertainty="Resample pairs.")
    policy.results.append(result.model_copy(update={"id": "other_interval"}))
    obligations = review_obligations(policy, len(policy.data.bindings))
    assert obligations == [{"effect_id": result.effect_id, "issue": "dependence"}]
    checks = ScientificChecks(
        identification="Random assignment within pairs.", counterfactual="Paired control.",
        mean_structure="Difference.", inference_support="Resample intact pairs.",
        numerical_contract="Prespecified paired analysis.",
    )
    with pytest.raises(PolicyRejected, match="exactly once"):
        validate_resolutions(policy, obligations, checks)
    checks.scope_resolutions = [ScopeResolution(
        effect_id=result.effect_id, issue="dependence", resolution="modeled",
        procedure="Resample intact pairs.", justification="Measurements share a common shock inside the pair.",
    )]
    validate_resolutions(policy, obligations, checks)
    policy.steps[0].prerequisite_claims = ["eligibility", "analysis_rule"]
    resolution = checks.scope_resolutions[0]
    resolution.claim_id = "eligibility"
    validate_resolutions(policy, obligations, checks)
    for resolution.claim_id in ("unbound", "analysis_rule"):
        with pytest.raises(PolicyRejected, match="prerequisite"):
            validate_resolutions(policy, obligations, checks)


def test_recurring_variation_cannot_reuse_the_concurrent_changes_assumption():
    policy = draft().policy
    effect = policy.effects[0]
    policy.data.units.assignment_structure = AssignmentStructure(kind="aggregate_time_series")
    effect.trajectory_support = TrajectorySupport(contemporaneous_changes_claim="analysis_rule")
    policy.steps[0].prerequisite_claims = ["analysis_rule", "outcome_definition"]
    obligations = review_obligations(policy, len(policy.data.bindings))
    checks = ScientificChecks(
        identification="Conditional change at onset.", counterfactual="Continue the prior trend.",
        mean_structure="Linear trend.", inference_support="Repeated periods.",
        numerical_contract="Fixed cutover.",
        scope_resolutions=[ScopeResolution(
            effect_id=effect.id, issue="recurring_variation", resolution="conditional", claim_id="analysis_rule",
            procedure="Use the supplied outcome.", justification="The outcome is assumed seasonally adjusted.",
        )],
    )
    with pytest.raises(PolicyRejected, match="own premise"):
        validate_resolutions(policy, obligations, checks)
    checks.scope_resolutions[0].claim_id = "outcome_definition"
    validate_resolutions(policy, obligations, checks)


@pytest.mark.parametrize("unresolved", [False, True])
def test_coding_can_challenge_once_before_freeze(owner, monkeypatch, unresolved):
    study = make_study(owner)
    seen_reviews = []

    def challenge(reply, payload):
        if isinstance(reply, ImplementationReview):
            seen_reviews.append(payload)
            assert "rows" not in payload and "results" not in payload
            if unresolved or len(seen_reviews) == 1:
                return ImplementationReview.model_validate({
                    "summary": "The eligibility rule remains ambiguous.",
                    "gaps": [{
                        "decision_ids": ["eligibility"], "result_ids": ["primary"],
                        "ambiguity": "Which baseline is used?",
                        "alternatives": "First calendar baseline or first observed record.",
                    }],
                })
        if isinstance(reply, ScientificProposal) and payload.get("implementation_gaps"):
            assert payload["open_decisions"] == ["analysis_rule", "eligibility"]
            reply.policy.data.eligible_records = "Use the first calendar baseline."
        return reply

    run, calls = begin(owner, study, draft(study), monkeypatch, edit=challenge)
    saved = get_design(owner, run)
    assert len(seen_reviews) == 2, saved.get("disposition")
    assert len([1 for schema, _ in calls if schema is ScientificReview]) == 4
    assert [r["draft_sha256"] for r in saved["coding_reviews"]][0] != saved["coding_reviews"][1]["draft_sha256"]
    if unresolved:
        assert saved["policy"] is None and saved["state"] == "disposition"
        assert saved["disposition"]["kind"] == "operational_incomplete"
    else:
        assert saved["policy"]["digest"] == saved["coding_reviews"][1]["draft_sha256"]
        assert saved["policy"]["coding_review"]["review"]["gaps"] == []
        assert saved["policy"]["scientific_policy"]["data"]["eligible_records"] == "Use the first calendar baseline."
