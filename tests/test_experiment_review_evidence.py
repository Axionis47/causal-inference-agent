"""Repair independent review citations against the exact frozen Design evidence."""

import pytest
from test_analysis_run import RELATION, ROOT, independent, make_study
from test_experiment_handoff import begin, draft, get_design
from test_experiment_scientific_seal import assessment

from backend.analysis_run.design_contracts import ScientificReview
from backend.analysis_run.handoffs import validate_material_review
from backend.analysis_run.policy import PolicyRejected
from backend.config import settings


def test_independent_reviewer_repairs_missing_and_unoffered_evidence_before_seal(owner, monkeypatch):
    study = make_study(owner)
    review_attempts = 0

    def review_response(response, payload):
        nonlocal review_attempts
        if not isinstance(response, ScientificReview) or payload["review_mode"] != "assessment":
            return response
        review_attempts += 1
        effect = next(item for item in response.assessments if item.kind == "effect")
        conditional = next(item for item in response.assessments if item.id == "analysis_rule")
        conditional.status = "conditional"
        conditional.evidence_keys = []
        conditional.claim_ids = ["analysis_rule"]
        effect.evidence_keys = []
        if review_attempts == 1:
            effect.claim_ids = ["analysis_rule"]
        elif review_attempts == 2:
            effect.claim_ids = []
            effect.evidence_keys = ["e999999"]
        else:
            effect.claim_ids = ["eligibility"]
        return response

    run, seen = begin(owner, study, draft(study), monkeypatch, edit=review_response)
    view = get_design(owner, run)
    assert view["state"] == "policy_accepted", view
    original, retry, corrected = [payload for schema, payload in seen if schema is ScientificReview and payload["review_mode"] == "assessment"]
    assert original["policy_revision_digest"] == retry["policy_revision_digest"] == corrected["policy_revision_digest"]
    claims = {claim["claim_id"]: claim["evidence_keys"] for claim in original["review_evidence_claims"]}
    handles = claims["eligibility"]
    assert handles == [
        row["evidence_handle"] for row in original["evidence"] if row["value"] == "Eligibility preceded assignment."
    ]
    assert set(original["review_conditional_claim_ids"]) == {"analysis_rule", "outcome_definition"}
    assert set(claims) == {"eligibility"}
    assert retry["last_rejection"] != corrected["last_rejection"]
    assert corrected["earlier_rejections"] == [retry["last_rejection"]]
    policy = view["policy"]
    effect = next(item for item in policy["material_review"] if item["kind"] == "effect")
    conditional = next(item for item in policy["material_review"] if item["id"] == "analysis_rule")
    assert effect["claim_ids"] == ["eligibility"] and effect["status"] == "resolved"
    assert conditional["claim_ids"] == ["analysis_rule"] and conditional["status"] == "conditional"
    cited_claim = next(claim for claim in policy["scientific_policy"]["claims"] if claim["id"] == "eligibility")
    assert cited_claim["evidence_keys"] == [RELATION]
    assert policy["snapshot"]["context_revision_id"] == str(study.revision)
    with independent(owner) as reopened:
        assert get_design(reopened, run)["policy"] == policy


@pytest.mark.parametrize("invalid_source", ["e999999", "foreign_claim"])
def test_persistent_foreign_review_reference_never_reaches_coding(owner, monkeypatch, invalid_source):
    monkeypatch.setattr(settings(), "experiment_coding_enabled", True)
    study = make_study(owner)

    def foreign_review(response, payload):
        if isinstance(response, ScientificReview) and payload["review_mode"] == "assessment":
            effect = next(item for item in response.assessments if item.kind == "effect")
            if invalid_source == "e999999":
                effect.evidence_keys = [invalid_source]
            else:
                effect.claim_ids = [invalid_source]
        return response

    run, seen = begin(owner, study, draft(study), monkeypatch, edit=foreign_review)
    view = get_design(owner, run)
    assert view["policy"] is None
    assert view["disposition"]["kind"] == "operational_incomplete"
    _, retry = [payload for schema, payload in seen if schema is ScientificReview and payload["review_mode"] == "assessment"]
    assert view["disposition"]["reason"] == retry["last_rejection"]
    assert owner.get(f"{ROOT}/{run['id']}/coding").json()["state"] == "waiting_for_policy"


def test_indirect_citation_requires_every_exact_frozen_record():
    policy = draft().policy
    review = assessment(policy)
    effect = next(item for item in review.assessments if item.kind == "effect")
    effect.evidence_keys = []
    inactive_key = "relationships.outside-the-frozen-review"
    claim = next(item for item in policy.claims if item.id == "eligibility")
    claim.evidence_keys.append(inactive_key)

    with pytest.raises(PolicyRejected):
        validate_material_review(policy, review, {RELATION})
    validate_material_review(policy, review, {RELATION, inactive_key})


def test_proposed_calculation_review_does_not_require_a_new_source_record():
    policy = draft().policy
    review = assessment(policy)
    for item in review.assessments:
        if item.kind in {"method", "check", "result"}:
            item.evidence_keys = []
            item.claim_ids = []
    validate_material_review(policy, review, {RELATION})
    effect = next(item for item in review.assessments if item.kind == "effect")
    effect.evidence_keys = []
    effect.claim_ids = []
    with pytest.raises(PolicyRejected):
        validate_material_review(policy, review, {RELATION})
