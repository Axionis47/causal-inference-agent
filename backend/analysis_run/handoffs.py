"""Analysis-owned scientific seal and exact Coding read."""

from collections.abc import Callable
from datetime import UTC, datetime

from backend.analysis_run.contracts import DESIGN_SCOPES, EvidenceQuery, fingerprint
from backend.analysis_run.design_contracts import (
    Coverage,
    DecisionProposal,
    DecisionRevision,
    DesignCheckpoint,
    DesignDisposition,
    DesignView,
    HistoricalHandoff,
    ImplementationReview,
    MaterialSubject,
    PolicyRecord,
    PolicySnapshot,
    SafeEvidence,
    SavedDecision,
    ScientificChecks,
    ScientificObjection,
    ScientificReview,
)
from backend.analysis_run.design_evidence import Passage, ScopeReader
from backend.analysis_run.design_ports import DesignConflict, DesignRepository
from backend.analysis_run.policy import PolicyRejected, ScientificPolicy, policy_digest
from backend.analysis_run.policy_bindings import (
    anchored_parameters,
    frozen_claim_evidence,
    unique,
)
from backend.analysis_run.policy_support import validate_method_reporting
from backend.analysis_run.policy_validation import validate_policy
from backend.analysis_run.ports import FrozenInputs, RunNotFound, RunRecord


def current_decisions(state: DesignCheckpoint) -> dict[str, SavedDecision]:
    return {decision.id: decision for decision in state.decisions}


def decision_frontier(state: DesignCheckpoint) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((decision.id, decision.revision) for decision in current_decisions(state).values()))


def decision_revisions(state: DesignCheckpoint, updates: list[DecisionProposal]) -> list[SavedDecision]:
    """Prepare revisions without changing the checkpoint until evidence collection completes."""
    current = current_decisions(state)
    revisions = []
    unique((proposal.id for proposal in updates), "Design decision")
    pending = {proposal.id: proposal for proposal in updates}
    revising = bool(state.open_decisions)
    missing = set(state.open_decisions) - pending.keys()
    if missing:
        raise PolicyRejected("Revise or reaffirm these exact reopened decision IDs: " + ", ".join(sorted(missing)) + ".")
    while pending:
        next_id = next((key for key, item in pending.items() if not (set(item.depends_on) & pending.keys())), None)
        if next_id is None:
            raise PolicyRejected("Design decisions have a dependency cycle.")
        proposal = pending.pop(next_id)
        if not set(proposal.depends_on) <= current.keys() or not set(proposal.evidence_keys) <= state.evidence.keys():
            raise PolicyRejected("A Design decision cites an unknown decision or undelivered evidence.")
        dependencies = [DecisionRevision(id=identity, revision=current[identity].revision) for identity in sorted(proposal.depends_on)]
        previous = current.get(next_id)
        if previous and next_id not in state.open_decisions and (
            previous.statement, previous.evidence_keys, previous.depends_on, previous.dependencies
        ) == (proposal.statement, proposal.evidence_keys, proposal.depends_on, dependencies):
            continue
        if previous and revising and next_id not in state.open_decisions:
            raise PolicyRejected("Preserve the exact previously accepted decision outside the reopened dependency scope.")
        revision = SavedDecision(
            **proposal.model_dump(), revision=previous.revision + 1 if previous else 1, dependencies=dependencies,
        )
        current[next_id] = revision
        revisions.append(revision)
    require_current_decisions(current)
    return revisions


def require_current_decisions(current: dict[str, SavedDecision]) -> None:
    for decision in current.values():
        if any(
            dependency.id not in current or current[dependency.id].revision != dependency.revision
            for dependency in decision.dependencies
        ):
            raise PolicyRejected("A Design decision depends on an outdated revision.")


def reopen(
    state: DesignCheckpoint, objection: ScientificObjection, observed_frontier: tuple[tuple[str, int], ...],
) -> bool:
    current = current_decisions(state)
    prior = dict(observed_frontier)
    targets = set(objection.decision_ids)
    evidence = state.evidence.get(objection.evidence_key)
    # A late finding can invalidate a frozen procedure even when its text must
    # stay private. It cannot supply evidence for a new scientific decision.
    if not targets <= current.keys() or evidence is None or (evidence.masked and state.phase != "accepted"):
        raise PolicyRejected("A material objection needs delivered evidence and exact Design decisions.")
    effect_targets = unique(objection.effect_target_ids, "reopened effect target")
    state.objections.append(objection)
    if any(current[identity].revision != prior.get(identity) for identity in targets):
        return False
    reopen_decisions(state, targets, effect_targets)
    return True


def reopen_decisions(state: DesignCheckpoint, targets: set[str], effect_targets: set[str]) -> None:
    current = current_decisions(state)
    reopened = targets | set(state.open_decisions)
    while True:
        descendants = {
            decision.id for decision in current.values() if set(decision.depends_on) & reopened
        } - reopened
        if not descendants:
            break
        reopened.update(descendants)
    state.open_decisions = sorted(reopened)
    state.open_effect_targets = sorted(set(state.open_effect_targets) | effect_targets)
    state.pending_proposal = None
    state.active_policy_revision = None
    state.review_digest = None
    state.scientific_review = None
    state.scientific_challenge = None
    state.phase = "reconsider"


def require_effect_target_scope(
    previous: ScientificPolicy, proposed: ScientificPolicy, open_targets: list[str],
) -> None:
    """Keep causal targets exact while allowing their operations and results to be revised."""
    execution_fields = {"primary_step", "result_ids"}
    before = {effect.id: effect.model_dump(exclude=execution_fields) for effect in previous.effects}
    after = {effect.id: effect.model_dump(exclude=execution_fields) for effect in proposed.effects}
    outside = {identity for identity in before.keys() | after.keys() if before.get(identity) != after.get(identity)}
    if (previous.data.anchored_window, anchored_parameters(previous)) != (proposed.data.anchored_window, anchored_parameters(proposed)):
        outside.update(before.keys() | after.keys())
    outside.difference_update(open_targets)
    if outside:
        raise PolicyRejected("Preserve each effect target outside the reopened scope: " + ", ".join(sorted(outside)) + ".")


def material_subjects(policy: ScientificPolicy) -> list[MaterialSubject]:
    return [
        *(MaterialSubject(kind="effect", id=effect.id) for effect in policy.effects),
        MaterialSubject(kind="cohort", id="data"),
        MaterialSubject(kind="timing", id="time_window"),
        *(MaterialSubject(kind="claim", id=claim.id) for claim in policy.claims),
        *(MaterialSubject(kind="method", id=step.id) for step in policy.steps),
        *(MaterialSubject(kind="check", id=check.id) for check in policy.checks if check.required),
        *(MaterialSubject(kind="result", id=result.id) for result in policy.results),
    ]


def review_obligations(policy: ScientificPolicy, columns: int) -> list[dict[str, str]]:
    assignment = policy.data.units.assignment_structure
    inferential = {result.effect_id for result in policy.results if result.inference is not None}
    issues = []
    for effect in policy.effects:
        if effect.id in inferential:
            issues.append({"effect_id": effect.id, "issue": "dependence"})
        if effect.adjustment_support and len(policy.data.bindings) < columns:
            issues.append({"effect_id": effect.id, "issue": "baseline_selection"})
        if assignment and assignment.kind == "aggregate_time_series":
            issues.append({"effect_id": effect.id, "issue": "recurring_variation"})
    return issues


def validate_resolutions(
    policy: ScientificPolicy, obligations: list[dict[str, str]], checks: ScientificChecks,
) -> None:
    required = {(item["effect_id"], item["issue"]) for item in obligations}
    resolved = {(item.effect_id, item.issue) for item in checks.scope_resolutions}
    if required != resolved or len(resolved) != len(checks.scope_resolutions):
        raise PolicyRejected("Resolve each required_scope_resolutions entry exactly once or raise a material objection.")
    effects = {effect.id: effect for effect in policy.effects}
    steps = {step.id: step for step in policy.steps}
    conditional = {claim.id for claim in policy.claims if claim.basis == "conditional_assumption"}
    for item in checks.scope_resolutions:
        effect = effects[item.effect_id]
        if not all(value.strip() for value in (item.procedure, item.justification)):
            raise PolicyRejected("Give a procedure and its scientific justification.")
        if item.resolution == "conditional":
            if item.claim_id not in conditional.intersection(steps[effect.primary_step].prerequisite_claims):
                raise PolicyRejected("An omission needs an explicit conditional premise of this effect or a material objection.")
            trajectory = effect.trajectory_support
            if item.issue == "recurring_variation" and trajectory and item.claim_id == trajectory.contemporaneous_changes_claim:
                raise PolicyRejected(
                    "Recurring variation needs its own premise, distinct from concurrent changes. "
                    "Object if the procedure and its prerequisites leave this issue open."
                )
        elif item.claim_id is not None and (
            item.claim_id in conditional or item.claim_id not in steps[effect.primary_step].prerequisite_claims
        ):
            raise PolicyRejected("Cite only a prerequisite of this effect. Use conditional for an assumption.")


def validate_material_review(policy: ScientificPolicy, review: ScientificReview, evidence: set[str]) -> None:
    expected = {(item.kind, item.id) for item in material_subjects(policy)}
    reviewed = unique(((item.kind, item.id) for item in review.assessments), "material assessment")
    if review.action != "accept" or reviewed != expected:
        raise PolicyRejected("Acceptance needs one independent material assessment for each exact subject kind and ID.")
    window = policy.data.anchored_window
    if review.needs_anchored_periods != (window is not None):
        raise PolicyRejected("Calendar selection disagrees with the design. Object to the timing decision if it needs revision.")
    if review.needs_anchored_roster != (window is not None and window.roster_period_parameter is not None):
        raise PolicyRejected(
            "A roster period selects members from one designated period. If this requirement conflicts "
            "with the design, raise a material objection with the affected decision and evidence."
        )
    claims = {item.id: item for item in policy.claims}
    supported_claims = frozen_claim_evidence(policy.claims, evidence)
    for item in review.assessments:
        label = f"Material assessment {item.kind}/{item.id}"
        if item.status == "unresolved" or not item.rationale.strip():
            raise PolicyRejected(f"{label} is unresolved and cannot be accepted.")
        if not set(item.evidence_keys) <= evidence:
            raise PolicyRejected(f"{label} must copy evidence handles from allowed_evidence_handles.")
        if unknown := sorted(set(item.claim_ids) - claims.keys()):
            raise PolicyRejected(
                f"{label} cites {', '.join(unknown)} outside the frozen review. Copy exact IDs from review_claim_ids."
            )
        referenced_claims = [claims[identity] for identity in item.claim_ids]
        if item.status == "conditional":
            if not any(claim.basis == "conditional_assumption" for claim in referenced_claims):
                raise PolicyRejected(f"{label} must name an explicit conditional assumption from the policy.")
        elif (
            item.kind not in {"method", "check", "result"}
            and not item.evidence_keys and not set(item.claim_ids) & supported_claims.keys()
        ):
            raise PolicyRejected(
                f"{label} needs exact frozen evidence for its resolved assessment. "
                "Put a relevant offered handle in evidence_keys or a relevant evidence-backed policy claim ID in claim_ids. "
                "When support depends on an explicit assumption, mark it conditional and cite that assumption's claim ID."
            )
    if window is not None:
        timing = next(item for item in review.assessments if item.kind == "timing")
        if window.claim_id not in timing.claim_ids or (
            claims[window.claim_id].basis == "conditional_assumption" and timing.status != "conditional"
        ):
            raise PolicyRejected("The timing assessment must identify the anchoring claim and retain any conditional premise.")


def validate_temporal_evidence(policy: ScientificPolicy, evidence: dict[str, SafeEvidence]) -> None:
    window = policy.data.anchored_window
    if window is None:
        return
    claim = next(item for item in policy.claims if item.id == window.claim_id)
    if claim.basis != "conditional_assumption":
        reviewed = {key for key, item in evidence.items() if not item.masked and item.status == "reviewed"}
        if not frozen_claim_evidence(policy.claims, reviewed).get(claim.id):
            raise PolicyRejected("Trace the timing claim to reviewed evidence or declare its conditional basis.")


def material_review_digest(
    policy: ScientificPolicy, review: ScientificReview, frontier: tuple[tuple[str, int], ...],
) -> str:
    return fingerprint({"policy": policy.model_dump(mode="json"), "review": review.model_dump(mode="json"), "frontier": frontier})


def closure_digest(state: DesignCheckpoint) -> str:
    return fingerprint({
        "frontier": decision_frontier(state),
        "coverage": {key: value.model_dump(mode="json") for key, value in state.coverage.items()},
        "receipts": [receipt.model_dump(mode="json") for receipt in state.receipts],
        **({"input_reviews": state.input_reviews} if state.input_reviews else {}),
        "review": state.review_digest,
        **({"coding_reviews": [r.model_dump(mode="json") for r in state.coding_reviews]} if state.coding_reviews else {}),
        **({"scientific_challenge": state.scientific_challenge.model_dump(mode="json")}
           if state.scientific_challenge is not None else {}),
    })


def validate_selection_rules(policy: ScientificPolicy, review: ImplementationReview) -> None:
    expected = {step.id for step in policy.steps}
    reviewed = unique((rule.step_id for rule in review.selection_rules), "selection rule")
    if reviewed != expected or any(
        rule.kind == "ambiguous" or not rule.procedure.strip() for rule in review.selection_rules
    ):
        raise PolicyRejected("Reconstruct each step selection rule exactly once or identify a gap.")


def require_final_reviews(state: DesignCheckpoint, policy: ScientificPolicy, digest: str, columns: int) -> None:
    if not state.scientific_challenge:
        raise PolicyRejected("The scientific challenge is missing.")
    validate_resolutions(policy, review_obligations(policy, columns), state.scientific_challenge.checks)
    if not state.coding_reviews:
        raise PolicyRejected("The draft needs an implementability review.")
    latest = state.coding_reviews[-1]
    if latest.review.gaps or latest.draft_sha256 != digest:
        raise PolicyRejected("Coding must resolve every gap against this exact draft before freeze.")
    validate_selection_rules(policy, latest.review)


def validate_saved_execution_contract(
    record: PolicyRecord, state: DesignCheckpoint, columns: set[str],
) -> None:
    policy = record.scientific_policy
    review = state.scientific_review
    require_final_reviews(state, policy, record.digest, len(columns))
    if record.coding_review != state.coding_reviews[-1] or record.digest != policy_digest(
        policy, record.snapshot.selection_sha256, decision_frontier(state),
    ):
        raise PolicyRejected("The execution policy does not match its Coding review.")
    frontier = decision_frontier(state)
    if (
        state.phase != "accepted" or record.revision != state.active_policy_revision
        or review is None or not record.material_review or record.material_review != review.assessments
        or state.review_digest != material_review_digest(policy, review, frontier)
        or record.closure_sha256 != closure_digest(state)
    ):
        raise PolicyRejected("New execution requires the current independently reviewed Design seal.")
    evidence = {key for key, item in state.evidence.items() if not item.masked}
    validate_policy(policy, columns, evidence, require_execution_contract=True)
    validate_material_review(policy, review, evidence)
    validate_temporal_evidence(policy, state.evidence)


def snapshot(run: RunRecord) -> PolicySnapshot:
    return PolicySnapshot(
        run_id=run.id,
        selection_sha256=run.selection_sha256,
        question_sha256=run.question_sha256,
        dataset_version_id=run.version_id,
        dataset_sha256=run.dataset_sha256,
        context_revision_id=run.context_revision_id,
        context_sha256=run.context_sha256,
        column_roster_sha256=run.column_roster_sha256,
        authority=run.capability_scope,
    )


class Handoffs:
    def register_material_finding(
        self, store: DesignRepository, run: RunRecord, reader: Callable[[EvidenceQuery], bytes],
        expected_version: int, observed_frontier: tuple[tuple[str, int], ...], finding: ScientificObjection,
    ) -> bool:
        """Persist an exact frozen finding and suspend any affected actionable policy."""
        current = store.checkpoint(run.id)
        if run.capability_scope not in DESIGN_SCOPES or current is None or current[0] != expected_version:
            raise DesignConflict("The frozen finding does not match the current Design checkpoint.")
        version, state = current
        if state.phase == "stopped":
            raise DesignConflict("The Design is already closed with a disposition.")
        if finding.evidence_key not in state.evidence:
            ScopeReader(reader, state).collect(EvidenceQuery(mode="exact", keys=[finding.evidence_key]), "followup")
        frozen = state.phase == "accepted"
        active = reopen(state, finding, observed_frontier)
        if frozen and active:
            state.phase = "stopped"
            state.disposition = DesignDisposition(
                kind="scientific_limitation", evidence_keys=[finding.evidence_key],
                reason="A material finding invalidated the frozen procedure. Start a new analysis.",
            )
        store.save(
            run, version, state,
            "Registered a material finding against the frozen Design." if active
            else "Retained a finding against an earlier decision revision.",
            resume=active,
        )
        return active

    def seal(
        self, store: DesignRepository, run: RunRecord, inputs: FrozenInputs, version: int,
        state: DesignCheckpoint, policy: ScientificPolicy,
    ) -> PolicyRecord:
        if run.capability_scope not in DESIGN_SCOPES:
            raise DesignConflict("This launch authorizes evidence inspection only.")
        saved = store.checkpoint(run.id)
        if saved is None:
            raise DesignConflict("The authorized Design checkpoint is missing.")
        observed_version, observed = saved
        if observed.active_policy_revision is not None:
            historic = store.policy(run.id, observed.active_policy_revision)
            if historic and historic.digest == policy_digest(policy, run.selection_sha256, decision_frontier(state)):
                return historic
        if observed_version != version or observed != state or state.phase != "seal":
            raise DesignConflict("The Design frontier changed before the policy could seal.")
        if run.context_sha256 != inputs.context_sha256 or inputs.column_roster_sha256 != run.column_roster_sha256:
            raise DesignConflict("The accepted policy must pin the exact launch snapshot.")
        if not Passage("question", "question", inputs.question).allowed(state):
            raise PolicyRejected("The frozen question has no input clearance.")
        allowed = {c.column_id for c in inputs.column_roster if Passage.column(c.column_id, c.name).allowed(state)}
        if not {binding.column_id for binding in policy.data.bindings} <= allowed:
            raise PolicyRejected("An analysis binding lacks an admitted column.")
        columns = {column.column_id for column in inputs.column_roster}
        if (
            set(state.coverage) != columns or state.inventory_cursor is not None
            or any(item.disposition == "unresolved" for item in state.coverage.values())
        ):
            raise PolicyRejected("The frozen column roster has unresolved or unreviewed members.")
        if state.open_decisions or state.open_effect_targets or state.pending_inquiry is not None or not state.review_digest:
            raise PolicyRejected("Material objections or the independent review remain open.")
        current = current_decisions(state)
        require_current_decisions(current)
        if not {claim.id for claim in policy.claims} <= current.keys():
            raise PolicyRejected("Every material scientific claim must have a current Design decision.")
        keys = {key for key, item in state.evidence.items() if not item.masked}
        if not set(state.required_evidence_keys) <= keys:
            raise PolicyRejected("A material frozen evidence scope is incomplete or withheld.")
        validate_policy(policy, columns, keys, require_execution_contract=True)
        validate_method_reporting(policy)
        frontier = decision_frontier(state)
        review = state.scientific_review
        if review is None or state.review_digest != material_review_digest(policy, review, frontier):
            raise PolicyRejected("The exact policy and current decisions need a recorded independent material review.")
        validate_material_review(policy, review, keys)
        validate_temporal_evidence(policy, state.evidence)
        digest = policy_digest(policy, run.selection_sha256, frontier)
        require_final_reviews(state, policy, digest, len(columns))
        record = PolicyRecord(
            coding_review=state.coding_reviews[-1],
            revision=max((item.revision for item in store.policies(run.id)), default=0) + 1,
            digest=digest,
            snapshot=snapshot(run),
            scientific_policy=policy,
            decision_frontier=[DecisionRevision(id=key, revision=revision) for key, revision in frontier],
            closure_sha256=closure_digest(state),
            created_at=datetime.now(UTC),
            material_review=review.assessments,
        )
        state.active_policy_revision = record.revision
        state.phase = "accepted"
        store.save(run, version, state, "Sealed the accepted scientific policy.", record)
        return record

    def view(self, store: DesignRepository, run: RunRecord) -> DesignView:
        current = store.checkpoint(run.id)
        if current is None:
            return DesignView(
                state="evidence_only", phase=None, coverage=Coverage(total=run.column_count),
                policy=None, disposition=None, history=[],
            )
        version, state = current
        revision = state.active_policy_revision if state.phase == "accepted" else None
        record = store.policy(run.id, revision) if revision is not None else None
        # Older workers could record a delivery failure after a successful seal.
        disposition = None if record else state.disposition
        return DesignView(
            state="policy_accepted" if record else "disposition" if disposition else "designing" if version else "queued",
            phase=state.phase,
            coverage=Coverage(reviewed=len(state.coverage), total=run.column_count),
            policy=record,
            disposition=disposition,
            history=store.policies(run.id, revision),
            decisions=state.decisions, objections=state.objections, coding_reviews=state.coding_reviews,
            scientific_challenge=state.scientific_challenge,
        )

    def historical(self, store: DesignRepository, run: RunRecord, revision: int) -> HistoricalHandoff:
        policy = store.policy(run.id, revision)
        current = store.checkpoint(run.id)
        if policy is None:
            raise RunNotFound("Experiment Policy revision not found.")
        return HistoricalHandoff(
            policy=policy,
            is_current=bool(current and current[1].phase == "accepted" and current[1].active_policy_revision == revision),
        )

    def read_handoff(
        self, store: DesignRepository, run: RunRecord, *, expected_revision: int, expected_digest: str,
    ) -> PolicyRecord:
        """Read the current policy for a caller holding the authorized Run."""
        if run.capability_scope not in DESIGN_SCOPES:
            raise DesignConflict("This launch does not authorize a Coding handoff.")
        view = self.historical(store, run, expected_revision)
        if not view.is_current or view.policy.digest != expected_digest or view.policy.snapshot != snapshot(run):
            raise DesignConflict("The requested policy does not match the current Coding handoff.")
        if not view.policy.coding_review or view.policy.coding_review.review.gaps or (
            view.policy.coding_review.draft_sha256 != expected_digest
        ):
            raise DesignConflict("This historical procedure requires a new reviewed analysis.")
        return view.policy
