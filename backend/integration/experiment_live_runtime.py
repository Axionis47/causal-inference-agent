"""Prepare the exact verified cluster dispatch and validate its aggregate receipt."""

import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal
from uuid import UUID

from pydantic import ValidationError

from backend.analysis_run.coding_contracts import CodingCandidate, VerificationReceipt
from backend.analysis_run.coding_wiring import zero_imbalance_rule
from backend.analysis_run.contracts import canonical_bytes, fingerprint
from backend.analysis_run.design_contracts import CodingHandoff, PolicyRecord
from backend.analysis_run.live_contracts import (
    ExactRatio,
    ExactStatistic,
    LiveGrant,
    PolicyAggregate,
    PublishedCheck,
    PublishedResult,
    ResultPopulation,
    VerifiedResult,
)
from backend.analysis_run.live_projection import LiveRejected, Projection
from backend.analysis_run.policy import ScientificPolicy
from backend.analysis_run.program_contracts import ProgramInvalid
from backend.analysis_run.program_inputs import BoundTable
from backend.execution import runner
from backend.integration import experiment_program_candidate, experiment_program_runtime
from backend.integration.experiment_coding_runtime import (
    CandidateChanged,
    _implementation,
    dispatch_for,
)
from backend.integration.experiment_coding_runtime import (
    verification_profile as fixed_verification_profile,
)
from backend.storage import files

PROGRAM_RESULT_NAME = experiment_program_runtime.OUTPUT_NAME
LiteralCheckStatus = Literal["passed", "adverse", "inconclusive"]


@dataclass(frozen=True)
class ProgramDispatch:
    source: str
    driver: str
    policy: ScientificPolicy


Dispatch = dict[str, object] | ProgramDispatch


def exact_dispatch(
    handoff: CodingHandoff, candidate: CodingCandidate, receipt: VerificationReceipt,
) -> Dispatch:
    if (
        candidate.id != receipt.candidate_id
        or candidate.policy_digest != handoff.policy.digest
        or receipt.policy_digest != handoff.policy.digest
        or candidate.plan_sha256 != fingerprint(candidate.plan.model_dump(mode="json"))
        or receipt.plan_sha256 != candidate.plan_sha256
        or receipt.dispatch_sha256 != candidate.dispatch_sha256
        or candidate.requirements_sha256 != handoff.environment.requirements_sha256
        or receipt.requirements_sha256 != candidate.requirements_sha256
        or receipt.frozen_inputs_sha256 != fingerprint(handoff.policy.snapshot.model_dump(mode="json"))
        or not receipt.checks
        or any(not check.passed for check in receipt.checks)
    ):
        raise LiveRejected("verification_mismatch", "The live request differs from the verified candidate or its frozen inputs.")
    profile = (
        experiment_program_runtime.verification_profile()
        if candidate.program_sha256 is not None else fixed_verification_profile()
    )
    if receipt.profile != profile:
        raise LiveRejected(
            "verification_profile_stale",
            "The verification receipt predates or differs from the current independent verification profile.",
        )
    if candidate.program_sha256 is not None:
        try:
            source, driver = experiment_program_candidate.bind(handoff, candidate, require_current_driver=True)
            return ProgramDispatch(source, driver, handoff.policy.scientific_policy)
        except CandidateChanged as error:
            raise LiveRejected("dispatch_changed", str(error)) from error
    dispatch = dispatch_for(handoff, candidate)
    if fingerprint(dispatch) != candidate.dispatch_sha256:
        raise LiveRejected("dispatch_changed", "The installed dispatcher differs from the verified executable bytes.")
    policy = handoff.policy.scientific_policy
    if dispatch["operation"] != "cluster_fisher":
        raise LiveRejected("live_profile_unavailable", "This Coding candidate has no private live dispatcher profile.")
    if not any(
        check.required and check.requirement == "pre_assignment_placebo"
        and zero_imbalance_rule(check)
        for check in policy.checks
    ):
        raise LiveRejected(
            "live_placebo_rule_missing",
            "The private pilot requires a declared zero-imbalance placebo check and its consequence.",
        )
    return dispatch


def submit(
    identity: UUID, grant: LiveGrant, dispatch: Dispatch, projection: Projection | BoundTable,
) -> tuple[runner.PreparedRun, str, str]:
    if isinstance(dispatch, ProgramDispatch) and isinstance(projection, BoundTable):
        code, bundle = experiment_program_runtime.program_bundle(dispatch.policy, dispatch.source, driver=dispatch.driver)
        ticket = runner.prepare(identity, code, projection.csv_bytes, bundle, grant.runtime_sha256, gated=True)
        return ticket, code, ticket.request_hash
    if not isinstance(dispatch, dict) or not isinstance(projection, Projection):
        raise LiveRejected("projection_changed", "A dataset projection was staged for a different runtime interface.")
    source, cluster = _implementation()
    if runner.digest(source) != dispatch["dispatcher_sha256"] or runner.digest(cluster) != dispatch["cluster_implementation_sha256"]:
        raise LiveRejected("dispatch_changed", "The installed executable changed after live admission.")
    request = canonical_bytes({
        "interface_revision": 1,
        "scope": "live_cluster",
        "dispatch": dispatch,
        "dispatch_sha256": grant.dispatch_sha256,
        "projection": projection.fixture,
        "source_rows": projection.source_rows,
    })
    code = source.decode("utf-8")
    ticket = runner.prepare(
        identity, code, b"", {"synthetic-request.json": request, "cluster_runtime.py": cluster},
        grant.runtime_sha256, gated=True,
    )
    return ticket, code, runner.digest(request)


def _ratio(data: Any) -> ExactRatio:
    if not isinstance(data, dict) or set(data) != {"numerator", "denominator"} or any(type(v) is not int for v in data.values()):
        raise ValueError("Invalid exact ratio")
    value = Fraction(data["numerator"], data["denominator"])
    return ExactRatio(numerator=str(value.numerator), denominator=str(value.denominator))


def _statistic(data: Any) -> ExactStatistic:
    effect = _ratio(data["effect"])
    p_value = _ratio(data["p_value"])
    if not 0 <= Fraction(int(p_value.numerator), int(p_value.denominator)) <= 1:
        raise ValueError("Invalid p-value")
    return ExactStatistic(effect=effect, p_value=p_value)


def _published_checks(policy: PolicyRecord, data: Any) -> list[PublishedCheck]:
    if not isinstance(data, dict) or set(data) != {check.id for check in policy.scientific_policy.checks}:
        raise ValueError("Receipt check identities differ from the policy")
    result = []
    for check in policy.scientific_policy.checks:
        observed = data[check.id]
        if set(observed) != {"step", "required", "status", "outcome", "consequence"} or (
            observed["step"] != check.step_id or observed["required"] is not check.required
        ):
            raise ValueError("Receipt check scope differs from the policy")
        state = observed["status"]
        public: LiteralCheckStatus
        if state == "passed":
            if observed["outcome"] not in check.valid_outcomes or observed["consequence"] is not None:
                raise ValueError("Passing check did not report a declared outcome")
            public = "passed"
        elif state == "adverse" and check.kind == "diagnostic" and zero_imbalance_rule(check):
            if (
                observed["outcome"] != "balance_caution" or "balance_caution" not in check.valid_outcomes
                or observed["consequence"] is not None
            ):
                raise ValueError("Adverse diagnostic did not report its declared valid outcome")
            public = "adverse"
        elif state in {"failure", "inconclusive"} and check.kind == "diagnostic":
            expected = check.on_failure if state == "failure" else check.on_inconclusive
            if observed["consequence"] != expected or observed["outcome"] is not None:
                raise ValueError("Diagnostic did not apply the declared consequence")
            public = "adverse" if state == "failure" else "inconclusive"
        else:
            raise ValueError("A mandatory check is absent or did not verify")
        result.append(PublishedCheck(
            id=check.id, status=public, outcome=observed["outcome"], consequence=observed["consequence"],
        ))
    return result


def result_from_receipt(
    receipt: dict[str, Any], policy: PolicyRecord, grant: LiveGrant, projection: Projection | BoundTable,
    request_sha256: str,
) -> VerifiedResult | PolicyAggregate:
    if isinstance(projection, BoundTable):
        return _program_result(receipt, policy.scientific_policy, grant, projection, request_sha256)
    try:
        if receipt["runtime_hash"] != grant.runtime_sha256 or receipt["ok"] is not True:
            raise ValueError("Receipt failed or has a different runtime identity")
        artifact = receipt["files"]["live-result.json"]
        output = json.loads(files().read(artifact["key"], artifact["sha256"]))
        calculated = output["calculation"]
        if grant.roster is None:
            raise ValueError("The historical cluster grant has no bound roster.")
        roster = grant.roster.manifest
        if (
            output["request_sha256"] != request_sha256
            or output["dispatch_sha256"] != grant.dispatch_sha256
            or output["source_rows"] != projection.source_rows
            or calculated["eligible_membership_sha256"] != roster.eligible_membership_sha256
            or calculated["unit_count"] != roster.eligible_rows
        ):
            raise ValueError("Receipt used a different projection or binding")
        primary = _statistic(calculated["primary"])
        placebo = _statistic(calculated["placebo"])
        checks = _published_checks(policy, output["checks"])
        for check, published in zip(policy.scientific_policy.checks, checks, strict=True):
            if zero_imbalance_rule(check) and (
                published.status != ("passed" if placebo.effect.numerator == "0" else "adverse")
            ):
                raise ValueError("Placebo status disagrees with the exact observed imbalance")
        effect = policy.scientific_policy.effects[0]
        return VerifiedResult(
            primary=primary, placebo=placebo, checks=checks, units=effect.scale,
            scope=ResultPopulation(
                source_rows=projection.source_rows, eligible_rows=roster.eligible_rows,
                excluded_rows=projection.source_rows - roster.eligible_rows,
                cluster_count=roster.cluster_count, assigned_count=roster.assigned_count,
            ),
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OSError, ValidationError) as error:
        raise LiveRejected(
            "live_receipt_invalid",
            "The exact live computation did not return all valid verified results and declared checks.",
        ) from error


def _program_result(
    receipt: dict[str, Any], policy: ScientificPolicy, grant: LiveGrant,
    projection: BoundTable, request_sha256: str,
) -> PolicyAggregate:
    if receipt.get("request_hash") != request_sha256:
        raise LiveRejected("live_receipt_invalid", "The runner did not acknowledge the exact application request.")
    try:
        observed = experiment_program_runtime.read_result(
            receipt, grant.runtime_sha256, policy, projection.source_rows,
        )
    except ProgramInvalid as error:
        raise LiveRejected("live_receipt_invalid", str(error)) from error
    if not observed.results:
        findings = []
        for check in policy.checks:
            actual = observed.checks[check.id]
            if check.required and actual.status != "passed":
                label = check.id.replace("_", " ")
                outcome = (actual.outcome or actual.status).replace("_", " ")
                findings.append(f"{label} ({outcome})")
        raise LiveRejected(
            "data_feasibility_failure",
            "Required data checks withheld all estimates. Recorded findings include " + ", ".join(findings) + ".",
        )
    checks = []
    for check in policy.checks:
        actual = observed.checks[check.id]
        if actual.status == "passed":
            checks.append(PublishedCheck(id=check.id, status="passed", outcome=actual.outcome, consequence=None))
        else:
            consequence = {
                "adverse": check.on_failure, "failure": check.on_failure,
                "missing": check.on_missing, "inconclusive": check.on_inconclusive,
            }[actual.status]
            checks.append(PublishedCheck(
                id=check.id, status="adverse" if actual.status in {"adverse", "failure"} else "inconclusive",
                outcome=actual.outcome, consequence=consequence,
            ))
    return PolicyAggregate(
        source_rows=projection.source_rows, checks=checks,
        results=[
            PublishedResult(
                id=spec.id, effect_id=spec.effect_id, units=spec.units, inference_meaning=spec.inference_meaning,
                dimensions=spec.dimensions, cells=observed.results[spec.id],
            )
            for spec in policy.results
        ],
    )
