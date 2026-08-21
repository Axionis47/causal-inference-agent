"""Release the verified program and validate its aggregate receipt."""

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from backend.analysis_run.coding_contracts import CodingCandidate, VerificationReceipt
from backend.analysis_run.contracts import fingerprint
from backend.analysis_run.design_contracts import CodingHandoff
from backend.analysis_run.live_contracts import (
    LiveGrant,
    PolicyAggregate,
    PublishedCheck,
    PublishedResult,
    WithheldResult,
)
from backend.analysis_run.policy import ScientificPolicy
from backend.analysis_run.program_contracts import ProgramInvalid, withheld_results
from backend.analysis_run.program_inputs import BoundTable, LiveRejected
from backend.execution import runner
from backend.integration import experiment_program_candidate, experiment_program_runtime

PROGRAM_RESULT_NAME = experiment_program_runtime.OUTPUT_NAME


@dataclass(frozen=True)
class ProgramDispatch:
    source: str
    driver: str
    policy: ScientificPolicy


def exact_dispatch(
    handoff: CodingHandoff, candidate: CodingCandidate, receipt: VerificationReceipt,
) -> ProgramDispatch:
    if (
        not receipt.verifies(candidate, handoff.policy)
        or candidate.plan_sha256 != fingerprint(candidate.plan.model_dump(mode="json"))
        or candidate.requirements_sha256 != handoff.environment.requirements_sha256
    ):
        raise LiveRejected("verification_mismatch", "The live request differs from the verified candidate or its frozen inputs.")
    profile = experiment_program_runtime.verification_profile()
    if receipt.profile != profile:
        raise LiveRejected(
            "verification_profile_stale",
            "The verification receipt predates or differs from the current independent verification profile.",
        )
    try:
        source, driver = experiment_program_candidate.bind(handoff, candidate)
    except experiment_program_candidate.CandidateChanged as error:
        raise LiveRejected("dispatch_changed", str(error)) from error
    return ProgramDispatch(source, driver, handoff.policy.scientific_policy)


def submit(
    identity: UUID, grant: LiveGrant, dispatch: ProgramDispatch, projection: BoundTable,
) -> tuple[runner.PreparedRun, str]:
    code, bundle = experiment_program_runtime.program_bundle(dispatch.policy, dispatch.source, driver=dispatch.driver)
    ticket = runner.prepare(identity, code, projection.csv_bytes, bundle, grant.runtime_sha256, gated=True)
    return ticket, code


def result_from_receipt(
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
    withheld = withheld_results(policy, observed.checks)
    purposes = {check.id: check.purpose for check in policy.checks}
    return PolicyAggregate(
        schema_version=3 if withheld else 2,
        withheld=[
            WithheldResult(
                id=spec.id, effect_id=spec.effect_id, check_ids=withheld[spec.id],
                reason="Required checks did not pass. " + " ".join(
                    f"{purposes[key]} ({observed.checks[key].outcome or observed.checks[key].status})"
                    for key in withheld[spec.id]
                ),
            ) for spec in policy.results if spec.id in withheld
        ],
        source_rows=projection.source_rows, checks=checks,
        results=[
            PublishedResult(
                id=spec.id, effect_id=spec.effect_id, units=spec.units, inference_meaning=spec.inference_meaning,
                dimensions=spec.dimensions, cells=observed.results[spec.id],
            )
            for spec in policy.results if spec.id not in withheld
        ],
    )
