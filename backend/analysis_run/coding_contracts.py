"""Typed synthetic Coding plans, candidates, and verification receipts."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field

from backend.analysis_run.contracts import Contract, Fingerprint, UtcTime, fingerprint
from backend.analysis_run.design_contracts import PolicyRecord
from backend.analysis_run.policy import (
    MAX_BOUND_COLUMNS,
    CheckSpec,
    DataBinding,
    Name,
    Parameter,
    ResultSpec,
    StepInput,
    StepOutput,
)


class CodingStep(Contract):
    id: Name
    operation: Name
    inputs: Annotated[list[StepInput], Field(min_length=1, max_length=MAX_BOUND_COLUMNS)]
    outputs: Annotated[list[StepOutput], Field(min_length=1, max_length=16)]
    parameters: Annotated[list[Parameter], Field(max_length=32)]
    depends_on: Annotated[list[Name], Field(max_length=16)]


class CodingPlan(Contract):
    schema_version: Literal[2]
    bindings: Annotated[list[DataBinding], Field(min_length=1, max_length=MAX_BOUND_COLUMNS)]
    steps: Annotated[list[CodingStep], Field(min_length=1, max_length=32)]
    checks: Annotated[list[CheckSpec], Field(max_length=24)]
    results: Annotated[list[ResultSpec], Field(min_length=1, max_length=32)]


class CodingCandidate(Contract):
    id: UUID
    policy_digest: Fingerprint
    plan_sha256: Fingerprint
    dispatch_sha256: Fingerprint
    requirements_sha256: Fingerprint
    plan: CodingPlan
    program_sha256: Fingerprint
    driver_sha256: Fingerprint
    attempt: Annotated[int, Field(ge=1)] = 1


class VerificationCheck(Contract):
    name: str
    passed: bool
    detail: str


class VerificationProfile(Contract):
    id: Name
    gate_sha256: Fingerprint


class VerificationReceipt(Contract):
    candidate_id: UUID
    policy_digest: Fingerprint
    plan_sha256: Fingerprint
    dispatch_sha256: Fingerprint
    requirements_sha256: Fingerprint
    runtime_sha256: Fingerprint
    fixture_sha256: Fingerprint
    frozen_inputs_sha256: Fingerprint
    verifier_sha256: Fingerprint
    profile: VerificationProfile
    checks: list[VerificationCheck]
    verified_at: UtcTime

    def verifies(self, candidate: CodingCandidate, policy: PolicyRecord) -> bool:
        return (
            self.candidate_id == candidate.id
            and self.policy_digest == candidate.policy_digest == policy.digest
            and self.plan_sha256 == candidate.plan_sha256
            and self.dispatch_sha256 == candidate.dispatch_sha256
            and self.requirements_sha256 == candidate.requirements_sha256
            and self.frozen_inputs_sha256 == fingerprint(policy.snapshot.model_dump(mode="json"))
            and bool(self.checks) and all(check.passed for check in self.checks)
        )


class CodingBlocker(Contract):
    code: str
    detail: str


CodingState = Literal["not_enabled", "waiting_for_policy", "queued", "coding", "verifying", "verified", "blocked"]


class CodingView(Contract):
    state: CodingState
    policy_revision: int | None
    policy_digest: Fingerprint | None
    candidate: CodingCandidate | None
    receipt: VerificationReceipt | None
    blocker: CodingBlocker | None
