"""Exact private execution binding and aggregate Chat artifact contracts."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field

from backend.analysis_run.coding_contracts import CodingBlocker, CodingState
from backend.analysis_run.contracts import Contract, Fingerprint, RunEvent, UtcTime
from backend.analysis_run.design_contracts import Coverage, DesignPhase, DesignStage
from backend.analysis_run.policy import ResultDimension
from backend.analysis_run.program_contracts import ResultCell

ARTIFACT_KIND: Literal["verified-experiment-result"] = "verified-experiment-result"


class LiveGrant(Contract):
    run_id: UUID
    candidate_id: UUID
    policy_revision: Annotated[int, Field(ge=1)]
    policy_digest: Fingerprint
    selection_sha256: Fingerprint
    plan_sha256: Fingerprint
    dispatch_sha256: Fingerprint
    requirements_sha256: Fingerprint
    runtime_sha256: Fingerprint
    verification_sha256: Fingerprint


class PublishedCheck(Contract):
    id: str
    status: Literal["passed", "adverse", "inconclusive"]
    outcome: str | None
    consequence: str | None


class PublishedResult(Contract):
    id: str
    effect_id: str
    units: str
    inference_meaning: str
    dimensions: list[ResultDimension]
    cells: list[ResultCell]


class WithheldResult(Contract):
    id: str
    effect_id: str
    check_ids: list[str]
    reason: str


class PolicyAggregate(Contract):
    schema_version: Literal[2, 3] = 2
    withheld: list[WithheldResult] = Field(default_factory=list, exclude_if=lambda value: not value)
    source_rows: int
    results: list[PublishedResult]
    checks: list[PublishedCheck]


class LiveCompletion(Contract):
    grant_sha256: Fingerprint
    request_sha256: Fingerprint
    runtime_sha256: Fingerprint
    projection_sha256: Fingerprint
    result_sha256: Fingerprint
    completed_at: UtcTime


class ArtifactLocator(Contract):
    id: UUID
    version: Literal[1]
    kind: Literal["verified-experiment-result"]
    sha256: Fingerprint


class RunArtifactLocator(ArtifactLocator):
    run_id: UUID
    title: str
    published_at: UtcTime


class ArtifactDiscovery(Contract):
    artifacts: list[RunArtifactLocator]
    next_offset: int | None


class VerifiedArtifact(Contract):
    artifact: ArtifactLocator
    result: PolicyAggregate


ExecutionState = Literal[
    "not_authorized", "waiting_for_verification", "queued", "admitted", "accepted",
    "completed", "published", "blocked", "revoked",
]


class ExecutionView(Contract):
    state: ExecutionState
    artifact: ArtifactLocator | None = None
    blocker: CodingBlocker | None = None


class RunTransition(Contract):
    summary: str
    sequence: int
    stage: str
    created_at: UtcTime


class RunProgress(Contract):
    run_id: UUID
    design: DesignStage
    phase: DesignPhase | None
    coverage: Coverage
    coding: CodingState
    attempt: int | None
    execution: ExecutionView
    reason: str | None
    trajectory: list[RunTransition]
    events: list[RunEvent]
    terminal: bool
