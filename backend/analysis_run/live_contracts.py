"""Exact private execution binding and aggregate Chat artifact contracts."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, StrictInt

from backend.analysis_run.coding_contracts import CodingBlocker
from backend.analysis_run.contracts import Contract, Fingerprint, UtcTime
from backend.analysis_run.policy import ResultDimension
from backend.analysis_run.program_contracts import ResultCell

ARTIFACT_KIND: Literal["verified-experiment-result"] = "verified-experiment-result"
ROSTER_TITLE = "Pinned eligible roster manifest"


class RosterManifest(Contract):
    schema_version: Literal[1]
    eligible_membership_sha256: Fingerprint
    eligible_rows: Annotated[StrictInt, Field(ge=4)]
    cluster_count: Literal[4]
    assigned_count: Literal[2]


class RosterBinding(Contract):
    source_id: UUID
    source_sha256: Fingerprint
    manifest: RosterManifest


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
    roster: RosterBinding | None = None


class ExactRatio(Contract):
    numerator: Annotated[str, Field(pattern=r"^(?:0|-?[1-9][0-9]*)$", max_length=4096)]
    denominator: Annotated[str, Field(pattern=r"^[1-9][0-9]*$", max_length=4096)]


class ExactStatistic(Contract):
    effect: ExactRatio
    p_value: ExactRatio


class ResultPopulation(Contract):
    source_rows: Annotated[int, Field(ge=4)]
    eligible_rows: Annotated[int, Field(ge=4)]
    excluded_rows: Annotated[int, Field(ge=0)]
    cluster_count: Literal[4]
    assigned_count: Literal[2]


class PublishedCheck(Contract):
    id: str
    status: Literal["passed", "adverse", "inconclusive"]
    outcome: str | None
    consequence: str | None


class VerifiedResult(Contract):
    primary: ExactStatistic
    placebo: ExactStatistic
    checks: list[PublishedCheck]
    scope: ResultPopulation
    units: str


class PublishedResult(Contract):
    id: str
    effect_id: str
    units: str
    inference_meaning: str
    dimensions: list[ResultDimension]
    cells: list[ResultCell]


class PolicyAggregate(Contract):
    schema_version: Literal[2] = 2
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


class ArtifactDiscovery(Contract):
    artifacts: list[RunArtifactLocator]
    next_offset: int | None


class VerifiedArtifact(Contract):
    artifact: ArtifactLocator
    result: VerifiedResult | PolicyAggregate


ExecutionState = Literal[
    "not_authorized", "waiting_for_verification", "queued", "admitted", "accepted",
    "completed", "published", "blocked", "revoked",
]


class ExecutionView(Contract):
    state: ExecutionState
    artifact: ArtifactLocator | None = None
    blocker: CodingBlocker | None = None
