"""Read the maintained release qualification for the first numerical capability."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.analysis_run.cluster_runtime import (
    ASSIGNMENT_LAW,
    CAPABILITY_ID,
    INTERFACE_REVISION,
    MAX_ALLOCATIONS,
    MAX_DECIMAL_DIGITS,
    MAX_DECIMAL_EXPONENT,
    MAX_REQUEST_BYTES,
    RECEIPT_TYPE,
    SUPPORTED_SHAPES,
    canonical_bytes,
    implementation_sha256,
    sha256,
)

_RECORD = Path(__file__).with_name("qualifications") / "cluster_uniform_fixed_count_v1.json"
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
ImageIdentity = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
Identity = Annotated[str, Field(min_length=1)]


class CapabilityUnqualified(ValueError):
    """The release bundle has no usable qualification for the requested operation."""


class CapabilityMismatch(ValueError):
    """The installed implementation or runtime differs from the qualified content."""


class _QualificationModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _RuntimeContent(_QualificationModel):
    identity_revision: Literal[1]
    python: Identity
    implementation: Identity
    platform: Identity
    architecture: Identity
    interpreter_sha256: Digest
    stdlib_sha256: Digest
    platform_stdlib_sha256: Digest | None
    python_library_sha256: Digest | None


class _Attestation(_QualificationModel):
    capability_id: Literal["cluster.uniform_fixed_count"]
    interface_revision: Literal[1]
    operation_sha256: Digest
    runtime_sha256: Digest
    runtime: _RuntimeContent


class _ProofCheck(_QualificationModel):
    case_id: Identity
    shape: tuple[int, int] | None = None
    input_sha256: Digest
    output_sha256: Digest
    expected: dict[str, object]
    actual: dict[str, object]


class _Evidence(_QualificationModel):
    fixture_suite_sha256: Digest
    verifier_sha256: Digest
    runtime_image_id: ImageIdentity
    checks: tuple[_ProofCheck, ...]


class _Profile(_QualificationModel):
    assignment_law: Identity
    supported_shapes: tuple[tuple[int, int], ...]
    max_allocations: int
    max_request_bytes: int
    max_decimal_digits: int
    max_decimal_exponent: int
    input_semantics: Annotated[tuple[Identity, ...], Field(min_length=1)]
    required_checks: tuple[Identity, ...]
    receipt_types: tuple[Identity, ...]


class _Qualification(_QualificationModel):
    record_revision: Literal[1]
    reviewed_by: Identity
    manifest: _Attestation
    profile: _Profile
    evidence: _Evidence


@dataclass(frozen=True, slots=True)
class QualifiedCapability:
    capability_id: str
    interface_revision: int
    qualification_revision: int
    qualification_sha256: str
    reviewed_by: str
    operation_sha256: str
    runtime_sha256: str
    runtime_image_id: str
    fixture_suite_sha256: str
    verifier_sha256: str
    proof_checks: tuple[str, ...]
    assignment_law: str
    supported_shapes: tuple[tuple[int, int], ...]
    max_allocations: int
    max_request_bytes: int
    max_decimal_digits: int
    max_decimal_exponent: int
    input_semantics: tuple[str, ...]
    required_checks: tuple[str, ...]
    receipt_types: tuple[str, ...]


def _read_qualification() -> tuple[_Qualification, str]:
    try:
        raw = _RECORD.read_bytes()
        approved_digest = _RECORD.with_suffix(".sha256").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as error:
        raise CapabilityUnqualified("The maintainer's cluster qualification is unavailable.") from error
    fingerprint = sha256(raw)
    if fingerprint != approved_digest:
        raise CapabilityUnqualified("The cluster qualification differs from the approved record.")
    try:
        record = _Qualification.model_validate_json(raw)
        checks = record.evidence.checks
        shapes = [check.shape for check in checks if check.shape is not None]
        complete = len(shapes) == len(SUPPORTED_SHAPES) and set(shapes) == set(SUPPORTED_SHAPES)
        valid_results = all(check.expected and canonical_bytes(check.expected) == canonical_bytes(check.actual) for check in checks)
    except (ValidationError, ValueError) as error:
        raise CapabilityUnqualified("The approved qualification record is invalid.") from error
    if not complete or len({check.case_id for check in checks}) != len(checks) or not valid_results:
        raise CapabilityUnqualified("The qualification lacks complete independent passing proof.")
    if sha256(canonical_bytes(record.manifest.runtime.model_dump())) != record.manifest.runtime_sha256:
        raise CapabilityUnqualified("The approved runtime attestation is internally inconsistent.")
    profile = record.profile
    if (
        profile.assignment_law != ASSIGNMENT_LAW
        or profile.supported_shapes != SUPPORTED_SHAPES
        or profile.max_allocations != MAX_ALLOCATIONS
        or profile.max_request_bytes != MAX_REQUEST_BYTES
        or profile.max_decimal_digits != MAX_DECIMAL_DIGITS
        or profile.max_decimal_exponent != MAX_DECIMAL_EXPONENT
        or profile.required_checks != ("pre_assignment_placebo",)
        or profile.receipt_types != (RECEIPT_TYPE,)
    ):
        raise CapabilityUnqualified("The approved profile differs from the fixed operation interface.")
    return record, fingerprint


def qualified_cluster(observed_runtime: object, *, observed_image_id: str) -> QualifiedCapability:
    """Resolve the bundled qualification against the observed runner and image."""
    record, fingerprint = _read_qualification()
    try:
        observed = _Attestation.model_validate(observed_runtime)
    except ValidationError as error:
        raise CapabilityMismatch("The cluster runtime attestation is invalid.") from error
    if (
        observed != record.manifest
        or observed_image_id != record.evidence.runtime_image_id
        or implementation_sha256() != record.manifest.operation_sha256
    ):
        raise CapabilityMismatch("The installed cluster operation, runtime or image differs from the approved content.")
    return QualifiedCapability(
        capability_id=CAPABILITY_ID,
        interface_revision=INTERFACE_REVISION,
        qualification_revision=record.record_revision,
        qualification_sha256=fingerprint,
        reviewed_by=record.reviewed_by,
        operation_sha256=record.manifest.operation_sha256,
        runtime_sha256=record.manifest.runtime_sha256,
        runtime_image_id=record.evidence.runtime_image_id,
        fixture_suite_sha256=record.evidence.fixture_suite_sha256,
        verifier_sha256=record.evidence.verifier_sha256,
        proof_checks=tuple(check.case_id for check in record.evidence.checks),
        assignment_law=record.profile.assignment_law,
        supported_shapes=record.profile.supported_shapes,
        max_allocations=record.profile.max_allocations,
        max_request_bytes=record.profile.max_request_bytes,
        max_decimal_digits=record.profile.max_decimal_digits,
        max_decimal_exponent=record.profile.max_decimal_exponent,
        input_semantics=record.profile.input_semantics,
        required_checks=record.profile.required_checks,
        receipt_types=record.profile.receipt_types,
    )
