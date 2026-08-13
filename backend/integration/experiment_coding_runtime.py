"""Execute only the fixed synthetic dispatcher in the pinned sandbox."""

import json
import re
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import cast
from uuid import uuid5

from backend.analysis_run import cluster_runtime, coding_plan, coding_verification, coding_wiring
from backend.analysis_run.coding_contracts import (
    CodingCandidate,
    VerificationCheck,
    VerificationProfile,
    VerificationReceipt,
)
from backend.analysis_run.coding_wiring import UnsupportedWiring, assert_wiring
from backend.analysis_run.contracts import canonical_bytes, fingerprint
from backend.analysis_run.design_contracts import CodingEnvironment, CodingHandoff
from backend.execution import runner
from backend.storage import files

_DISPATCHER = Path(__file__).resolve().parents[2] / "docker" / "synthetic_experiment_dispatcher.py"


class CandidateChanged(ValueError):
    """A saved candidate or its binding differs from the verifier's exact reopening."""


class SyntheticCheckFailed(ValueError):
    """A platform-owned fixture did not produce the independently expected result."""


class RuntimeUnavailable(RuntimeError):
    """The fixed synthetic runtime could not complete this delivery."""


def _implementation() -> tuple[bytes, bytes]:
    return _DISPATCHER.read_bytes(), Path(cluster_runtime.__file__).read_bytes()


def dispatch_for(handoff: CodingHandoff, candidate: CodingCandidate) -> dict[str, object]:
    dispatch, cluster = _implementation()
    return {
        **coding_plan.lower(handoff.policy.scientific_policy, candidate.plan, column_names=handoff.column_names),
        "dispatcher_sha256": runner.digest(dispatch),
        "cluster_implementation_sha256": runner.digest(cluster),
    }


def _package_name(raw: str) -> str:
    return re.sub(r"[-_.]+", "-", raw.lower())


def _runtime_hash(environment: CodingEnvironment) -> str:
    try:
        health = runner.ready()
        runtime = health["runtime"]
        installed = {_package_name(item["name"]): item["version"] for item in runtime["packages"]}
        runtime_hash: str = health["runtime_hash"]
        if not runtime["python"].startswith(f"{environment.python}.") or any(
            installed.get(_package_name(name)) != version for name, version in environment.packages.items()
        ):
            raise RuntimeUnavailable("The isolated Coding runtime differs from the fixed Python and package lock.")
    except (KeyError, OSError, TypeError, AttributeError) as error:
        raise RuntimeUnavailable("The isolated Coding runtime did not attest the fixed package lock.") from error
    except RuntimeError as error:
        if isinstance(error, RuntimeUnavailable):
            raise
        raise RuntimeUnavailable("The isolated Coding runtime is unavailable.") from error
    return runtime_hash


@cache
def verification_profile() -> VerificationProfile:
    return VerificationProfile(
        id="fixed-synthetic-v1",
        gate_sha256=fingerprint({
            "policy_verifier": runner.digest(Path(coding_plan.__file__).read_bytes()),
            "fixture_verifier": runner.digest(Path(coding_verification.__file__).read_bytes()),
            "wiring_verifier": runner.digest(Path(coding_wiring.__file__).read_bytes()),
            "verification_adapter": runner.digest(Path(__file__).read_bytes()),
        }),
    )


def verify(handoff: CodingHandoff, candidate: CodingCandidate) -> VerificationReceipt:
    if (
        candidate.id != uuid5(handoff.policy.snapshot.run_id, handoff.policy.digest)
        or handoff.policy.digest != candidate.policy_digest
        or handoff.environment.requirements_sha256 != candidate.requirements_sha256
        or fingerprint(candidate.plan.model_dump(mode="json")) != candidate.plan_sha256
    ):
        raise CandidateChanged("The candidate and exact policy, plan, or fixed lock digests no longer agree.")
    try:
        dispatch = dispatch_for(handoff, candidate)
    except coding_plan.CodingRejected as error:
        raise CandidateChanged(f"The saved candidate no longer matches the exact dispatch: {error}") from error
    if fingerprint(dispatch) != candidate.dispatch_sha256:
        raise CandidateChanged("The candidate's typed dispatch digest no longer matches the trusted implementation.")
    runtime_hash = _runtime_hash(handoff.environment)
    fixture_inputs = coding_verification.fixtures(dispatch)
    request = canonical_bytes({
        "interface_revision": 1, "scope": "synthetic", "dispatch": dispatch,
        "dispatch_sha256": candidate.dispatch_sha256, "fixtures": fixture_inputs,
    })
    source, cluster = _implementation()
    if (
        runner.digest(source) != dispatch["dispatcher_sha256"]
        or runner.digest(cluster) != dispatch["cluster_implementation_sha256"]
    ):
        raise CandidateChanged("The trusted dispatcher changed before the synthetic job could start.")
    try:
        result = runner.run(
            uuid5(candidate.id, f"{candidate.dispatch_sha256}:{runtime_hash}"), source.decode(), b"",
            {"synthetic-request.json": request, "cluster_runtime.py": cluster}, runtime_hash,
        )
        if not result["ok"] or result["runtime_hash"] != runtime_hash:
            raise RuntimeUnavailable("The fixed synthetic runner did not complete the trusted dispatcher.")
        artifact = result["files"]["verification.json"]
        output = json.loads(files().read(artifact["key"], artifact["sha256"]))
        if (
            output["request_sha256"] != runner.digest(request)
            or output["dispatch_sha256"] != candidate.dispatch_sha256
            or set(output["cases"]) != fixture_inputs.keys()
        ):
            raise CandidateChanged("The isolated receipt is not bound to the exact typed dispatch and fixture bytes.")
        checks = coding_verification.assess(dispatch["operation"], output["cases"])
        assert_wiring(handoff.policy.scientific_policy, cast(dict[str, object], dispatch["wiring"]), output)
    except UnsupportedWiring as error:
        raise SyntheticCheckFailed(str(error)) from error
    except RuntimeUnavailable:
        raise
    except CandidateChanged:
        raise
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise RuntimeUnavailable("The isolated verifier did not return an intact synthetic receipt.") from error
    failures = [check.name for check in checks if not check.passed]
    if failures:
        raise SyntheticCheckFailed(f"Synthetic verification failed: {', '.join(failures)}.")
    return VerificationReceipt(
        candidate_id=candidate.id, policy_digest=candidate.policy_digest, plan_sha256=candidate.plan_sha256,
        dispatch_sha256=candidate.dispatch_sha256, requirements_sha256=candidate.requirements_sha256,
        runtime_sha256=runtime_hash, fixture_sha256=fingerprint(fixture_inputs),
        frozen_inputs_sha256=fingerprint(handoff.policy.snapshot.model_dump(mode="json")),
        verifier_sha256=verification_profile().gate_sha256, profile=verification_profile(),
        checks=[
            VerificationCheck(
                name="exact_policy_plan_bindings", passed=True,
                detail="Reopened the accepted policy and checked its revision, digests, steps, inputs, outputs and checks.",
            ),
            VerificationCheck(
                name="fixed_library_lock", passed=True,
                detail="The enforcing sandbox attested Python 3.12 and the exact package versions.",
            ),
            VerificationCheck(
                name="declared_results_and_check_consequences", passed=True,
                detail="Checked each declared result and receipt mapping, and every check's failure, missing and inconclusive consequence.",
            ),
            *checks,
        ],
        verified_at=datetime.now(UTC),
    )
