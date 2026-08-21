"""Bind generated source and independent synthetic evidence to an immutable Coding attempt."""

import re
from datetime import UTC, datetime
from uuid import UUID, uuid5

from backend.analysis_run import coding_author
from backend.analysis_run.coding_contracts import (
    CodingCandidate,
    CodingPlan,
    CodingStep,
    VerificationCheck,
    VerificationReceipt,
)
from backend.analysis_run.contracts import canonical_bytes, fingerprint
from backend.analysis_run.design_contracts import CodingEnvironment, CodingHandoff
from backend.analysis_run.model import AnalysisModel
from backend.analysis_run.program_contracts import (
    PROGRAM_LIBRARIES,
    ProgramInvalid,
    ProgramResult,
    ReferenceSubmission,
    validate_source,
)
from backend.analysis_run.program_inputs import BoundTable
from backend.execution import runner
from backend.integration import experiment_program_runtime
from backend.storage import files

_NUMERICAL_PRIMITIVES = PROGRAM_LIBRARIES - {"formulaic", "patsy", "sklearn", "statsmodels"}

MAX_IMPLEMENTATIONS = 3


class CandidateChanged(ValueError):
    """A saved candidate or its binding differs from the verifier's exact reopening."""


class RuntimeUnavailable(RuntimeError):
    """The isolated runtime could not complete this delivery."""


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


class VerifierUnavailable(ValueError):
    """The independent reference could not qualify a synthetic test suite."""


def make_plan(handoff: CodingHandoff) -> CodingPlan:
    policy = handoff.policy.scientific_policy
    return CodingPlan(
        schema_version=2, bindings=policy.data.bindings, checks=policy.checks, results=policy.results,
        steps=[
            CodingStep(
                id=step.id, operation=step.method.id, inputs=step.inputs, outputs=step.outputs,
                parameters=step.method.parameters, depends_on=step.depends_on,
            )
            for step in policy.steps
        ],
    )


def _source_key(candidate: CodingCandidate) -> str:
    return f"experiment-programs/{candidate.id}/implementation.py"


def read_source(candidate: CodingCandidate) -> str:
    try:
        return files().read(_source_key(candidate), candidate.program_sha256).decode()
    except (OSError, UnicodeError) as error:
        raise CandidateChanged("The original implementation failed its saved digest or could not be read.") from error


def read_driver(candidate: CodingCandidate) -> str:
    try:
        return files().read(f"experiment-programs/{candidate.id}/driver.py", candidate.driver_sha256).decode()
    except (OSError, UnicodeError) as error:
        raise CandidateChanged("The original execution driver failed its saved digest or could not be read.") from error


def _identity(handoff: CodingHandoff, program_sha256: str, driver_sha256: str) -> UUID:
    return uuid5(handoff.policy.snapshot.run_id, f"{handoff.policy.digest}:{program_sha256}:{driver_sha256}")


def author(
    handoff: CodingHandoff, *, model: AnalysisModel, previous: CodingCandidate | None = None, finding: str | None = None,
) -> CodingCandidate:
    plan = make_plan(handoff)
    plan_sha256 = fingerprint(plan.model_dump(mode="json"))
    prior = read_source(previous) if previous else None
    source = coding_author.implement(handoff, model=model, previous_source=prior, finding=finding)
    code = source.encode()
    program_sha256 = runner.digest(code)
    driver = read_driver(previous) if previous is not None else experiment_program_runtime.driver_source()
    driver_sha256 = runner.digest(driver.encode())
    if previous and previous.program_sha256 == program_sha256:
        raise ProgramInvalid("Coding resubmitted identical source after an independent test failed.")
    candidate = CodingCandidate(
        id=_identity(handoff, program_sha256, driver_sha256),
        policy_digest=handoff.policy.digest, plan=plan, plan_sha256=plan_sha256,
        dispatch_sha256=experiment_program_runtime.dispatch_digest(program_sha256, plan_sha256, driver_sha256),
        requirements_sha256=handoff.environment.requirements_sha256, program_sha256=program_sha256,
        driver_sha256=driver_sha256, attempt=previous.attempt + 1 if previous else 1,
    )
    files().put(_source_key(candidate), code)
    files().put(f"experiment-programs/{candidate.id}/driver.py", driver.encode())
    return candidate


def bind(
    handoff: CodingHandoff, candidate: CodingCandidate,
) -> tuple[str, str]:
    plan_sha256 = fingerprint(make_plan(handoff).model_dump(mode="json"))
    source = read_source(candidate)
    driver = read_driver(candidate)
    if (
        candidate.policy_digest != handoff.policy.digest
        or candidate.requirements_sha256 != handoff.environment.requirements_sha256
        or candidate.plan_sha256 != plan_sha256
        or fingerprint(candidate.plan.model_dump(mode="json")) != plan_sha256
        or candidate.dispatch_sha256 != experiment_program_runtime.dispatch_digest(
            candidate.program_sha256, plan_sha256, runner.digest(driver.encode()),
        )
        or candidate.id != _identity(handoff, candidate.program_sha256, candidate.driver_sha256)
    ):
        raise CandidateChanged("The implementation, typed plan, driver, or fixed library lock changed.")
    if driver != experiment_program_runtime.driver_source():
        raise CandidateChanged("The saved execution driver differs from the current independent verification profile.")
    return source, driver


def _qualified_reference(
    handoff: CodingHandoff, suite_id: UUID, runtime_sha256: str, driver: str, *, model: AnalysisModel,
) -> tuple[str, dict[str, BoundTable], dict[str, ProgramResult]]:
    scope = f"experiment-programs/{suite_id}"
    policy = handoff.policy.scientific_policy
    accepted = files().path(f"{scope}/oracle.json")
    if accepted.exists():
        submission = ReferenceSubmission.model_validate_json(accepted.read_bytes())
        return submission.source, *experiment_program_runtime.oracle_suite(
            suite_id, policy, submission.source, runtime_sha256, driver=driver, cases=submission.cases,
        )
    findings: list[ProgramInvalid] = []
    roots = PROGRAM_LIBRARIES
    previous = None
    for attempt in range(1, 4):
        key = f"{scope}/reference-{attempt}.json"
        path = files().path(key)
        submission = (
            ReferenceSubmission.model_validate_json(path.read_bytes()) if path.exists()
            else coding_author.independently_verify(handoff, findings, previous, model=model, library_roots=roots)
        )
        serialized = canonical_bytes(submission.model_dump(mode="json"))
        files().put(key, serialized)
        try:
            validate_source(submission.source, oracle=True, library_roots=roots, policy=policy)
            tables, expected = experiment_program_runtime.oracle_suite(
                suite_id, policy, submission.source, runtime_sha256, driver=driver, cases=submission.cases,
            )
        except ProgramInvalid as error:
            if error.reason == "runtime_import":
                roots = _NUMERICAL_PRIMITIVES
            findings.append(error)
            previous = submission
        else:
            files().put(f"{scope}/oracle.json", serialized)
            return submission.source, tables, expected
    raise VerifierUnavailable(f"The independent reference could not produce a qualifying synthetic suite. {findings[-1]}")


def verify(handoff: CodingHandoff, candidate: CodingCandidate, *, model: AnalysisModel) -> VerificationReceipt:
    source, driver = bind(handoff, candidate)
    runtime_sha256 = _runtime_hash(handoff.environment)
    policy = handoff.policy.scientific_policy
    run_id = handoff.policy.snapshot.run_id
    profile = experiment_program_runtime.verification_profile()
    suite_id = uuid5(run_id, f"independent-oracle:{handoff.policy.digest}:{profile.id}:{profile.gate_sha256}")
    try:
        oracle, tables, expected = _qualified_reference(handoff, suite_id, runtime_sha256, driver, model=model)
    except ProgramInvalid as error:
        raise VerifierUnavailable(str(error)) from error
    except (OSError, RuntimeError) as error:
        raise RuntimeUnavailable("The enforcing sandbox could not run the synthetic reference.") from error
    checks = [
        VerificationCheck(name="exact_policy_plan_bindings", passed=True, detail="Reopened the sealed policy and fixed implementation bytes."),
        VerificationCheck(name="fixed_library_lock", passed=True, detail="The isolated runtime attested the fixed package lock."),
    ]
    for case, table in tables.items():
        try:
            actual = experiment_program_runtime.run_program(
                uuid5(candidate.id, f"{candidate.dispatch_sha256}:{runtime_sha256}:{table.sha256}"),
                policy, source, table, runtime_sha256, driver=driver,
            )
        except ProgramInvalid as error:
            raise ProgramInvalid(f"Independent case {case}: {error}") from error
        except (OSError, RuntimeError) as error:
            raise RuntimeUnavailable("The enforcing sandbox could not run the synthetic candidate.") from error
        experiment_program_runtime.check_program(expected[case], actual, case)
        checks.append(VerificationCheck(
            name=f"independent_case.{case}", passed=True,
            detail="Aggregate values and declared check outcomes agree with the independent reference.",
        ))
    return VerificationReceipt(
        candidate_id=candidate.id, policy_digest=candidate.policy_digest, plan_sha256=candidate.plan_sha256,
        dispatch_sha256=candidate.dispatch_sha256, requirements_sha256=candidate.requirements_sha256,
        runtime_sha256=runtime_sha256, fixture_sha256=experiment_program_runtime.fixture_digest(tables, expected),
        frozen_inputs_sha256=fingerprint(handoff.policy.snapshot.model_dump(mode="json")),
        verifier_sha256=fingerprint({
            "oracle": runner.digest(oracle.encode()),
            "profile": profile.model_dump(mode="json"),
        }),
        profile=profile, checks=checks, verified_at=datetime.now(UTC),
    )
