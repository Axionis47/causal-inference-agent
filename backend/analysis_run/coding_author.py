"""Author implementation and independent checks against the same frozen policy."""

from collections.abc import Sequence
from textwrap import indent

from backend.analysis_run import coding_instructions as instructions
from backend.analysis_run.coding_inputs import implementation_input, reference_input
from backend.analysis_run.design_contracts import CodingHandoff
from backend.analysis_run.model import RESPONSE_LIMIT_REPAIR, AnalysisModel, AnalysisResponseLimit
from backend.analysis_run.policy import ScientificPolicy
from backend.analysis_run.program_contracts import (
    PROGRAM_LIBRARIES,
    FixtureProgram,
    ProgramInvalid,
    ProgramSubmission,
    ReferenceSubmission,
    validate_source,
)

_FIXTURE_BOUNDARY = "\n\n# Synthetic fixture generator\n"
_ESCALATION = {
    "unexercised": instructions.UNEXERCISED_GATE_REPAIR,
    "blocked": instructions.ALL_CASES_BLOCKED_REPAIR,
    "unchanged": instructions.UNCHANGED_ESTIMATE_REPAIR,
}


def _ask_for_source[T: ProgramSubmission](
    model: AnalysisModel, schema: type[T], instruction: str, payload: dict[str, object],
) -> T:
    try:
        return model.ask(schema, instruction, payload, max_output_tokens=24_576)
    except AnalysisResponseLimit:
        return model.ask(
            schema, instruction, {**payload, "last_rejection": RESPONSE_LIMIT_REPAIR},
            max_output_tokens=32_768,
        )


def _source_text(source: str) -> str:
    """Remove a single presentation wrapper while preserving the code itself."""
    lines = source.strip().splitlines()
    if len(lines) > 2 and lines[0].lower() in {"```", "```py", "```python"} and lines[-1] == "```":
        return "\n".join(lines[1:-1]) + "\n"
    return source


def _allows_source(
    source: str, library_roots: frozenset[str], *, fixtures: bool = False, policy: ScientificPolicy | None = None,
) -> bool:
    try:
        validate_source(source, oracle=True, fixtures=fixtures, library_roots=library_roots, policy=policy)
    except ProgramInvalid:
        return False
    return True


def implement(
    handoff: CodingHandoff, *, model: AnalysisModel, previous_source: str | None = None, finding: str | None = None,
) -> str:
    policy = handoff.policy.scientific_policy
    payload = implementation_input(handoff, previous_source, finding)

    def generate() -> str:
        response = _ask_for_source(
            model, ProgramSubmission, instructions.IMPLEMENTATION, payload,
        )
        return _source_text(response.source)

    findings: list[str] = []
    source = generate()
    for _ in range(2):
        try:
            validate_source(source, policy=policy)
        except ProgramInvalid as error:
            finding_text = str(error)
            if finding_text not in findings:
                findings.append(finding_text)
            payload.update(
                previous_source=source, source_preflight_finding=finding_text,
                earlier_source_preflight_findings=[finding for finding in findings if finding != finding_text],
            )
            source = generate()
        else:
            return source
    validate_source(source, policy=policy)
    return source


def independently_verify(
    handoff: CodingHandoff, findings: Sequence[ProgramInvalid] = (), previous: ReferenceSubmission | None = None,
    *, model: AnalysisModel, library_roots: frozenset[str] = PROGRAM_LIBRARIES,
) -> ReferenceSubmission:
    payload = reference_input(handoff, "\n".join(map(str, reversed(findings))), library_roots)
    policy = handoff.policy.scientific_policy
    previous_reference, marker, previous_fixture = (previous.source if previous else "").partition(_FIXTURE_BOUNDARY)
    if marker and not _allows_source(previous_reference, library_roots):
        previous_reference = ""
    fixture_same_runtime = bool(previous_fixture) and _allows_source(
        "def evaluate_reference(table):\n    return {}\n" + previous_fixture, library_roots, fixtures=True,
    )
    latest = findings[-1] if findings else None
    repair_fixtures_only = False
    if latest:
        focus = _ESCALATION.get(latest.reason)
        if focus and any((prior.reason, prior.subject) == (latest.reason, latest.subject) for prior in findings[:-1]):
            payload["reference_repair_focus"] = focus
        else:
            repair_fixtures_only = focus is not None or latest.reason == "fixtures" or (
                latest.reason == "unapproved_import" and not fixture_same_runtime
            )
    if marker and previous_reference and repair_fixtures_only:
        # The verifier already ran the reference calculation. Change the table
        # needed to qualify the suite without regenerating the formulas.
        reference = previous_reference
    else:
        reference_payload = {**payload, **({"previous_reference": previous_reference} if previous_reference else {})}
        response = _ask_for_source(
            model, ReferenceSubmission, instructions.REFERENCE, reference_payload,
        )
        reference = _source_text(response.source)
        if response.cases is not None or not _allows_source(reference, library_roots, policy=policy):
            return response.model_copy(update={"source": reference})
    fixture_payload = {**payload, "reference_source": reference}
    if fixture_same_runtime:
        fixture_payload["previous_fixture_wrapper"] = previous_fixture
    fixtures = _source_text(_ask_for_source(model, FixtureProgram, instructions.FIXTURES, fixture_payload).source)
    # Lexical scope keeps fixture helpers and imports separate from the exact
    # independent calculation exercised by the enforcement driver.
    wrapped = ("def make_cases():\n    import numpy as np\n    import pandas as pd\n"
               + indent(fixtures, "    ") + "\n    return make_cases()\n")
    return ReferenceSubmission(source=reference + _FIXTURE_BOUNDARY + wrapped)
