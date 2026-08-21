"""Binding and isolated execution for generated implementations and independent oracles."""

import csv
import io
import json
import math
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

from pydantic import TypeAdapter, ValidationError

from backend.analysis_run.coding_contracts import VerificationProfile
from backend.analysis_run.contracts import canonical_bytes, fingerprint
from backend.analysis_run.policy import MONTH_LABEL, Name, ScientificPolicy
from backend.analysis_run.policy_bindings import anchored_parameters, expand_anchored_labels
from backend.analysis_run.program_contracts import (
    FixtureCase,
    ProgramInvalid,
    ProgramResult,
    blocks_estimation,
    calendar_labels,
    feasibility_checks,
    validate_result,
    validate_source,
)
from backend.analysis_run.program_inputs import BoundTable
from backend.execution import runner
from backend.storage import files

_DRIVER = Path(__file__).resolve().parents[2] / "docker" / "experiment_program.py"
OUTPUT_NAME = "program-result.json"
_FIXTURES = TypeAdapter(dict[Name, list[dict[Name, str | int | float | bool | None]]])


@cache
def verification_profile() -> VerificationProfile:
    from backend.analysis_run import (
        coding_author,
        coding_inputs,
        coding_instructions,
        model,
        policy_bindings,
        program_contracts,
    )

    adapter = Path(__file__)
    components = (
        adapter,
        adapter.with_name("experiment_program_candidate.py"),
        Path(coding_author.__file__),
        Path(coding_inputs.__file__),
        Path(coding_instructions.__file__),
        Path(model.__file__),
        Path(policy_bindings.__file__),
        Path(program_contracts.__file__),
        _DRIVER,
    )
    return VerificationProfile(
        id="independent-policy-v2",
        gate_sha256=fingerprint({path.name: runner.digest(path.read_bytes()) for path in components}),
    )


def driver_source() -> str:
    return _DRIVER.read_text()


def dispatch_digest(program_sha256: str, plan_sha256: str, driver_sha256: str) -> str:
    return fingerprint({
        "driver_sha256": driver_sha256,
        "program_sha256": program_sha256,
        "plan_sha256": plan_sha256,
        "interface": "policy-steps-1",
    })


def program_bundle(
    policy: ScientificPolicy, source: str, *, mode: str = "run", driver: str | None = None,
) -> tuple[str, dict[str, bytes]]:
    validate_source(source, oracle=mode in {"fixtures", "reference"}, fixtures=mode == "fixtures")
    runtime_policy = policy.model_dump(mode="json")
    anchor = anchored_parameters(policy)
    if anchor is not None and anchor[0].kind == "month_span":
        runtime_policy["data"]["anchored_window"]["resolved_period_labels"] = expand_anchored_labels(anchor[0])
    request = {"mode": mode, "policy": runtime_policy}
    return driver if driver is not None else driver_source(), {"request.json": canonical_bytes(request), "program.py": source.encode()}


def _read_result(receipt: dict[str, Any], runtime_sha256: str, *, synthetic: bool) -> object:
    if receipt.get("runtime_hash") != runtime_sha256:
        raise ProgramInvalid("The enforcing runtime differs from the admitted runtime.")
    if receipt.get("ok") is not True:
        raise ProgramInvalid("The isolated program did not complete. Review its step inputs, required outputs, and feasibility handling.")
    try:
        artifact = receipt["files"][OUTPUT_NAME]
        raw = json.loads(files().read(artifact["key"], artifact["sha256"]))
    except (KeyError, TypeError, OSError) as error:
        raise ProgramInvalid("The program did not return an intact aggregate receipt.") from error
    if synthetic and isinstance(raw, dict) and isinstance(raw.get("contract_failure"), str):
        raise ProgramInvalid(raw["contract_failure"][:800], "runtime_import" if raw.get("import_unavailable") is True else "invalid")
    return raw


def read_result(
    receipt: dict[str, Any], runtime_sha256: str, policy: ScientificPolicy, source_rows: int, *, synthetic: bool = False,
) -> ProgramResult:
    try:
        output = ProgramResult.model_validate(_read_result(receipt, runtime_sha256, synthetic=synthetic))
    except (ValidationError, json.JSONDecodeError) as error:
        if synthetic and isinstance(error, ValidationError):
            result_ids = {spec.id for spec in policy.results}
            for issue in error.errors(include_input=False, include_url=False):
                match issue["loc"]:
                    case ("results", str(result_id)) if result_id in result_ids and issue["type"] == "list_type":
                        raise ProgramInvalid(
                            f"Result {result_id} must be a list of cells with index and metrics fields. "
                            "A scalar result uses one cell with an empty index."
                        ) from error
        raise ProgramInvalid("Return only the declared indexed numeric results and check decisions.") from error
    validate_result(policy, output, source_rows)
    return output


def _fixture_table(rows: Sequence[Mapping[str, object]], bindings: list[str]) -> BoundTable:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=bindings)
    writer.writeheader()
    for row in rows:
        if row.keys() != dict.fromkeys(bindings).keys():
            raise ProgramInvalid(f"Every synthetic row must contain exactly these keys: {', '.join(bindings)}.")
        writer.writerow(row)
    return BoundTable(stream.getvalue().encode(), len(rows))


def _check_fixture_set(policy: ScientificPolicy, cases: dict[str, BoundTable]) -> dict[str, BoundTable]:
    required = len(feasibility_checks(policy))
    if not 2 <= len(cases) <= 4 + required:
        raise ProgramInvalid("Supply two ordinary cases, one case per required feasibility check, and at most two other cases.")
    if any(not 1 <= table.source_rows <= 4096 for table in cases.values()) or sum(
        table.source_rows for table in cases.values()
    ) * len(policy.data.bindings) > 262_144:
        raise ProgramInvalid("Keep each generated table within 1 to 4096 rows and the suite within 262144 cells.")
    previous: dict[str, str] = {}
    for name, table in cases.items():
        if prior := previous.get(table.sha256):
            raise ProgramInvalid(f"Synthetic cases {prior} and {name} have identical data. Supply distinct tables.", "fixtures")
        previous[table.sha256] = name
    return cases


def materialize_fixtures(policy: ScientificPolicy, cases: list[FixtureCase]) -> dict[str, BoundTable]:
    bindings = [binding.id for binding in policy.data.bindings]
    tables: dict[str, BoundTable] = {}
    for case in cases:
        if case.id in tables:
            raise ProgramInvalid(f"Synthetic case ID {case.id} is repeated.")
        if any(len(row) != len(bindings) for row in case.rows):
            raise ProgramInvalid(f"Synthetic case {case.id} needs {len(bindings)} values per row in fixture_columns order.")
        rows = [dict(zip(bindings, row, strict=True)) for row in case.rows]
        tables[case.id] = _fixture_table(rows, bindings)
    return _check_fixture_set(policy, tables)


def run_fixtures(
    identity: UUID, policy: ScientificPolicy, oracle: str, runtime_sha256: str, *, driver: str | None = None,
) -> dict[str, BoundTable]:
    driver, bundle = program_bundle(policy, oracle, mode="fixtures", driver=driver)
    receipt = runner.run(identity, driver, b"", bundle, runtime_sha256)
    bindings = [binding.id for binding in policy.data.bindings]
    try:
        declared = _FIXTURES.validate_python(_read_result(receipt, runtime_sha256, synthetic=True))
    except (ValidationError, json.JSONDecodeError) as error:
        raise ProgramInvalid(
            "Return named synthetic tables keyed by lowercase case ID. "
            f"Each row must use exactly these keys: {', '.join(bindings)}."
        ) from error
    return _check_fixture_set(policy, {name: _fixture_table(rows, bindings) for name, rows in declared.items()})


def run_program(
    identity: UUID, policy: ScientificPolicy, source: str, table: BoundTable, runtime_sha256: str,
    *, driver: str | None = None, reference: bool = False,
) -> ProgramResult:
    driver, bundle = program_bundle(policy, source, driver=driver, mode="reference" if reference else "run")
    receipt = runner.run(identity, driver, table.csv_bytes, bundle, runtime_sha256)
    return read_result(receipt, runtime_sha256, policy, table.source_rows, synthetic=True)


def _index_metrics(value: ProgramResult) -> dict[tuple[str, tuple[str, ...], str], float]:
    return {
        (result_id, tuple(cell.index), name): number
        for result_id, cells in value.results.items() for cell in cells for name, number in cell.metrics.items()
    }


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-9)


def require_expected_suite(policy: ScientificPolicy, expected: dict[str, ProgramResult]) -> None:
    wald_results = {spec.id for spec in policy.results if spec.inference and spec.inference.wald}
    # At this numerical resolution a nearly perfect synthetic fit tests roundoff
    # in the residual variance rather than the declared Wald calculation.
    statistic_limit = 1 / math.sqrt(math.ulp(1.0))
    for case, record in expected.items():
        for result_id in wald_results & record.results.keys():
            if any(abs(cell.metrics.get("statistic", 0.0)) > statistic_limit for cell in record.results[result_id]):
                raise ProgramInvalid(
                    f"Synthetic cases include an unresolved residual variance in {case}, result {result_id}. "
                    "Add fixed-seed observation noise outside the fitted design basis while keeping the same "
                    "effect, eligible population, and scientific check outcomes.", "fixtures",
                )
    estimable = [_index_metrics(result) for result in expected.values() if len(result.results) == len(policy.results)]
    if not estimable:
        blocking = {check.id: check for check in feasibility_checks(policy)}
        reasons = [
            f"{case_id}: " + ", ".join(
                f"{identity}={check.status}" for identity, check in receipt.checks.items()
                if identity in blocking and blocks_estimation(blocking[identity], check.status)
            )
            for case_id, receipt in expected.items()
        ]
        raise ProgramInvalid("The independent suite needs two distinct, estimable aggregate answers. "
                             "Blocked cases: " + "; ".join(reasons)[:700], "blocked")
    baseline = estimable[0]
    primary_outputs = {output.id for step in policy.steps if step.purpose == "primary" for output in step.outputs}
    primary_results = {result.id for result in policy.results if result.output_id in primary_outputs}
    targets = [key for key in baseline if key[0] in primary_results and key[2] in {"estimate", "value"}]
    if not targets:
        targets = list(baseline)
    if not any(
        key in metrics and not _close(baseline[key], metrics[key])
        for metrics in estimable[1:] for key in targets
    ):
        raise ProgramInvalid("The independent suite needs two estimable answers with different primary values.", "unchanged")
    if any(check.partial_release for check in policy.checks):
        for identity in primary_results:
            if not any(
                key[0] == identity and key in metrics and not _close(baseline[key], metrics[key])
                for metrics in estimable[1:] for key in targets
            ):
                raise ProgramInvalid(f"Vary the independent primary contrast for {identity}.", "unchanged")
    for check in feasibility_checks(policy):
        if not any(
            (len(record.results) == len(policy.results) - len(check.partial_release.withhold)
             if check.partial_release else not record.results)
            and record.checks[check.id].status != "missing"
            and blocks_estimation(check, record.checks[check.id].status)
            for record in expected.values()
        ):
            raise ProgramInvalid(f"Exercise failure of the required feasibility check {check.id}.", "unexercised", check.id)


def _calendar_witnesses(
    policy: ScientificPolicy, calendar_labels: list[str], tables: dict[str, BoundTable],
    expected: dict[str, ProgramResult],
) -> tuple[str | None, bool]:
    anchor = policy.data.anchored_window
    assert anchor is not None
    first_year, first_month = calendar_labels[0].split("-")
    anchor_year = int(first_year)
    anchor_sets = set(calendar_labels)
    contrast = None
    infeasible = False
    for name, table in tables.items():
        units_by_label: dict[str, set[tuple[str, ...]]] = {}
        for row in csv.DictReader(io.StringIO(table.csv_bytes.decode())):
            units_by_label.setdefault(row[anchor.period_binding], set()).add(
                tuple(row[binding] for binding in anchor.unit_bindings)
            )
        anchored_units = set().union(*(units_by_label.get(label, set()) for label in calendar_labels))
        earlier_offsets = {
            anchor_year - int(label[:4]) for label in units_by_label
            if MONTH_LABEL.fullmatch(label) and label[5:] == first_month and int(label[:4]) < anchor_year
        }
        earlier_complete = any(
            anchored_units and all(
                anchored_units <= units_by_label.get(f"{int(label[:4]) - offset:04d}-{label[5:]}", set())
                for label in calendar_labels
            )
            for offset in earlier_offsets
        )
        if not earlier_complete:
            continue
        result = expected[name]
        if result.results:
            contrast = contrast or name
        elif result.checks[anchor.check_id].status == "failure" and (
            not anchor.unit_bindings or anchor_sets <= units_by_label.keys()
        ):
            infeasible = True
    return contrast, infeasible


def _calendar_distractor(
    policy: ScientificPolicy, labels: list[str], tables: dict[str, BoundTable], expected: dict[str, ProgramResult],
) -> tuple[str, BoundTable] | None:
    anchor = policy.data.anchored_window
    assert anchor is not None
    period = anchor.period_binding
    years = [int(label[:4]) for label in labels]
    offset = max(years) - min(years) + 1
    if min(years) <= offset:
        return None
    earlier = {label: f"{int(label[:4]) - offset:04d}{label[4:]}" for label in labels}
    estimable: list[tuple[
        str, list[dict[str, str]], set[tuple[str, ...]], dict[tuple[str, tuple[str, ...], str], float],
    ]] = []
    for name, table in tables.items():
        if not expected[name].results:
            continue
        rows = list(csv.DictReader(io.StringIO(table.csv_bytes.decode())))
        selected = [row for row in rows if row[period] in earlier]
        if any(row[period] in earlier.values() for row in rows):
            continue
        units = {tuple(row[binding] for binding in anchor.unit_bindings) for row in selected}
        measures = {key: value for key, value in _index_metrics(expected[name]).items() if key[2] in {"estimate", "value"}}
        for original, base_rows, base_units, base_measures in estimable:
            if units != base_units or not any(
                key in base_measures and not _close(value, base_measures[key]) for key, value in measures.items()
            ):
                continue
            distractor = [{**row, period: earlier[row[period]]} for row in selected]
            return original, _fixture_table([*distractor, *base_rows], [binding.id for binding in policy.data.bindings])
        estimable.append((name, rows, units, measures))
    return None


def _remove_anchored_cell(
    policy: ScientificPolicy, labels: list[str], table: BoundTable,
) -> BoundTable | None:
    anchor = policy.data.anchored_window
    assert anchor is not None
    rows = list(csv.DictReader(io.StringIO(table.csv_bytes.decode())))
    units = {
        label: {
            tuple(row[binding] for binding in anchor.unit_bindings)
            for row in rows if row[anchor.period_binding] == label
        }
        for label in labels
    }
    period = next((label for label in reversed(labels) if len(units[label]) > 1 or not anchor.unit_bindings), None)
    if period is None or not units[period]:
        return None
    unit = min(units[period])
    retained = [
        row for row in rows
        if row[anchor.period_binding] != period or tuple(row[binding] for binding in anchor.unit_bindings) != unit
    ]
    return _fixture_table(retained, [binding.id for binding in policy.data.bindings])


def require_calendar_anchor_cases(
    policy: ScientificPolicy, tables: dict[str, BoundTable], expected: dict[str, ProgramResult],
) -> None:
    labels = calendar_labels(policy)
    if not labels:
        return
    contrast, infeasible = _calendar_witnesses(policy, labels, tables, expected)
    if contrast is None:
        raise ProgramInvalid(
            "Include an estimable calendar-anchored case alongside a complete earlier window for the same units.", "fixtures",
        )
    if not infeasible:
        raise ProgramInvalid(
            "Include a case that fails anchored coverage despite a complete earlier window for the same units. "
            "For unit-level coverage, keep every anchored period present overall and omit one unit-period record.", "fixtures",
        )


def check_program(expected: ProgramResult, actual: ProgramResult, case_id: str) -> None:
    if actual.checks != expected.checks:
        changed = sorted(key for key, value in expected.checks.items() if actual.checks.get(key) != value)
        detail = "; ".join(
            f"{key}: expected {expected.checks[key].status}/{expected.checks[key].outcome}, "
            f"got {actual.checks[key].status}/{actual.checks[key].outcome}"
            for key in changed if key in actual.checks
        )
        raise ProgramInvalid(f"Independent case {case_id} disagreed on checks {', '.join(changed)}. {detail[:500]}",
                             "check_mismatch", changed[0] if changed else None)
    target, observed = _index_metrics(expected), _index_metrics(actual)
    if target.keys() != observed.keys():
        metrics = sorted({f"{result}.{metric}" for result, _index, metric in target})
        raise ProgramInvalid(
            f"Independent case {case_id} disagreed on result measures or indices. "
            "Return these measures at their declared indices: " + ", ".join(metrics) + "."
        )
    mismatches = [
        (result, metric) for (result, index, metric), number in target.items()
        if not _close(number, observed[result, index, metric])
    ]
    if mismatches:
        result, metric = mismatches[0]
        others = sorted({name for owner, name in mismatches if owner == result and name != metric})
        detail = f" Other disagreeing measures for this result: {', '.join(others)}." if others else ""
        raise ProgramInvalid(f"Independent case {case_id} disagreed on {metric} for result {result}.{detail}",
                             "metric_mismatch", metric)


def _reverse_fixture(table: BoundTable) -> BoundTable:
    header, *rows = csv.reader(io.StringIO(table.csv_bytes.decode(), newline=""), strict=True)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(reversed(rows))
    return BoundTable(output.getvalue().encode(), table.source_rows)


def oracle_suite(
    identity: UUID, policy: ScientificPolicy, oracle: str, runtime_sha256: str, *,
    driver: str | None = None, cases: list[FixtureCase] | None = None,
) -> tuple[dict[str, BoundTable], dict[str, ProgramResult]]:
    driver = driver if driver is not None else driver_source()
    namespace = uuid5(identity, fingerprint({
        "oracle": runner.digest(oracle.encode()), "runtime": runtime_sha256, "driver": runner.digest(driver.encode()),
    }))
    tables = (
        materialize_fixtures(policy, cases) if cases is not None
        else run_fixtures(uuid5(namespace, "fixtures"), policy, oracle, runtime_sha256, driver=driver)
    )
    def calculate(name: str, table: BoundTable) -> ProgramResult:
        case = name if cases is None else f"{name}:{table.sha256}"
        try:
            return run_program(uuid5(namespace, case), policy, oracle, table, runtime_sha256, driver=driver, reference=True)
        except ProgramInvalid as error:
            raise ProgramInvalid(f"Reference case {name}: {error}", error.reason, error.subject) from error

    expected = {name: calculate(name, table) for name, table in tables.items()}
    labels = calendar_labels(policy)
    capacity = 4 + len(feasibility_checks(policy))
    if labels and len(tables) < capacity:
        contrast, infeasible = _calendar_witnesses(policy, labels, tables, expected)
        if contrast is None and len(tables) + 2 <= capacity:
            fixture = _calendar_distractor(policy, labels, tables, expected)
            if fixture is not None:
                original, table = fixture
                contrast = next(
                    f"calendar_distractor_{index}" for index in range(len(tables) + 1)
                    if f"calendar_distractor_{index}" not in tables
                )
                tables[contrast] = table
                _check_fixture_set(policy, tables)
                actual = calculate(contrast, table)
                check_program(expected[original].model_copy(update={"source_rows": table.source_rows}), actual, contrast)
                expected[contrast] = actual
        if contrast is not None and not infeasible:
            incomplete = _remove_anchored_cell(policy, labels, tables[contrast])
            if incomplete is not None and all(table.sha256 != incomplete.sha256 for table in tables.values()):
                name = next(
                    f"anchor_coverage_gap_{index}" for index in range(len(tables) + 1)
                    if f"anchor_coverage_gap_{index}" not in tables
                )
                tables[name] = incomplete
                _check_fixture_set(policy, tables)
                expected[name] = calculate(name, incomplete)
    require_expected_suite(policy, expected)
    require_calendar_anchor_cases(policy, tables, expected)
    if policy.data.source_order_claim_id is None:
        for name, table in list(tables.items()):
            if not expected[name].results:
                continue
            reordered = _reverse_fixture(table)
            if reordered.sha256 == table.sha256:
                continue
            replay = next(
                f"row_order_replay_{index}" for index in range(len(tables) + 1)
                if f"row_order_replay_{index}" not in tables
            )
            control = calculate(replay, reordered)
            try:
                check_program(expected[name], control, replay)
            except ProgramInvalid as error:
                raise ProgramInvalid(
                    f"The independent reference changed when the same rows were reordered. {error} "
                    "Use the sealed scientific order and stable observation keys before order-sensitive operations."
                ) from error
            tables[replay], expected[replay] = reordered, control
            break
    return tables, expected


def fixture_digest(tables: dict[str, BoundTable], expected: dict[str, ProgramResult]) -> str:
    return fingerprint({
        name: {"source_digest": table.sha256, "expected": expected[name].model_dump(mode="json")}
        for name, table in tables.items()
    })
