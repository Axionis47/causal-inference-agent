"""Private known-answer cases for the pre-live independent verification gate."""

import math
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import TypeAdapter

from backend.analysis_run.coding_author import independently_verify
from backend.analysis_run.contracts import DESIGN_SCOPE
from backend.analysis_run.design_contracts import CodingHandoff, PolicyRecord, PolicySnapshot
from backend.analysis_run.model import AnalysisResponseLimit
from backend.analysis_run.policy import InferenceSpec, Parameter, ScientificPolicy
from backend.analysis_run.program_contracts import (
    PROGRAM_LIBRARIES,
    FixtureCase,
    FixtureProgram,
    ProgramInvalid,
    ProgramResult,
    ProgramSubmission,
    ReferenceSubmission,
    ResultCell,
    validate_cells,
)
from backend.config import settings
from backend.execution import runner
from backend.integration import (
    experiment_program_candidate,
    experiment_program_runtime,
)
from backend.integration.experiment_design import fixed_environment
from backend.integration.experiment_program_candidate import CandidateChanged
from backend.models import now

_ANCHORED = ("2026-01", "2026-02", "2026-03")
_HISTORY = ("2025-01", "2025-02", "2025-03")
_MEASURES = ["estimate", "standard_error", "p_value", "degrees_of_freedom"]
_PIN = "9" * 64
_QUEUE = os.environ.get("EXPERIMENT_TEST_SANDBOX_QUEUE")

_IMPLEMENTATION = """
import math
from scipy import stats

def run_step(step_id, inputs, parameters):
    if step_id == "coverage":
        periods = parameters["periods"]
        assert periods == ["2026-01", "2026-02", "2026-03"]
        rows = inputs["rows"]
        subset = rows[rows["month"].isin(periods)]
        return {"outputs": {"selected": subset}, "checks": {"complete_window": {"outcome": "complete"}}}
    rows = inputs["selected"]
    if rows.duplicated(["worker", "month"]).any():
        return {"outputs": {}, "checks": {"unique_rows": {"outcome": "duplicate"}}}
    pivot = rows.pivot_table(index=["worker", "arm"], columns="month", values="hours", aggfunc="first")
    periods = sorted(pivot.columns)
    changes = pivot[periods[-1]] - pivot[periods[-2]]
    treated = changes.xs(1, level="arm").to_numpy()
    control = changes.xs(0, level="arm").to_numpy()
    result = stats.ttest_ind(treated, control, equal_var=False)
    se = math.sqrt(treated.var(ddof=1)/len(treated) + control.var(ddof=1)/len(control))
    metrics = {
        "estimate": float(treated.mean() - control.mean()),
        "standard_error": se, "p_value": float(result.pvalue), "degrees_of_freedom": float(result.df),
    }
    return {"outputs": {"estimate_output": metrics}, "checks": {"unique_rows": {"outcome": "unique"}}}
"""

_REFERENCE = """
from statistics import mean, variance
from scipy.special import stdtr

def evaluate_reference(table):
    records = {}
    checks = {"complete_window": {"outcome": "complete"}, "unique_rows": {"outcome": "unique"}}
    for worker, arm, month, hours in table.itertuples(index=False, name=None):
        key = (worker, arm, month)
        if key in records:
            checks["unique_rows"] = {"outcome": "duplicate"}
            return {"results": {}, "checks": checks}
        records[key] = hours
    groups = {0: [], 1: []}
    for (worker, arm, month), value in records.items():
        if month == "2026-03":
            groups[arm].append(value - records[worker, arm, "2026-02"])
    estimate = mean(groups[1]) - mean(groups[0])
    a = variance(groups[1])/len(groups[1])
    b = variance(groups[0])/len(groups[0])
    degrees = (a + b)**2 / (a*a/(len(groups[1])-1) + b*b/(len(groups[0])-1))
    standard_error = (a + b)**0.5
    metrics = {
        "estimate": estimate, "standard_error": standard_error, "degrees_of_freedom": degrees,
        "p_value": float(2 * stdtr(degrees, -abs(estimate)/standard_error)),
    }
    return {"results": {"rollout": [{"index": [], "metrics": metrics}]}, "checks": checks}
"""


def _policy():
    def binding(index, identity, kind):
        return {"column_id": f"{index:032x}", "id": identity, "meaning": identity, "value_type": kind}

    def check(identity, step, outcome, adverse):
        return {
            "id": identity, "kind": "data_check", "requirement": identity, "step_id": step,
            "purpose": identity, "required": True, "valid_outcomes": [outcome, adverse],
            "adverse_outcomes": [adverse], "on_failure": "data_feasibility_failure",
            "on_missing": "data_feasibility_failure", "on_inconclusive": "data_feasibility_failure",
        }

    def method(identity, definition):
        return {
            "id": identity, "version": 1, "definition": definition,
            "admissible_inputs": "The approved panel", "selection_rule": "Use the anchored labels",
            "correctness": "Preserve assignment and all required comparisons",
        }

    return ScientificPolicy.model_validate({
        "effects": [{
            "id": "rollout", "intervention": "Schedule offer", "comparator": "No offer",
            "outcome": "Weekly hours", "scale": "hours", "target_population": "Eligible workers in the rollout",
            "horizon": "March 2026 following the February baseline", "weighting": "One worker, one vote",
            "primary_step": "fit", "result_ids": ["rollout"],
        }],
        "data": {
            "bindings": [
                binding(1, "worker", "text"), binding(2, "arm", "integer"),
                binding(3, "month", "text"), binding(4, "hours", "number"),
            ],
            "source_views": ["table"], "grain": "One worker-month", "eligible_records": "Every anchored worker",
            "unit_keys": ["worker", "month"],
            "units": {key: "worker" for key in ("assignment", "observation", "analysis", "inference")},
            "time_window": "January through March 2026 according to the rollout log",
            "missingness": "Withhold estimates for missing worker-periods",
            "anchored_window": {
                "claim_id": "anchor", "period_binding": "month", "unit_bindings": ["worker"],
                "check_id": "complete_window", "labels_parameter": "periods",
            },
        },
        "claims": [{
            "id": "anchor", "statement": "The frozen rollout log anchors the March 2026 intervention.",
            "basis": "supplied_fact",
        }],
        "steps": [{
            "id": "coverage", "purpose": "data_check",
            "method": {
                **method("anchored_periods", "Read the exact ordered calendar labels from the frozen rollout log."),
                "parameters": [{"name": "periods", "kind": "text_list", "value": list(_ANCHORED)}],
            },
            "inputs": [{"name": "rows", "reference": "table"}],
            "outputs": [{"id": "selected", "meaning": "Anchored panel", "shape": "data"}],
        }, {
            "id": "fit", "purpose": "primary",
            "method": method(
                "welch_change", "Compare March-minus-February changes by arm with Welch standard error, "
                "Satterthwaite degrees of freedom and a two-sided Student t test of a zero effect.",
            ),
            "inputs": [{"name": "selected", "reference": "selected"}], "depends_on": ["coverage"],
            "outputs": [{"id": "estimate_output", "meaning": "Effect and inference", "shape": "scalar"}],
        }],
        "checks": [
            check("complete_window", "coverage", "complete", "missing_period"),
            check("unique_rows", "fit", "unique", "duplicate"),
        ],
        "results": [{
            "id": "rollout", "effect_id": "rollout", "output_id": "estimate_output", "units": "hours",
            "measures": _MEASURES, "coverage": "scalar", "inference_meaning": "Welch test of a zero mean contrast",
            "inference": {
                "procedure": "Compare March-minus-February changes between arms with Welch's test.",
                "uncertainty": "Sum the group sample variances divided by group sizes and take the square root.",
                "reference_distribution": "Student t with Satterthwaite degrees of freedom",
                "null_hypothesis": "The mean change contrast is zero.", "tails": "two_sided",
            },
            "receipt_types": ["welch_result_v1"],
        }],
    })


def _rows(periods, changes):
    return [
        [f"worker-{worker}", worker // 2, period, 10 + (change if month == 2 else worker % 2 if month == 0 else 0)]
        for worker, change in enumerate(changes)
        for month, period in enumerate(periods)
    ]


def _cases():
    historical = _rows(_HISTORY, (1, 3, 41, 43))
    anchored = _rows(_ANCHORED, (1, 3, 5, 7))
    return TypeAdapter(list[FixtureCase]).validate_python([
        {"id": "both_windows", "rows": historical + anchored},
        {"id": "contrast", "rows": _rows(_ANCHORED, (0, 4, -4, 0))},
        {"id": "missing_worker_month", "rows": historical + anchored[:-1]},
        {"id": "overlapping_record", "rows": anchored + [anchored[-1]]},
    ])


def _handoff(policy):
    return CodingHandoff(
        policy=PolicyRecord(
            revision=1, digest=_PIN, scientific_policy=policy, decision_frontier=[], closure_sha256=_PIN,
            snapshot=PolicySnapshot(
                run_id=uuid4(), selection_sha256=_PIN, question_sha256=_PIN, dataset_version_id=uuid4(),
                dataset_sha256=_PIN, context_revision_id=uuid4(), context_sha256=_PIN,
                column_roster_sha256=_PIN, authority=DESIGN_SCOPE,
            ),
            created_at=now(),
        ),
        environment=fixed_environment(),
        column_names={item.column_id: item.id for item in policy.data.bindings},
    )


def _result(estimate, standard_error=1.0):
    return ProgramResult.model_validate({
        "source_rows": 12,
        "results": {"rollout": [{"index": [], "metrics": {
            "estimate": estimate, "standard_error": standard_error, "p_value": 0.5, "degrees_of_freedom": 2,
        }}]},
        "checks": {
            "complete_window": {"status": "passed", "outcome": "complete"},
            "unique_rows": {"status": "passed", "outcome": "unique"},
        },
    })


def test_aggregate_must_report_exact_sealed_confidence_level():
    result = _policy().results[0]
    result.inference = InferenceSpec(
        procedure="Welch t interval", uncertainty="Welch standard error for the mean change contrast",
        reference_distribution="Student t with Satterthwaite degrees of freedom", confidence_level="0.95",
    )
    result.measures = ["lower", "upper", "confidence_level"]
    cells = [ResultCell(metrics={"lower": 1, "upper": 7, "confidence_level": 0.95})]
    validate_cells(result, cells)
    cells[0].metrics["confidence_level"] = 0.90
    with pytest.raises(ProgramInvalid):
        validate_cells(result, cells)


def _model(implementation=_IMPLEMENTATION):
    def ask(schema, instruction, payload, **options):
        if schema is ProgramSubmission:
            return schema(source=implementation)
        assert schema is ReferenceSubmission
        return schema(source=_REFERENCE, cases=_cases())

    return SimpleNamespace(ask=ask)


def test_truncated_fixture_retries_once_with_the_same_independent_reference():
    calls = []

    def ask(schema, instruction, payload, *, max_output_tokens):
        calls.append((schema, max_output_tokens))
        if schema is ReferenceSubmission:
            return schema(source=_REFERENCE)
        assert payload["reference_source"] == _REFERENCE
        if "last_rejection" not in payload:
            raise AnalysisResponseLimit("Incomplete program.")
        return schema(source="def make_cases():\n    return {}")

    response = independently_verify(_handoff(_policy()), model=SimpleNamespace(ask=ask))
    assert response.source.startswith(_REFERENCE)
    assert calls == [(ReferenceSubmission, 24_576), (FixtureProgram, 24_576), (FixtureProgram, 32_768)]


def test_changed_driver_prevents_verification(monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "storage_dir", tmp_path)
    handoff = _handoff(_policy())
    previous = experiment_program_runtime.driver_source() + "\n# Previous driver version.\n"
    with monkeypatch.context() as prior_release:
        prior_release.setattr(experiment_program_runtime, "driver_source", lambda: previous)
        candidate = experiment_program_candidate.author(handoff, model=_model())
    with pytest.raises(CandidateChanged):
        experiment_program_candidate.verify(handoff, candidate, model=_model())


def test_reference_cannot_qualify_by_varying_only_reported_uncertainty():
    with pytest.raises(ProgramInvalid) as failure:
        experiment_program_runtime.require_expected_suite(
            _policy(), {"ordinary": _result(4), "changed_error": _result(4, 2)},
        )
    assert failure.value.reason == "unchanged"


def test_reference_repairs_receive_earlier_failures_as_well_as_the_latest(monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "storage_dir", tmp_path)
    errors = iter([ProgramInvalid("A", "runtime_import"), ProgramInvalid("B")])
    findings = []

    def write_reference(schema, instruction, payload, **options):
        assert schema is ReferenceSubmission
        findings.append((payload.get("reference_finding"), frozenset(payload["approved_import_roots"])))
        return ReferenceSubmission(source=_REFERENCE, cases=_cases())

    def run_suite(*_args, **_kwargs):
        if failure := next(errors, None):
            raise failure
        return {}, {}

    monkeypatch.setattr(experiment_program_runtime, "oracle_suite", run_suite)
    experiment_program_candidate._qualified_reference(
        _handoff(_policy()), uuid4(), _PIN, "driver", model=SimpleNamespace(ask=write_reference),
    )
    primitives = PROGRAM_LIBRARIES - {"formulaic", "patsy", "sklearn", "statsmodels"}
    assert findings == [(None, PROGRAM_LIBRARIES), ("A", primitives), ("B\nA", primitives)]


def test_verification_profile_requires_historical_distractor():
    policy = _policy()
    cases = _cases()[1:]
    tables = experiment_program_runtime.materialize_fixtures(policy, cases)
    no_estimate = ProgramResult.model_validate({
        "source_rows": 23, "results": {},
        "checks": {"complete_window": {"status": "failure"}, "unique_rows": {"status": "missing"}},
    })
    with pytest.raises(ProgramInvalid) as failure:
        experiment_program_runtime.require_calendar_anchor_cases(
            policy, tables, {"contrast": _result(-4), "missing_worker_month": no_estimate,
                             "overlapping_record": no_estimate},
        )
    assert failure.value.reason == "fixtures"


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    if not _QUEUE:
        pytest.skip("Requires an enforcing test sandbox.")
    monkeypatch.setattr(settings(), "storage_dir", tmp_path)
    monkeypatch.setattr(settings(), "sandbox_queue", Path(_QUEUE))


def test_private_rollout_suite_discriminates_scientifically_wrong_candidates(sandbox):
    handoff = _handoff(_policy())
    cases = _cases()
    candidate = experiment_program_candidate.author(handoff, model=_model())
    receipt = experiment_program_candidate.verify(handoff, candidate, model=_model())
    assert receipt.profile == experiment_program_runtime.verification_profile()
    assert receipt.candidate_id == candidate.id
    assert receipt.dispatch_sha256 == candidate.dispatch_sha256
    assert {check.name for check in receipt.checks} >= {f"independent_case.{case.id}" for case in cases}

    tables, expected = experiment_program_runtime.oracle_suite(
        uuid4(), handoff.policy.scientific_policy, _REFERENCE, receipt.runtime_sha256, cases=cases,
    )
    assert receipt.fixture_sha256 == experiment_program_runtime.fixture_digest(tables, expected)
    assert expected["both_windows"].results["rollout"][0].metrics == pytest.approx({
        "estimate": 4, "standard_error": math.sqrt(2), "degrees_of_freedom": 2, "p_value": 1 - 2/math.sqrt(5),
    })
    assert expected["contrast"].results["rollout"][0].metrics == pytest.approx({
        "estimate": -4, "standard_error": math.sqrt(8), "degrees_of_freedom": 2, "p_value": 1 - 1/math.sqrt(2),
    })
    assert not expected["missing_worker_month"].results
    assert expected["missing_worker_month"].checks["complete_window"].status == "failure"
    assert not expected["overlapping_record"].results
    assert expected["overlapping_record"].checks["unique_rows"].status == "adverse"

    for source, reason, subject in [
        (
            _IMPLEMENTATION.replace("pivot[periods[-1]] - pivot[periods[-2]]", "pivot[periods[-2]] - pivot[periods[-3]]"),
            "metric_mismatch", "estimate",
        ),
        (
            _IMPLEMENTATION.replace('if rows.duplicated(["worker", "month"]).any():', "if False:"),
            "check_mismatch", "unique_rows",
        ),
        (_IMPLEMENTATION.replace("float(result.pvalue)", "0.05"), "metric_mismatch", "p_value"),
    ]:
        wrong = experiment_program_candidate.author(handoff, model=_model(source))
        with pytest.raises(ProgramInvalid) as failure:
            experiment_program_candidate.verify(handoff, wrong, model=_model(source))
        assert (failure.value.reason, failure.value.subject) == (reason, subject)


def test_fixed_roster_gate_withholds_estimates_for_a_wholly_missing_worker(sandbox):
    policy = _policy()
    policy.data.anchored_window.roster_period_parameter = "roster_period"
    policy.steps[0].method.parameters.append(Parameter(name="roster_period", kind="text", value=_HISTORY[0]))
    case = FixtureCase.model_validate({
        "id": "missing_roster_worker",
        "rows": _rows(_HISTORY, (1, 3, 41, 43)) + _rows(_ANCHORED, (1, 3, 5)),
    })
    tables = experiment_program_runtime.materialize_fixtures(policy, [case, _cases()[0]])
    runtime_hash = runner.ready()["runtime_hash"]
    for source, reference in ((_IMPLEMENTATION, False), (_REFERENCE, True)):
        outcome = experiment_program_runtime.run_program(
            uuid4(), policy, source, tables[case.id], runtime_hash, reference=reference,
        )
        assert not outcome.results
        assert outcome.checks["complete_window"].status == "failure"
        assert outcome.checks["unique_rows"].status == "missing"


def test_compact_generator_builds_distinct_complete_panels(sandbox):
    reference = ReferenceSubmission(source="""
def make_cases():
    return {
        case: [
            {"worker": str(worker), "arm": worker % 2, "month": month, "hours": (worker % 2) * effect + period}
            for worker in range(400)
            for period, month in enumerate(("2026-01", "2026-02", "2026-03"))
        ]
        for case, effect in (("positive", 4), ("negative", -5))
    }

def evaluate_reference(table):
    return {"results": {}, "checks": {}}
""")
    assert reference.cases is None
    tables = experiment_program_runtime.run_fixtures(
        uuid4(), _policy(), reference.source, runner.ready()["runtime_hash"],
    )
    assert tables["positive"].source_rows == tables["negative"].source_rows == 1200
    assert tables["positive"].sha256 != tables["negative"].sha256
