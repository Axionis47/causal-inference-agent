from dataclasses import replace
from uuid import uuid4

from backend.analysis_run.design_temporal import (
    TemporalAuthority,
    TemporalInspection,
    TemporalRequest,
)
from backend.analysis_run.ports import ContextRef, DatasetRef, FrozenInputs
from backend.context.contracts import ContextContent, DatasetContext, DatasetStatement, SourceReference

MONTHLY = TemporalAuthority(time="month", outcome="outcome", frequency="month", common_start="1983-01")
PANEL = TemporalAuthority(time="year", outcome="outcome", frequency="year", unit="county", adoption="adoption", never_code="0")


def inspection(authority, rows):
    return TemporalInspection(authority, "dataset.study_process.timing", "1" * 64, lambda: rows.encode())


def test_timeline_reports_gaps_and_duplicates_without_parsing_outcomes():
    probe = inspection(MONTHLY, "month,outcome\n1982-11,withheld\n1982-11,withheld\n1983-01,withheld\n1983-02,withheld\n")
    result = probe.run(TemporalRequest(name="inspect_timeline"))
    assert result["status"] == "ok"
    assert result["duplicate_rows"] == 1
    assert result["spacing"] == [(1, 1), (2, 1)]
    assert result["gap_ranges"] == [("1982-12", "1982-12")]
    assert "withheld" not in str(result)


def test_common_cutoff_rejects_transition_and_later_months():
    probe = inspection(MONTHLY, "month,outcome\n1982-12,2\n1983-01,withheld\n1983-02,withheld\n")
    history = TemporalRequest(name="inspect_pre_treatment", start="1982-12", end="1982-12")
    assert probe.run(history)["summaries"] == [
        {"period": "1982-12", "cohort": "1983-01", "count": 1, "missing": 0, "mean": 2.0},
    ]
    for end in ("1983-01", "1983-02"):
        result = probe.run(history.model_copy(update={"end": end}))
        assert result["status"] == "rejected"
        assert "summaries" not in result


def test_panel_cutoff_applies_to_focal_and_requested_comparisons():
    probe = inspection(PANEL, "year,county,adoption,outcome\n2004,a,2004,secret\n2005,a,2004,secret\n"
                              "2005,b,2006,8\n2006,b,2006,secret\n2005,c,2007,10\n2005,d,0,12\n")
    timeline = probe.run(TemporalRequest(name="inspect_timeline"))
    assert timeline["units_by_adoption"] == {"2004": 1, "2006": 1, "2007": 1, "never": 1}
    assert timeline["missing_unit_periods_on_observed_dates"] == 6
    history = TemporalRequest(name="inspect_pre_treatment", start="2005", end="2005",
                              focal_cohort="2006", cohorts=["2007", "never"])
    assert probe.run(history)["summaries"] == [
        {"period": "2005", "cohort": cohort, "count": 1, "missing": 0, "mean": value}
        for cohort, value in (("2006", 8), ("2007", 10), ("never", 12))
    ]
    for updates in ({"cohorts": ["2004"]}, {"end": "2006"}, {"focal_cohort": "2003"}, {"cohorts": ["2009"]}):
        result = probe.run(history.model_copy(update=updates))
        assert result["status"] == "rejected"
        assert "secret" not in str(result)
        assert "summaries" not in result


def test_inconsistent_adoption_cannot_relabel_post_treatment_outcomes():
    probe = inspection(PANEL, "year,county,adoption,outcome\n2005,a,2004,secret\n2006,a,0,secret\n2005,b,2007,3\n")
    for request in (
        TemporalRequest(name="inspect_timeline"),
        TemporalRequest(name="inspect_pre_treatment", start="2005", end="2006", focal_cohort="2007", cohorts=["never"]),
    ):
        result = probe.run(request)
        assert result["status"] == "rejected"
        assert "secret" not in str(result)


def test_temporal_authority_requires_one_reviewed_frozen_declaration():
    source = SourceReference(kind="review", id=uuid4(), author_id=uuid4())
    timing = DatasetStatement(
        value="The monthly policy started in January 1983.", source=source, status="reviewed",
    )
    from backend.context.contracts import ReviewedTiming
    declaration = ReviewedTiming(source_key="dataset.study_process.timing", authority=MONTHLY)
    content = ContextContent(dataset=DatasetContext(study_process={"timing": timing}), temporal=declaration)
    inputs = FrozenInputs(
        DatasetRef(uuid4(), uuid4(), 1, "3" * 64, ("month", "outcome")),
        ContextRef(uuid4(), uuid4(), 1, "test"), content, {},
    )
    probe = TemporalInspection.from_frozen(inputs, bytes)
    assert probe is not None and probe.authority == MONTHLY and probe.source_sha256 == inputs.version.sha256
    for declarations in (
        {"timing": timing.model_copy(update={"status": "proposed"})},
        {"unlinked": timing},
        {"timing": timing.model_copy(update={"conflicts_with": ["dataset.study_process.other"]}),
         "other": DatasetStatement(value="Disputed timing.", source=source, status="reviewed")},
    ):
        revised = replace(inputs, content=ContextContent(dataset=DatasetContext(study_process=declarations), temporal=declaration))
        assert TemporalInspection.from_frozen(revised, bytes) is None
