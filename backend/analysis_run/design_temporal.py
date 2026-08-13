"""Bounded Design reads authorized by the reviewed frozen time structure."""

import csv
import io
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from statistics import fmean
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator

from backend.analysis_run.contracts import Contract
from backend.analysis_run.ports import FrozenInputs

TIMING_PREFIX = "Temporal inspection metadata: "
PAGE_SIZE = 32

Period = Annotated[str, Field(pattern=r"^\d{4}(-\d{2})?$")]
Cohort = Annotated[str, Field(pattern=r"^(never|\d{4}(-\d{2})?)$")]


class TemporalAuthority(Contract):
    time: str
    frequency: Literal["year", "month"]
    outcome: str
    unit: str | None = None
    common_start: Period | None = None
    adoption: str | None = None
    never_code: str | None = None

    @model_validator(mode="after")
    def distinct_roles(self) -> "TemporalAuthority":
        columns = [column for column in (self.time, self.outcome, self.unit, self.adoption) if column is not None]
        if len(columns) != len(set(columns)):
            raise ValueError("Reviewed temporal columns must have distinct roles.")
        if self.common_start is None:
            if self.unit is None or self.adoption is None or not self.never_code:
                raise ValueError("Staggered timing requires a unit, adoption column and never-treated code.")
        else:
            self.period(self.common_start)
            if self.adoption is not None or self.never_code is not None:
                raise ValueError("Common and staggered timing require separate declarations.")
        return self

    def period(self, label: str) -> int:
        year, separator, month = label.partition("-")
        if not re.fullmatch(r"[0-9]{4}", year) or int(year) == 0:
            raise ValueError("Expected a valid reviewed calendar period.")
        if self.frequency == "year" and not separator:
            return int(year)
        if self.frequency == "month" and re.fullmatch(r"0[1-9]|1[0-2]", month):
            return int(year) * 12 + int(month) - 1
        raise ValueError("Expected a period in the reviewed calendar format.")

    def label(self, period: int) -> str:
        if self.frequency == "year":
            return f"{period:04d}"
        year, month = divmod(period, 12)
        return f"{year:04d}-{month + 1:02d}"


class TemporalRequest(Contract):
    name: Literal["inspect_timeline", "inspect_pre_treatment"]
    offset: int | None = Field(default=None, ge=0)
    start: Period | None = None
    end: Period | None = None
    focal_cohort: Period | None = None
    cohorts: list[Cohort] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def valid_window(self) -> "TemporalRequest":
        if self.name == "inspect_timeline":
            if self.start or self.end or self.focal_cohort or self.cohorts:
                raise ValueError("Timeline accepts only a period page offset.")
        elif self.start is None or self.end is None or self.offset is not None:
            raise ValueError("Pre-treatment history requires an inclusive start and end.")
        return self


@dataclass(frozen=True)
class TemporalInspection:
    authority: TemporalAuthority
    source_key: str
    source_sha256: str
    read: Callable[[], bytes]

    @classmethod
    def from_frozen(cls, inputs: FrozenInputs, read: Callable[[], bytes]) -> "TemporalInspection | None":
        statements = [
            (key, statement) for key, statement in inputs.content.dataset.study_process.items()
            if statement.status == "reviewed" and statement.value.startswith(TIMING_PREFIX)
        ]
        if len(statements) != 1:
            return None
        key, statement = statements[0]
        if statement.conflicts_with or any(
            f"dataset.study_process.{key}" in (item.conflicts_with or [])
            for item in inputs.content.dataset.study_process.values() if item.status == "reviewed"
        ):
            return None
        try:
            authority = TemporalAuthority.model_validate_json(statement.value.removeprefix(TIMING_PREFIX))
        except ValidationError:
            return None
        if {authority.time, authority.outcome, authority.unit, authority.adoption} - {None, *inputs.version.column_names}:
            return None
        return cls(authority, f"dataset.study_process.{key}", inputs.version.sha256, read)

    def menu(self) -> dict[str, str | None]:
        return {"frequency": self.authority.frequency, "common_start": self.authority.common_start,
                "kind": "staggered" if self.authority.adoption else "common", "reviewed_record": self.source_key}

    def rows(self) -> Iterator[tuple[int, str, int | None, dict[str, str]]]:
        authority = self.authority
        rows = csv.DictReader(io.StringIO(self.read().decode("utf-8-sig"), newline=""))
        if not {authority.time, authority.outcome, authority.unit, authority.adoption} <= {None, *(rows.fieldnames or [])}:
            raise ValueError("Frozen CSV does not contain the reviewed temporal bindings.")
        for row in rows:
            period = authority.period(row[authority.time])
            unit = row[authority.unit] if authority.unit else ""
            if authority.unit and not unit.strip():
                raise ValueError("Reviewed unit identifiers must be present.")
            if authority.adoption:
                raw = row[authority.adoption]
                adoption = None if raw == authority.never_code else authority.period(raw)
            else:
                assert authority.common_start is not None
                adoption = authority.period(authority.common_start)
            yield period, unit, adoption, row

    def run(self, request: TemporalRequest) -> dict[str, object]:
        provenance = {"reviewed_record": self.source_key, "dataset_sha256": self.source_sha256}
        try:
            result = self.timeline(request.offset or 0) if request.name == "inspect_timeline" else self.history(request)
        except ValueError as error:
            return {"name": request.name, **provenance, "status": "rejected", "reason": str(error)}
        return {"name": request.name, **provenance, "status": "ok", **result}

    def cohort_label(self, cohort: int | None) -> str:
        return self.authority.label(cohort) if cohort is not None else "never"

    def timeline(self, offset: int) -> dict[str, object]:
        label = self.authority.label
        observations: dict[int, set[str]] = defaultdict(set)
        adoption: dict[str, int | None] = {}
        duplicates = 0
        for period, unit, start, _ in self.rows():
            if adoption.setdefault(unit, start) != start:
                raise ValueError("The reviewed adoption column disagrees across a unit's rows.")
            duplicates += unit in observations[period]
            observations[period].add(unit)
        periods = sorted(observations)
        if not periods:
            raise ValueError("No dated observations are available.")
        spacing = Counter(right - left for left, right in pairwise(periods))
        gaps = [(label(left + 1), label(right - 1)) for left, right in pairwise(periods) if right > left + 1]
        cohorts = Counter(self.cohort_label(start) for start in adoption.values())
        if len(cohorts) > PAGE_SIZE:
            raise ValueError("The number of adoption cohorts exceeds the inspection allowance.")
        page = periods[offset:offset + PAGE_SIZE]
        return {
            "first": label(periods[0]), "last": label(periods[-1]), "observed_periods": len(periods),
            "spacing": sorted(spacing.items()), "gap_ranges": gaps[:PAGE_SIZE], "gap_range_count": len(gaps),
            "missing_calendar_periods": periods[-1] - periods[0] + 1 - len(periods),
            "missing_unit_periods_on_observed_dates": len(periods) * len(adoption) - sum(map(len, observations.values())),
            "duplicate_rows": duplicates, "units_by_adoption": dict(sorted(cohorts.items())),
            "periods": [
                {"period": label(period), "units": len(observations[period]),
                 "started": sum(start is not None and start <= period
                                for start in (adoption[unit] for unit in observations[period])),
                 "units_by_adoption": dict(sorted(Counter(self.cohort_label(adoption[u]) for u in observations[period]).items()))}
                for period in page
            ],
            "next_offset": offset + len(page) if offset + len(page) < len(periods) else None,
        }

    def history(self, request: TemporalRequest) -> dict[str, object]:
        authority = self.authority
        assert request.start is not None and request.end is not None
        start, end = authority.period(request.start), authority.period(request.end)
        if not 0 <= end - start < PAGE_SIZE:
            raise ValueError(f"Request an ordered window of at most {PAGE_SIZE} calendar periods.")
        if authority.common_start is not None:
            if request.focal_cohort or request.cohorts:
                raise ValueError("Common-date history has no cohort selector.")
            focal = authority.period(authority.common_start)
        elif request.focal_cohort:
            focal = authority.period(request.focal_cohort)
        else:
            raise ValueError("Staggered history requires a recorded focal cohort.")
        cohorts = {None if group == "never" else authority.period(group) for group in request.cohorts}
        if end >= focal or any(group is not None and end >= group for group in cohorts):
            raise ValueError("Outcome window must end before focal adoption and before every requested cohort's adoption.")
        observed: set[int | None] = set()
        all_adoption: dict[str, int | None] = {}
        seen: set[tuple[str, int]] = set()
        values: dict[tuple[int, int | None], list[float]] = defaultdict(list)
        missing: Counter[tuple[int, int | None]] = Counter()
        for period, unit, adoption, row in self.rows():
            if all_adoption.setdefault(unit, adoption) != adoption:
                raise ValueError("The reviewed adoption column disagrees across a unit's rows.")
            observed.add(adoption)
            if not start <= period <= end or (adoption is not None and period >= adoption):
                continue
            if authority.adoption and adoption != focal and adoption not in cohorts:
                continue
            if (unit, period) in seen:
                raise ValueError("Duplicate unit-period rows make the requested history ambiguous.")
            seen.add((unit, period))
            cell = (period, adoption)
            raw = row[authority.outcome].strip()
            try:
                value = float(raw) if raw else None
                if value is not None and not isfinite(value):
                    raise ValueError()
            except ValueError:
                raise ValueError("Selected pre-treatment outcomes must be finite numbers or empty.") from None
            if value is None:
                missing[cell] += 1
            else:
                values[cell].append(value)
        if not {focal, *cohorts} <= observed:
            raise ValueError("Select only observed focal and comparison cohorts from the reviewed timeline.")
        return {
            "start": request.start, "end": request.end, "focal_adoption": authority.label(focal),
            "summaries": [
                {"period": authority.label(period), "cohort": self.cohort_label(group),
                 "count": len(values[period, group]), "missing": missing[period, group],
                 "mean": fmean(values[period, group]) if values[period, group] else None}
                for period in range(start, end + 1) for group in sorted({focal, *cohorts}, key=self.cohort_label)
            ],
        }
