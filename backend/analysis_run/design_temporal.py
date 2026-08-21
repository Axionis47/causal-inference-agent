"""Bounded Design reads authorized by the reviewed frozen time structure."""

import csv
import io
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from statistics import fmean
from typing import Annotated, Literal

from pydantic import Field, model_validator

from backend.analysis_run.contracts import Contract
from backend.analysis_run.ports import FrozenInputs
from backend.context.contracts import TemporalAuthority

PAGE_SIZE = 32

Period = Annotated[str, Field(pattern=r"^\d{4}(-\d{2})?$")]
Cohort = Annotated[str, Field(pattern=r"^(never|\d{4}(-\d{2})?)$")]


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
        timing = inputs.content.temporal
        if timing is None or not inputs.content.timing_supported(inputs.version.column_names):
            return None
        return cls(timing.authority, timing.source_key, inputs.version.sha256, read)

    def menu(self) -> dict[str, str | None]:
        return {"frequency": self.authority.frequency, "common_start": self.authority.common_start,
                "kind": "staggered" if self.authority.adoption else "common", "reviewed_record": self.source_key}

    def rows(self, by_unit: dict[str, int | None]) -> Iterator[tuple[int, str, int | None, dict[str, str]]]:
        authority = self.authority
        common = authority.period(authority.common_start) if authority.common_start else None
        rows = csv.DictReader(io.StringIO(self.read().decode("utf-8-sig"), newline=""))
        if not {authority.time, authority.outcome, authority.unit, authority.adoption} <= {None, *(rows.fieldnames or [])}:
            raise ValueError("Frozen CSV does not contain the reviewed temporal bindings.")
        for row in rows:
            period = authority.period(row[authority.time])
            unit = row[authority.unit] if authority.unit else ""
            if authority.unit and not unit.strip():
                raise ValueError("Reviewed unit identifiers must be present.")
            adoption = common
            if authority.adoption:
                raw = row[authority.adoption]
                adoption = None if raw == authority.never_code else authority.period(raw)
            if by_unit.setdefault(unit, adoption) != adoption:
                raise ValueError("The reviewed adoption column disagrees across a unit's rows.")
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
        for period, unit, _, _ in self.rows(adoption):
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
        cohorts.add(focal)
        all_adoption: dict[str, int | None] = {}
        seen: set[tuple[str, int]] = set()
        values: dict[tuple[int, int | None], list[float]] = defaultdict(list)
        missing: Counter[tuple[int, int | None]] = Counter()
        for period, unit, adoption, row in self.rows(all_adoption):
            if not start <= period <= end or (adoption is not None and period >= adoption):
                continue
            if adoption not in cohorts:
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
        if not cohorts.issubset(all_adoption.values()):
            raise ValueError("Select only observed focal and comparison cohorts from the reviewed timeline.")
        return {
            "start": request.start, "end": request.end, "focal_adoption": authority.label(focal),
            "summaries": [
                {"period": authority.label(period), "cohort": self.cohort_label(group),
                 "count": len(values[period, group]), "missing": missing[period, group],
                 "mean": fmean(values[period, group]) if values[period, group] else None}
                for period in range(start, end + 1) for group in sorted(cohorts, key=self.cohort_label)
            ],
        }
