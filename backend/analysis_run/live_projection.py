"""Project the verified bindings and compare identity with the reviewed roster."""

import csv
import io
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast
from uuid import UUID

from pydantic import ValidationError

from backend.analysis_run.cluster_runtime import DECIMAL, MAX_DECIMAL_DIGITS, MAX_DECIMAL_EXPONENT
from backend.analysis_run.contracts import fingerprint
from backend.analysis_run.live_contracts import ROSTER_TITLE, RosterBinding, RosterManifest
from backend.analysis_run.ports import FrozenInputs
from backend.context.contracts import statement_entries


class LiveRejected(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


def pinned_roster(inputs: FrozenInputs, read: Callable[[UUID], str]) -> RosterBinding:
    cited = {
        citation.source_id
        for _, statement in statement_entries(inputs.content)
        if statement.status == "reviewed"
        for citation in statement.citations
    }
    matching = [source for source in inputs.sources.values() if source.title == ROSTER_TITLE and source.id in cited]
    if len(matching) != 1:
        raise LiveRejected(
            "roster_evidence_unavailable",
            "Execution requires one pinned eligible roster manifest cited by a reviewed Context statement.",
        )
    source = matching[0]
    try:
        manifest = RosterManifest.model_validate_json(read(source.id))
    except (ValidationError, OSError, UnicodeError) as error:
        raise LiveRejected("invalid_roster_evidence", "The pinned reviewed roster manifest is invalid.") from error
    return RosterBinding(source_id=source.id, source_sha256=source.sha256, manifest=manifest)


def _binary(value: str) -> int:
    if value not in {"0", "1"}:
        raise LiveRejected("invalid_binary_value", "The declared eligibility or original assignment must be binary.")
    return int(value)


def _finite(value: str) -> str:
    coefficient, _, exponent = value.lower().partition("e")
    if (
        DECIMAL.fullmatch(value) is None
        or len(coefficient.lstrip("+-").replace(".", "")) > MAX_DECIMAL_DIGITS
        or (exponent and abs(int(exponent)) > MAX_DECIMAL_EXPONENT)
    ):
        raise LiveRejected("invalid_required_value", "An eligible outcome or placebo value is missing or invalid.")
    return value


@dataclass(frozen=True)
class Projection:
    source_rows: int
    fixture: dict[str, object]

    @property
    def sha256(self) -> str:
        return fingerprint({"source_rows": self.source_rows, "projection": self.fixture})


def project(raw: bytes, inputs: FrozenInputs, dispatch: dict[str, object], roster: RosterManifest) -> Projection:
    roles = cast(dict[str, str], dispatch["columns"])
    columns = {item.column_id: item.position for item in inputs.column_roster}
    positions = {key: columns[value] for key, value in roles.items()}
    membership: dict[str, tuple[str, bool]] = {}
    assignments: dict[str, bool] = {}
    selected: list[dict[str, str | int]] = []
    source_rows = 0
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        if next(reader, []) != list(inputs.version.column_names):
            raise LiveRejected("changed_header", "The pinned source headers differ from the reviewed stable columns.")
        for row in reader:
            source_rows += 1
            if len(row) != len(inputs.version.column_names):
                raise LiveRejected("invalid_source_record", "A source record differs from the pinned header.")
            if not _binary(row[positions["roster_flag"]]):
                continue
            unit, cluster = row[positions["unit"]], row[positions["cluster"]]
            assigned = _binary(row[positions["assignment"]])
            if (
                not unit or unit != unit.strip() or len(unit) > 200
                or not cluster or cluster != cluster.strip() or len(cluster) > 200
                or unit in membership
            ):
                raise LiveRejected("invalid_eligible_key", "An eligible stable participant or cluster key is invalid.")
            if assignments.setdefault(cluster, bool(assigned)) != bool(assigned):
                raise LiveRejected("inconsistent_assignment", "A declared cluster has contradictory original assignments.")
            membership[unit] = cluster, bool(assigned)
            selected.append({
                roles["unit"]: unit, roles["cluster"]: cluster, roles["assignment"]: assigned,
                roles["roster_flag"]: 1, roles["outcome"]: _finite(row[positions["outcome"]]),
                roles["placebo"]: _finite(row[positions["placebo"]]),
            })
    except (csv.Error, UnicodeError) as error:
        raise LiveRejected("invalid_source", "The pinned source could not be read as the approved CSV.") from error
    if (
        len(selected) != roster.eligible_rows or len(assignments) != roster.cluster_count
        or sum(assignments.values()) != roster.assigned_count
        or fingerprint([(key, *membership[key]) for key in sorted(membership)]) != roster.eligible_membership_sha256
    ):
        raise LiveRejected("roster_mismatch", "Realized participant identities and original assignments differ from the pinned preassignment roster.")
    return Projection(source_rows, {"rows": selected, "roster": sorted(membership), "clusters": sorted(assignments)})
