"""The smallest policy-bound table shared by verification and live application."""

import csv
import io
from dataclasses import dataclass
from hashlib import sha256

from backend.analysis_run.policy import ScientificPolicy
from backend.analysis_run.ports import FrozenInputs


class LiveRejected(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


@dataclass(frozen=True)
class BoundTable:
    csv_bytes: bytes
    source_rows: int

    @property
    def sha256(self) -> str:
        return sha256(self.csv_bytes).hexdigest()


def project_program_input(raw: bytes, frozen: FrozenInputs, policy: ScientificPolicy) -> BoundTable:
    """Read the immutable source and project only the exact stable IDs the policy binds."""
    if len(policy.data.source_views) != 1 or policy.data.joins:
        raise LiveRejected("source_binding_unavailable", "This launch binds a single dataset version. The policy requires additional linked source views.")
    positions = {column.column_id: column.position for column in frozen.column_roster}
    try:
        selected = [positions[binding.column_id] for binding in policy.data.bindings]
        source = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(source, [])
        if header != list(frozen.version.column_names):
            raise LiveRejected("changed_header", "The frozen source header differs from its stable column bindings.")
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(binding.id for binding in policy.data.bindings)
        count = 0
        for row in source:
            if len(row) != len(header):
                raise LiveRejected("invalid_source_record", "A frozen source row differs from its header.")
            writer.writerow(row[position] for position in selected)
            count += 1
        return BoundTable(output.getvalue().encode(), count)
    except (UnicodeError, csv.Error, KeyError) as error:
        raise LiveRejected("invalid_source", "The frozen CSV could not be projected through the accepted bindings.") from error
