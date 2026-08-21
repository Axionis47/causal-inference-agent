import csv
import io
import math
import re
from array import array
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from backend.datasets.ports import CsvRepresentation


@dataclass(frozen=True)
class CsvLimits:
    max_upload_bytes: int
    max_columns: int
    max_rows: int


@dataclass(frozen=True)
class CsvInfo:
    columns: tuple[str, ...]
    rows: int


_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def column_representations(content: bytes, columns: tuple[str, ...]) -> dict[str, CsvRepresentation]:
    """Return physical representations from frozen bytes without exposing cells or summaries."""
    rows = csv_rows(content)
    if tuple(next(rows, [])) != columns:
        raise OSError("The frozen CSV header differs from its column roster.")
    representations: dict[str, CsvRepresentation] = {}
    for row in rows:
        for name, value in zip(columns, row, strict=True):
            if not value or representations.get(name) == "text_required":
                continue
            token = value.strip()
            if not _NUMBER.fullmatch(token) or not math.isfinite(float(token)):
                representations[name] = "text_required"
            elif representations.get(name) != "number_or_text":
                try:
                    number = Decimal(token)
                    integer = -(2**63) <= number < 2**63 and number == number.to_integral_value()
                except InvalidOperation:
                    integer = False
                representations[name] = "numeric_compatible" if integer else "number_or_text"
    return representations


def csv_rows(content: bytes) -> Iterator[list[str]]:
    return csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)


class CsvPreview:
    """Index logical record boundaries, including quoted fields with embedded newlines."""

    def __init__(self, content: bytes):
        self.text = content.decode("utf-8-sig")
        stream = io.StringIO(self.text, newline="")
        # Entry zero is the end of the header and the start of the first data record.
        self.offsets = array("I", (stream.tell() for _ in csv.reader(stream, strict=True)))

    def rows(self, start: int, size: int) -> list[list[str]]:
        last = len(self.offsets) - 1
        if start >= last:
            return []
        page = self.text[self.offsets[start]:self.offsets[min(start + size, last)]]
        return list(csv.reader(io.StringIO(page, newline=""), strict=True))


def inspect_csv(content: bytes, limits: CsvLimits) -> CsvInfo:
    if not content:
        raise ValueError("Choose a nonempty CSV file.")
    if b"\x00" in content:
        raise ValueError("The file must be a UTF-8 CSV without NUL bytes.")
    try:
        reader = csv_rows(content)
        header = next(reader, [])
        if not header or any(not name.strip() for name in header):
            raise ValueError("Every column needs a nonempty header.")
        if len(set(header)) != len(header):
            raise ValueError("Column headers must be unique.")
        if len(header) > limits.max_columns:
            raise ValueError(f"The CSV may contain at most {limits.max_columns} columns.")
        count = 0
        for count, row in enumerate(reader, 1):
            if len(row) != len(header):
                raise ValueError(f"Record {count + 1} has {len(row)} fields; expected {len(header)}.")
            if count > limits.max_rows:
                raise ValueError(f"The CSV may contain at most {limits.max_rows:,} rows.")
        if not count:
            raise ValueError("The CSV needs at least one data row.")
        return CsvInfo(tuple(header), count)
    except (UnicodeError, csv.Error) as error:
        raise ValueError("Unable to read this file as a UTF-8 CSV.") from error
