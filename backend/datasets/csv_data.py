import csv
import io
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

from backend.config import settings


@dataclass(frozen=True)
class CsvInfo:
    columns: list[str]
    rows: int


CsvRepresentation = Literal["numeric_compatible", "number_or_text", "text_required"]
_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def column_representations(content: bytes, columns: tuple[str, ...]) -> dict[str, CsvRepresentation]:
    """Return physical representations from frozen bytes without exposing cells or summaries."""
    rows = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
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


def inspect_csv(content: bytes, filename: str) -> CsvInfo:
    limits = settings()
    if not filename.lower().endswith(".csv"):
        raise ValueError("Choose a .csv file.")
    if not content or len(content) > limits.max_upload_bytes:
        raise ValueError("Choose a nonempty CSV of at most 10 MB.")
    if b"\x00" in content:
        raise ValueError("The file must be a UTF-8 CSV without NUL bytes.")
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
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
        return CsvInfo(header, count)
    except (UnicodeError, csv.Error) as error:
        raise ValueError("Unable to read this file as a UTF-8 CSV.") from error
