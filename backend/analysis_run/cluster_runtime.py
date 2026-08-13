"""Fixed experiment runtime for uniform, fixed-count cluster randomization."""

import hashlib
import json
import os
import platform
import re
import sys
import sysconfig
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path
from typing import TypedDict, cast

CAPABILITY_ID = "cluster.uniform_fixed_count"
INTERFACE_REVISION = 1
ASSIGNMENT_LAW = "uniform_complete_fixed_count"
RECEIPT_TYPE = "experiment.cluster_uniform_fixed_count.v1"
MAX_ALLOCATIONS = 70
SUPPORTED_SHAPES = tuple((total, assigned) for total in range(4, 9) for assigned in range(2, total - 1))
MAX_REQUEST_BYTES = 64 * 1024 * 1024
MAX_DECIMAL_DIGITS = 1_000
MAX_DECIMAL_EXPONENT = 1_000
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,4})?\Z")


class RuntimeInputError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Ratio(TypedDict):
    numerator: int
    denominator: int


class Statistic(TypedDict):
    effect: Ratio
    p_value: Ratio


class Scope(TypedDict):
    source_rows: int
    eligible_rows: int
    excluded_rows: int
    cluster_count: int
    assigned_count: int
    eligible_membership_sha256: str


class Calculation(TypedDict):
    scope: Scope
    primary: Statistic
    placebo: Statistic


class Attestation(TypedDict):
    capability_id: str
    interface_revision: int
    operation_sha256: str
    runtime_sha256: str
    runtime: dict[str, object]


class Receipt(Calculation):
    receipt_type: str
    input_sha256: str
    operation_sha256: str
    runtime_sha256: str


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def implementation_sha256() -> str:
    return _file_sha256(Path(__file__))


def _library_tree_sha256(root: Path) -> str:
    if not root.is_dir():
        raise RuntimeError("The Python standard library is unavailable.")
    files = []
    for directory, children, names in os.walk(root):
        children[:] = [name for name in children if name not in {"__pycache__", "site-packages", "dist-packages"}]
        for name in names:
            path = Path(directory, name)
            if path.suffix in {".py", ".so", ".pyd"}:
                files.append((path.relative_to(root).as_posix(), _file_sha256(path)))
    return sha256(canonical_bytes(sorted(files)))


def manifest() -> Attestation:
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    platform_stdlib = Path(sysconfig.get_path("platstdlib")).resolve()
    link_library = Path(str(sysconfig.get_config_var("LIBDIR")), str(sysconfig.get_config_var("LDLIBRARY")))
    runtime: dict[str, object] = {
        "identity_revision": 1,
        "python": platform.python_version(),
        "implementation": sys.implementation.name,
        "platform": sys.platform,
        "architecture": platform.machine(),
        "interpreter_sha256": _file_sha256(Path(sys.executable).resolve()),
        "stdlib_sha256": _library_tree_sha256(stdlib),
        "platform_stdlib_sha256": None if platform_stdlib == stdlib else _library_tree_sha256(platform_stdlib),
        "python_library_sha256": _file_sha256(link_library) if link_library.is_file() else None,
    }
    return {
        "capability_id": CAPABILITY_ID,
        "interface_revision": INTERFACE_REVISION,
        "operation_sha256": implementation_sha256(),
        "runtime_sha256": sha256(canonical_bytes(runtime)),
        "runtime": runtime,
    }


def _object(value: object, required: set[str], optional: frozenset[str] = frozenset()) -> dict[str, object]:
    if not isinstance(value, dict) or not required <= value.keys() <= required | optional:
        raise RuntimeInputError("invalid_input", "The request does not match the declared interface fields.")
    return cast(dict[str, object], value)


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise RuntimeInputError("invalid_input", "Inventories and rows must be arrays.")
    return cast(list[object], value)


def _key(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeInputError("invalid_input", "Cluster and unit keys must be nonempty strings.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise RuntimeInputError("invalid_input", "Cluster and unit keys must be valid Unicode.") from error
    return value


def _decimal(value: object) -> Fraction:
    error = RuntimeInputError("invalid_decimal", "Each eligible response must be a supported finite decimal string.")
    if not isinstance(value, str) or not DECIMAL.fullmatch(value):
        raise error
    coefficient, _, exponent = value.lower().partition("e")
    if len(coefficient.lstrip("+-").replace(".", "")) > MAX_DECIMAL_DIGITS or (
        exponent and abs(int(exponent)) > MAX_DECIMAL_EXPONENT
    ):
        raise error
    return Fraction(Decimal(value))


def _test(means: dict[str, Fraction], assigned: tuple[str, ...]) -> Statistic:
    total = sum(means.values(), Fraction())
    treated_count = len(assigned)
    control_count = len(means) - treated_count

    def contrast(treated: tuple[str, ...]) -> Fraction:
        treated_sum = sum((means[cluster] for cluster in treated), Fraction())
        return treated_sum / treated_count - (total - treated_sum) / control_count

    observed = contrast(assigned)
    tail = sum(abs(contrast(treated)) >= abs(observed) for treated in combinations(means, treated_count))
    return {
        "effect": {"numerator": observed.numerator, "denominator": observed.denominator},
        "p_value": {"numerator": tail, "denominator": comb(len(means), treated_count)},
    }


def calculate(value: object) -> Calculation:
    request = _object(value, {"interface_revision", "assignment", "eligible_unit_keys", "rows"})
    if type(request["interface_revision"]) is not int or request["interface_revision"] != INTERFACE_REVISION:
        raise RuntimeInputError("unsupported_interface", "The worker does not support this interface revision.")
    assignment = _object(request["assignment"], {"law", "clusters", "assigned_count"})
    if assignment["law"] != ASSIGNMENT_LAW:
        raise RuntimeInputError("unsupported_assignment_law", "This operation requires uniform complete randomization.")
    inventory = [_key(key) for key in _array(assignment["clusters"])]
    clusters = set(inventory)
    if len(clusters) != len(inventory):
        raise RuntimeInputError("invalid_cluster_inventory", "The declared cluster inventory repeats a key.")
    assigned_count = assignment["assigned_count"]
    if type(assigned_count) is not int or (len(clusters), assigned_count) not in SUPPORTED_SHAPES:
        raise RuntimeInputError("unsupported_shape", "Cluster and assigned counts are outside the qualified profile.")

    roster = [_key(key) for key in _array(request["eligible_unit_keys"])]
    eligible = set(roster)
    if len(eligible) != len(roster):
        raise RuntimeInputError("duplicate_roster_key", "The declared eligible roster repeats a unit key.")

    rows = _array(request["rows"])
    observed_assignment: dict[str, bool] = {}
    membership: dict[str, tuple[str, bool]] = {}
    counts = dict.fromkeys(clusters, 0)
    outcomes = dict.fromkeys(clusters, Fraction())
    placebos = dict.fromkeys(clusters, Fraction())
    for item in rows:
        row = _object(item, {"unit_key", "cluster_id", "originally_assigned"}, frozenset({"outcome", "placebo"}))
        key, cluster = _key(row["unit_key"]), _key(row["cluster_id"])
        observed = row["originally_assigned"]
        if not isinstance(observed, bool):
            raise RuntimeInputError("invalid_input", "Original assignment must be a Boolean.")
        if cluster not in clusters:
            raise RuntimeInputError("undeclared_cluster", "A row refers to a cluster outside the declared inventory.")
        if observed_assignment.setdefault(cluster, observed) != observed:
            raise RuntimeInputError("inconsistent_assignment", "A cluster has contradictory original assignments.")
        if key not in eligible:
            continue
        if key in membership:
            raise RuntimeInputError("duplicate_eligible_unit", "An eligible unit has more than one response row.")
        if "outcome" not in row or "placebo" not in row:
            raise RuntimeInputError("missing_response", "An eligible row lacks a required outcome or placebo response.")
        membership[key] = (cluster, observed)
        counts[cluster] += 1
        outcomes[cluster] += _decimal(row["outcome"])
        placebos[cluster] += _decimal(row["placebo"])

    if any(count == 0 for count in counts.values()):
        raise RuntimeInputError("missing_cluster", "A declared cluster has no eligible response rows.")
    if eligible != membership.keys():
        raise RuntimeInputError("missing_eligible_unit", "A declared eligible unit has no response row.")
    assigned = tuple(cluster for cluster in sorted(clusters) if observed_assignment[cluster])
    if len(assigned) != assigned_count:
        raise RuntimeInputError("assignment_count_mismatch", "Original assignments differ from the declared assigned count.")

    return {
        "scope": {
            "source_rows": len(rows),
            "eligible_rows": len(membership),
            "excluded_rows": len(rows) - len(membership),
            "cluster_count": len(clusters),
            "assigned_count": assigned_count,
            "eligible_membership_sha256": sha256(
                canonical_bytes([(key, *membership[key]) for key in sorted(membership)])
            ),
        },
        "primary": _test({cluster: outcomes[cluster] / counts[cluster] for cluster in sorted(clusters)}, assigned),
        "placebo": _test({cluster: placebos[cluster] / counts[cluster] for cluster in sorted(clusters)}, assigned),
    }


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate fields are invalid.")
    return result


def _invalid_constant(_: str) -> object:
    raise ValueError("Nonfinite numbers are invalid.")


def run(raw: bytes) -> Receipt:
    if len(raw) > MAX_REQUEST_BYTES:
        raise RuntimeInputError("input_limit", "The request exceeds the runtime byte limit.")
    try:
        decoded = json.loads(raw.decode(), object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except (ValueError, RecursionError) as error:
        raise RuntimeInputError("invalid_input", "The request must be valid UTF-8 JSON with unique fields.") from error
    result = calculate(decoded)
    installed = manifest()
    return {
        **result,
        "receipt_type": RECEIPT_TYPE,
        "input_sha256": sha256(raw),
        "operation_sha256": installed["operation_sha256"],
        "runtime_sha256": installed["runtime_sha256"],
    }


def main() -> int:
    try:
        if sys.argv[1:] == ["manifest"]:
            output: object = manifest()
        elif sys.argv[1:] == ["run"]:
            output = run(sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1))
        else:
            raise RuntimeInputError("invalid_input", "Use the manifest or run command.")
    except RuntimeInputError as error:
        sys.stdout.buffer.write(canonical_bytes({"error": {"code": error.code, "message": str(error)}}) + b"\n")
        return 2
    sys.stdout.buffer.write(canonical_bytes(output) + b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
