"""Contracts for generated analysis programs and their aggregate results."""

import ast
import math
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictInt, StrictStr, model_validator

from backend.analysis_run.contracts import Contract
from backend.analysis_run.policy import (
    MONTH_LABEL,
    CheckSpec,
    Name,
    Parameter,
    ResultMeasure,
    ResultSpec,
    ScientificPolicy,
    SolverCall,
)
from backend.analysis_run.policy_bindings import anchored_parameters, expand_anchored_labels

MAX_PROGRAM_CHARS = 36_000
FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]
CheckStatus = Literal["passed", "adverse", "inconclusive", "missing", "failure"]
_CHECK_FAILURE_STATUSES: tuple[CheckStatus, ...] = ("failure", "missing", "inconclusive", "adverse")
PROGRAM_LIBRARIES = frozenset({
    "collections", "decimal", "fractions", "functools", "itertools", "math", "operator", "statistics", "typing",
    "formulaic", "numpy", "pandas", "patsy", "scipy", "sklearn", "statsmodels",
})
_BLOCKED_NAMES = frozenset({
    "__builtins__", "__import__", "breakpoint", "compile", "delattr", "eval", "exec", "getattr",
    "globals", "help", "input", "locals", "open", "setattr", "vars",
})
_FILE_CALLS = frozenset({
    "dump", "dumps", "fromfile", "load", "loads", "memmap", "save", "savetxt", "savez", "savez_compressed",
    "to_csv", "to_excel", "to_feather", "to_hdf", "to_json", "to_parquet", "to_pickle", "to_sql",
})


type ProgramFailure = Literal[
    "invalid", "runtime_import", "unapproved_import", "fixtures", "blocked", "unchanged",
    "unexercised", "check_mismatch", "metric_mismatch",
]


class ProgramInvalid(ValueError):
    def __init__(self, detail: str, reason: ProgramFailure = "invalid", subject: str | None = None):
        super().__init__(detail)
        self.reason = reason
        self.subject = subject


class ProgramSubmission(Contract):
    source: Annotated[str, Field(min_length=1, max_length=MAX_PROGRAM_CHARS)]


class FixtureProgram(ProgramSubmission):
    """Generate synthetic tables to challenge the independent calculations."""


FixtureValue = StrictStr | StrictInt | FiniteNumber | StrictBool | None
FixtureRow = Annotated[list[FixtureValue], Field(min_length=1, max_length=64)]


class FixtureCase(Contract):
    id: Name
    rows: Annotated[list[FixtureRow], Field(min_length=1, max_length=300)]


class ReferenceSubmission(ProgramSubmission):
    cases: Annotated[list[FixtureCase], Field(min_length=2, max_length=28)] | None = None


def _imports_scipy_optimizer(tree: ast.Module) -> bool:
    scipy_aliases = {"scipy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name.startswith("scipy.optimize"):
                    return True
                if item.name == "scipy":
                    scipy_aliases.add(item.asname or item.name)
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("scipy.optimize"):
                return True
            if node.module == "scipy" and any(item.name == "optimize" for item in node.names):
                return True
    return any(
        isinstance(node, ast.Attribute) and node.attr == "optimize"
        and isinstance(node.value, ast.Name) and node.value.id in scipy_aliases
        for node in ast.walk(tree)
    )


def _qualified_calls(tree: ast.Module) -> dict[str, list[ast.Call]]:
    aliases: dict[str, str] = {}
    calls: dict[str, list[ast.Call]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                root = item.name.split(".", 1)[0]
                aliases[item.asname or root] = item.name if item.asname else root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for item in node.names:
                aliases[item.asname or item.name] = f"{node.module}.{item.name}"
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        value = node.func
        parts: list[str] = []
        while isinstance(value, ast.Attribute):
            parts.append(value.attr)
            value = value.value
        if isinstance(value, ast.Name) and value.id in aliases:
            path = ".".join([aliases[value.id], *reversed(parts)])
            calls.setdefault(path, []).append(node)
    return calls


def _literal(node: ast.expr | None) -> object:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        value = node.operand.value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return -value
    return None


def _solver_disagreements(call: ast.Call, solver: SolverCall) -> list[str]:
    keywords = {item.arg: item.value for item in call.keywords}
    discrepancies = []
    if None in keywords:
        discrepancies.append("pass the sealed keywords explicitly")
    if solver.algorithm is not None:
        method = _literal(keywords.get("method"))
        if not isinstance(method, str) or method.casefold() != solver.algorithm:
            discrepancies.append(f"method must be {solver.algorithm!r}")
    if solver.callable == "scipy.optimize.minimize":
        jacobian = keywords.get("jac")
        gradient = _literal(jacobian)
        if solver.objective_gradient == "analytic":
            if not isinstance(jacobian, (ast.Name, ast.Attribute, ast.Lambda)) and gradient is not True:
                discrepancies.append("jac must be an analytic callback or True for a joint value-and-gradient callable")
        elif solver.objective_gradient == "absolute_difference":
            if jacobian is not None and not (isinstance(jacobian, ast.Constant) and gradient is None):
                discrepancies.append("omit jac or pass jac=None for the sealed absolute finite differences")
        elif gradient != solver.objective_gradient:
            discrepancies.append(f"jac must be {solver.objective_gradient!r}")
    options = keywords.get("options")
    if options is not None and not isinstance(options, ast.Dict):
        discrepancies.append("options must be a literal dictionary")
    if isinstance(options, ast.Dict):
        for key, value in zip(options.keys, options.values, strict=True):
            label = _literal(key)
            if isinstance(label, str):
                keywords[f"options.{label}"] = value
            else:
                discrepancies.append("every options key must be a literal string")
    for control in solver.controls:
        actual = _literal(keywords.get(control.name))
        if control.kind == "decimal":
            matches = type(actual) in {float, int} and Decimal(str(actual)) == Decimal(str(control.value))
        else:
            matches = type(actual) is type(control.value) and actual == control.value
        if not matches:
            discrepancies.append(f"{control.name} must be the literal {control.value}")
    if solver.callable == "scipy.optimize.minimize":
        declared = {control.name for control in solver.controls}
        explicit = {key for key in keywords if key is not None and (key == "tol" or key.startswith("options."))}
        added = explicit - declared
        if added:
            discrepancies.append("remove undeclared controls " + ", ".join(sorted(added)))
    return discrepancies


def _checks_solver_success(call: ast.Call, parents: dict[ast.AST, ast.AST]) -> bool:
    assignment = parents[call]
    if isinstance(assignment, ast.Assign) and len(assignment.targets) == 1:
        target = assignment.targets[0]
    elif isinstance(assignment, ast.AnnAssign):
        target = assignment.target
    else:
        return False
    if not isinstance(target, ast.Name):
        return False
    scope: ast.AST = assignment
    while not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
        scope = parents[scope]
    return any(
        isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name)
        and item.value.id == target.id and item.attr == "success"
        for node in ast.walk(scope) if isinstance(node, (ast.If, ast.IfExp, ast.Assert))
        for item in ast.walk(node.test)
    )


def _validate_solver_calls(tree: ast.Module, recipes: list[SolverCall]) -> None:
    calls = _qualified_calls(tree)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for api in sorted({recipe.callable for recipe in recipes}):
        choices = [recipe for recipe in recipes if recipe.callable == api]
        if not calls.get(api):
            raise ProgramInvalid(f"Invoke the sealed public solver {api} directly.")
        for call in calls[api]:
            differences = min((_solver_disagreements(call, recipe) for recipe in choices), key=len)
            if differences:
                raise ProgramInvalid(
                    f"Solver call {api} at line {call.lineno} differs from the sealed algorithm or controls. "
                    + ". ".join(differences)
                    + "."
                )
            if api == "scipy.optimize.minimize" and not _checks_solver_success(call, parents):
                raise ProgramInvalid(
                    f"Solver call {api} at line {call.lineno} must check its result.success. "
                    "Assign the result, branch on its convergence, and apply the policy's failure rule "
                    "before using its coefficients."
                )



def _validate_hac_source(tree: ast.Module) -> None:
    requested: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        keywords = {item.arg: item.value for item in node.keywords}
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "get_robustcov_results"
                and "cov_kwds" in keywords):
            raise ProgramInvalid(
                f"HAC options at line {node.lineno} are nested in cov_kwds. "
                "Pass maxlags, kernel and use_correction directly to get_robustcov_results, "
                "or use fit(cov_type='HAC', cov_kwds=...) with the sealed values."
            )
        value = _literal(keywords.get("cov_type"))
        if isinstance(value, str):
            requested.add(value.upper())
    if requested.intersection({"HC0", "HC1", "HC2", "HC3"}) and "HAC" not in requested:
        raise ProgramInvalid(
            "The sealed covariance is HAC. Use its declared lag, kernel, and correction "
            "or compute the corresponding score autocovariances. HC covariance alone does not implement it."
        )


def validate_source(
    source: str, *, oracle: bool = False, fixtures: bool = False,
    library_roots: frozenset[str] = PROGRAM_LIBRARIES,
    policy: ScientificPolicy | None = None,
) -> None:
    """Check the analysis interface and dependencies before entering the enforcing sandbox."""
    if len(source.encode()) > MAX_PROGRAM_CHARS:
        raise ProgramInvalid("Program exceeds the bounded source size.")
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        location = f"line {error.lineno}" if error.lineno is not None else "the program"
        raise ProgramInvalid(f"Python syntax error at {location}: {error.msg}. Correct the source there.") from error
    except ValueError as error:
        raise ProgramInvalid("Return syntactically valid Python source with no Markdown fencing.") from error
    if (
        policy is not None and not any(step.method.optimization for step in policy.steps)
        and _imports_scipy_optimizer(tree)
    ):
        raise ProgramInvalid(
            "The sealed policy does not declare a numerical optimizer. Use its specified direct "
            "calculation, or revise the Design policy to seal the objective, solution rule and solver recipe."
        )
    if policy is not None:
        if any(check.requirement == "full_rank_design_matrix" for check in policy.checks):
            for api, calls in _qualified_calls(tree).items():
                if api.startswith("statsmodels.") and api.endswith(".add_constant"):
                    for call in calls:
                        option = next(
                            (arg.value for arg in call.keywords if arg.arg == "has_constant"),
                            call.args[2] if len(call.args) > 2 else None,
                        )
                        if _literal(option) != "add":
                            raise ProgramInvalid(
                                f"Statsmodels add_constant at line {call.lineno} must use has_constant='add' "
                                "when checking full rank. A constant predictor must not suppress the declared intercept. "
                                "Alternatively use an explicit intercept column and test the assembled matrix."
                            )
        covariances = {
            item.value for step in policy.steps for item in step.method.parameters
            if item.name == "serial_covariance" and item.kind == "text"
        }
        if covariances == {"hac"}:
            _validate_hac_source(tree)
        recipes = [recipe.solver for step in policy.steps
                   if (recipe := step.method.optimization) is not None and recipe.solver is not None]
        if recipes:
            _validate_solver_calls(tree, recipes)
    required_functions: dict[str, tuple[str, ...]] = (
        {"evaluate_reference": ("table",)} if oracle else {"run_step": ("step_id", "inputs", "parameters")}
    )
    if oracle and any(isinstance(node, ast.FunctionDef) and node.name == "evaluate_checks" for node in tree.body):
        required_functions["evaluate_checks"] = ("table",)
    if fixtures:
        required_functions["make_cases"] = ()
    for name, parameters in required_functions.items():
        matches = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
        if len(matches) != 1:
            raise ProgramInvalid(f"Define exactly one top-level {name} function.")
        args = matches[0].args
        if (
            tuple(arg.arg for arg in args.posonlyargs + args.args) != parameters
            or args.vararg or args.kwarg or args.kwonlyargs
        ):
            raise ProgramInvalid(f"Use {name}({', '.join(parameters)}).")
    allowed = PROGRAM_LIBRARIES & library_roots
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = {name.name.split(".", 1)[0] for name in node.names}
        elif isinstance(node, ast.ImportFrom):
            roots = {(node.module or "").split(".", 1)[0]} if not node.level else {""}
        else:
            roots = set()
        if not roots <= allowed:
            rejected = ", ".join(sorted(roots - allowed)) or "relative import"
            raise ProgramInvalid(f"Remove unapproved imports {rejected}. Use only approved libraries.", "unapproved_import")
        if isinstance(node, ast.ImportFrom) and any(
            item.name.startswith(("_", "read_")) or item.name in _FILE_CALLS for item in node.names
        ):
            raise ProgramInvalid("Import only public in-memory operations.")
        if isinstance(node, ast.Name) and node.id in _BLOCKED_NAMES:
            raise ProgramInvalid(
                f"The generated source uses {node.id}(). Use direct in-memory expressions and explicit public attributes."
            )
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr.startswith("read_") or node.attr in _FILE_CALLS
        ):
            raise ProgramInvalid("Use public in-memory operations. Files and data delivery belong to the runner.")


class ActualCheck(Contract):
    status: CheckStatus
    outcome: Name | None = None


class ResultCell(Contract):
    index: Annotated[list[str], Field(max_length=5)] = Field(default_factory=list)
    metrics: Annotated[dict[ResultMeasure, FiniteNumber], Field(min_length=1, max_length=10)]

    @model_validator(mode="after")
    def numeric(self) -> "ResultCell":
        for key, value in self.metrics.items():
            if not math.isfinite(value):
                raise ValueError("All reported measures must be finite.")
            if key in {"p_value", "confidence_level"} and not 0 <= value <= 1:
                raise ValueError("Reported probabilities must be between zero and one.")
            if key in {"standard_error", "degrees_of_freedom", "count"} and value < 0:
                raise ValueError("Reported sizes or standard errors cannot be negative.")
        lower, upper = self.metrics.get("lower"), self.metrics.get("upper")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("An interval requires ordered endpoints.")
        return self


class ProgramResult(Contract):
    source_rows: Annotated[int, Field(ge=0)]
    results: dict[Name, list[ResultCell]]
    checks: dict[Name, ActualCheck]


def validate_cells(spec: ResultSpec, cells: list[ResultCell]) -> None:
    expected = math.prod(len(dimension.indices) for dimension in spec.dimensions)
    if not 1 <= expected <= 1000 or len(cells) != expected:
        raise ProgramInvalid(f"Result {spec.id} must cover exactly the declared index combinations.")
    labels = [set(dimension.indices) for dimension in spec.dimensions]
    seen: set[tuple[str, ...]] = set()
    measures = set(spec.measures) if spec.measures is not None else None
    for cell in cells:
        index = tuple(cell.index)
        if index in seen or len(index) != len(labels) or any(
            key not in options for key, options in zip(index, labels, strict=True)
        ):
            raise ProgramInvalid(f"Result {spec.id} contains missing, duplicate, or foreign index labels.")
        if measures is not None and cell.metrics.keys() != measures:
            raise ProgramInvalid(f"Return exactly these measures for result {spec.id}: {', '.join(sorted(measures))}.")
        if (spec.inference and spec.inference.confidence_level is not None
                and "confidence_level" in cell.metrics and not math.isclose(
                    cell.metrics["confidence_level"], float(spec.inference.confidence_level), rel_tol=0, abs_tol=1e-12,
                )):
            raise ProgramInvalid(f"Result {spec.id} disagrees with its sealed inference confidence level.")
        seen.add(index)


def blocks_estimation(check: CheckSpec, status: CheckStatus) -> bool:
    if not check.required or status == "passed":
        return False
    if check.kind == "data_check":
        return True
    return {
        "missing": check.on_missing,
        "inconclusive": check.on_inconclusive,
        "failure": check.on_failure,
        "adverse": check.on_failure,
    }.get(status) == "data_feasibility_failure"


def blocking_statuses(check: CheckSpec) -> list[CheckStatus]:
    return [status for status in _CHECK_FAILURE_STATUSES if blocks_estimation(check, status)]


def feasibility_checks(policy: ScientificPolicy) -> list[CheckSpec]:
    return [check for check in policy.checks if blocking_statuses(check)]


def calendar_labels(policy: ScientificPolicy) -> list[str]:
    parameters = anchored_parameters(policy)
    return period_months(parameters[0]) if parameters else []


def period_months(periods: Parameter) -> list[str]:
    if periods.kind not in {"text_list", "month_span"}:
        return []
    labels = [str(label) for label in expand_anchored_labels(periods)]
    return labels if all(MONTH_LABEL.fullmatch(label) for label in labels) else []


def validate_result(policy: ScientificPolicy, result: ProgramResult, source_rows: int) -> None:
    """Validate only the aggregate surface that may leave the execution service."""
    if result.source_rows != source_rows:
        raise ProgramInvalid("The returned row count does not match the admitted data.")
    expected_checks = {check.id for check in policy.checks}
    if set(result.checks) != expected_checks:
        raise ProgramInvalid("The return must contain exactly these check IDs: " + ", ".join(sorted(expected_checks)) + ".")
    for check in policy.checks:
        observed = result.checks[check.id]
        if observed.status in {"passed", "adverse"}:
            outcomes = check.valid_outcomes
            if check.adverse_outcomes is not None:
                outcomes = check.adverse_outcomes if observed.status == "adverse" else [
                    value for value in outcomes if value not in check.adverse_outcomes
                ]
            if not outcomes:
                raise ProgramInvalid(f"Check {check.id} has no adverse outcome. Use failure with an empty outcome.")
            if observed.outcome not in outcomes:
                raise ProgramInvalid(
                    f"Check {check.id} with status {observed.status} must report one of these exact outcomes: "
                    + ", ".join(outcomes) + "."
                )
        elif observed.outcome is not None:
            raise ProgramInvalid(f"Check {check.id} must leave outcome empty when it cannot verify a declared outcome.")
    withheld = withheld_results(policy, result.checks)
    if len(withheld) == len(policy.results):
        if result.results:
            raise ProgramInvalid("A failed required feasibility check must withhold all estimates.")
        return
    expected_results = {spec.id for spec in policy.results} - withheld.keys()
    if set(result.results) != expected_results:
        raise ProgramInvalid("The return must contain exactly these result IDs: " + ", ".join(sorted(expected_results)) + ".")
    for spec in policy.results:
        if spec.id in expected_results:
            validate_cells(spec, result.results[spec.id])


def withheld_results(policy: ScientificPolicy, checks: dict[str, ActualCheck]) -> dict[str, list[str]]:
    blocked: dict[str, list[str]] = {}
    for check in policy.checks:
        if blocks_estimation(check, checks[check.id].status):
            affected = check.partial_release.withhold if check.partial_release else [r.id for r in policy.results]
            for identity in affected:
                blocked.setdefault(identity, []).append(check.id)
    return blocked
