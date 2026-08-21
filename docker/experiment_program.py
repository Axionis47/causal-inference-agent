"""Run a policy's exact step graph in the enforcing statistical sandbox."""

import importlib.util
import json
import math
import re
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd

WALD_DERIVED = frozenset({"statistic", "p_value", "lower", "upper", "confidence_level"})


class ContractFailure(ValueError):
    """A failure defined by the trusted driver rather than by generated source."""


def numpy_scalar(value):
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    raise TypeError("Expected an ordinary JSON value or a numerical NumPy scalar.")


def fixture_missing_values(cases):
    """Represent missing synthetic observations as JSON null."""
    if isinstance(cases, dict):
        for rows in cases.values():
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                for key, value in row.items():
                    if value is pd.NA or (isinstance(value, (float, np.floating)) and math.isnan(value)):
                        row[key] = None
    return cases


def load_program(bundle):
    spec = importlib.util.spec_from_file_location("analysis_program", bundle / "program.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ordered_steps(steps):
    pending = {step["id"]: step for step in steps}
    completed = set()
    while pending:
        step = next((step for step in pending.values() if set(step["depends_on"]) <= completed), None)
        if step is None:
            raise ContractFailure("Incomplete or cyclic step graph.")
        yield step
        completed.add(step["id"])
        del pending[step["id"]]


def failed_gate(check, observed):
    status = observed["status"]
    consequence = "failure" if status == "adverse" else status
    return check["required"] and status != "passed" and (
        check["kind"] == "data_check"
        or check.get(f"on_{consequence}") == "data_feasibility_failure"
    )



def withhold_diagnostics_after_data_failure(assigned, observed):
    if any(
        check["kind"] == "data_check" and check["id"] in observed
        and failed_gate(check, observed[check["id"]])
        for check in assigned
    ):
        for check in assigned:
            if check["kind"] != "data_check":
                observed[check["id"]] = {"status": "missing"}


def check_receipt(check, returned):
    if isinstance(returned, dict) and not set(returned) - {"status", "outcome"}:
        status = returned.get("status")
        outcome = returned.get("outcome")
        adverse = check.get("adverse_outcomes")
        if adverse is not None:
            if isinstance(outcome, str) and outcome in check["valid_outcomes"]:
                expected = "adverse" if outcome in adverse else "passed"
                if status is None or status == expected:
                    return {"status": expected, "outcome": outcome}
                raise ContractFailure(f"Check {check['id']} outcome {outcome} has policy status {expected}.")
            if outcome is not None or status in ("passed", "adverse"):
                raise ContractFailure(f"Check {check['id']} requires a declared outcome for a pass or an adverse finding.")
        if isinstance(status, str) and status in {"passed", "adverse", "inconclusive", "missing", "failure"}:
            return returned
    if check.get("adverse_outcomes") is not None:
        outcomes = ", ".join(check["valid_outcomes"])
        raise ContractFailure(
            f"Check {check['id']} must return an object with outcome set to one of {outcomes}, "
            "or a status of failure, missing, or inconclusive when appropriate. Keep other values in declared outputs."
        )
    raise ContractFailure(f"Check {check['id']} must return one declared status and its outcome.")


def exact_integer(value):
    if value == "":
        return None
    number = Decimal(value)
    if not number.is_finite() or not -(2**63) <= number < 2**63 or number != number.to_integral_value():
        raise ValueError("Expected a signed 64-bit integer.")
    return int(number)


def source_table(policy):
    table = pd.read_csv("/task/input/table.csv", dtype=str, keep_default_na=False)
    for binding in policy["data"]["bindings"]:
        name, kind = binding["id"], binding.get("value_type")
        if kind is None:
            continue
        if kind == "text":
            table[name] = table[name].mask(table[name].eq(""))
            continue
        try:
            if kind == "integer":
                values = pd.array([exact_integer(value) for value in table[name]], dtype="Int64")
                table[name] = values if values.isna().any() else values.astype("int64")
            else:
                empty = table[name].eq("")
                values = pd.to_numeric(table[name].mask(empty), errors="raise").astype("float64")
                if (~np.isfinite(values) & ~empty).any():
                    raise ValueError("Expected finite numbers.")
                table[name] = values
        except (ValueError, OverflowError, InvalidOperation) as error:
            raise ContractFailure(f"Input {name} contains a nonempty value outside its declared {kind} representation.") from error
    return table


def check_output_bindings(step, checks):
    check_outputs = [item["id"] for item in step["outputs"] if item["shape"] == "check"]
    if len(check_outputs) == len(checks) == 1:
        return {check_outputs[0]: next(iter(checks))}
    return {key: key for key in check_outputs if key in checks}


def result_cells(spec, value):
    wald = (spec.get("inference") or {}).get("wald") or {}
    if wald.get("reporting_transform"):
        value = deepcopy(value)
    if spec["dimensions"]:
        return value
    if isinstance(value, dict) and "metrics" in value:
        return [value]
    measures = set(spec.get("measures") or ())
    input_measures = measures - WALD_DERIVED if wald.get("reporting_transform") else measures
    if measures and isinstance(value, dict) and value.keys() in (input_measures, measures):
        return [{"metrics": value}]
    if measures and len(measures) == 1 and isinstance(value, (int, float, np.integer, np.floating)):
        if not isinstance(value, bool):
            return [{"metrics": {next(iter(measures)): value}}]
    return value


def check_finite_results(policy, results):
    for spec in policy["results"]:
        cells = results.get(spec["id"])
        if not isinstance(cells, list):
            continue
        for cell in cells:
            if not isinstance(cell, dict) or not isinstance(cell.get("metrics"), dict):
                continue
            metrics = cell["metrics"]
            declared = set(spec.get("measures") or ())
            for name in declared:
                value = metrics.get(name)
                if isinstance(value, (float, np.floating)) and not math.isfinite(value):
                    raise ContractFailure(f"Result {spec['id']} measure {name} is nonfinite. Verify input types and estimation support.")
            inference = spec.get("inference") or {}
            wald = inference.get("wald")
            inputs = declared - WALD_DERIVED if wald and wald.get("reporting_transform") else declared
            if wald and inputs <= metrics.keys():
                check_wald_arithmetic(spec["id"], inference, metrics, declared)


def check_wald_arithmetic(identity, inference, metrics, declared):
    from scipy.stats import norm, t

    wald = inference["wald"]
    standard_error = metrics["standard_error"]
    estimate = metrics["estimate"]
    if wald["reference"] == "student_t":
        degrees = metrics["degrees_of_freedom"]
        if degrees <= 0:
            raise ContractFailure(f"Result {identity} requires positive degrees of freedom for Student t.")
        reference = t(df=degrees)
    else:
        reference = norm
    if standard_error <= 0:
        raise ContractFailure(f"Result {identity} requires a positive standard error for its declared Wald inference.")
    expected = {}
    if declared & {"statistic", "p_value"}:
        statistic = (estimate - float(wald["null_value"])) / standard_error
        tail = inference["tails"]
        expected["statistic"] = statistic
        expected["p_value"] = {
            "two_sided": lambda: 2 * reference.sf(abs(statistic)),
            "upper": lambda: reference.sf(statistic),
            "lower": lambda: reference.cdf(statistic),
        }[tail]()
    if declared & {"lower", "upper"}:
        confidence = float(inference["confidence_level"])
        margin = float(reference.isf((1 - confidence) / 2)) * standard_error
        lower, upper = estimate - margin, estimate + margin
        if wald.get("reporting_transform") == "exponential":
            lower, upper = positive_exponential(identity, lower), positive_exponential(identity, upper)
        expected.update(lower=lower, upper=upper, confidence_level=confidence)
    mismatched = [name for name, number in expected.items() if name in metrics
                  and not math.isclose(number, metrics[name], rel_tol=1e-6, abs_tol=1e-9)]
    if mismatched:
        raise ContractFailure(
            f"Result {identity} disagrees with its sealed Wald arithmetic for {', '.join(mismatched)}. "
            "Use the fitted estimate, standard error, declared null, reference distribution, and tail or confidence level."
        )
    if wald.get("reporting_transform"):
        derived = {name: value for name, value in expected.items() if name in declared}
        if any(not math.isfinite(value) for value in derived.values()):
            raise ContractFailure(f"Result {identity} has nonfinite derived Wald measures.")
        metrics.update(derived)
    if wald.get("reporting_transform") == "exponential":
        ratio = positive_exponential(identity, estimate)
        transformed_error = ratio * standard_error
        if not math.isfinite(transformed_error) or transformed_error <= 0:
            raise ContractFailure(f"Result {identity} has a standard error outside the finite reporting scale.")
        metrics.update(estimate=ratio, standard_error=transformed_error)


def positive_exponential(identity, value):
    try:
        exponent = math.exp(value)
    except OverflowError as error:
        raise ContractFailure(f"Result {identity} exceeds the finite exponential reporting scale.") from error
    if not math.isfinite(exponent) or exponent <= 0:
        raise ContractFailure(f"Result {identity} exceeds the finite exponential reporting scale.")
    return exponent


def input_types(inputs):
    details = []
    for key, value in inputs.items():
        if isinstance(value, pd.DataFrame):
            dtypes = ", ".join(f"{column}: {dtype}" for column, dtype in value.dtypes.items())
            details.append(f"{key} is a DataFrame with {dtypes}")
        elif isinstance(value, pd.Series):
            details.append(f"{key} is a Series of {value.dtype}")
        else:
            details.append(f"{key} is {type(value).__name__}")
    return "; ".join(details)[:500]


def step_argument(item, values):
    reference = item["reference"]
    access = item.get("access")
    if access == "binding_name":
        return reference
    value = values[reference]
    if access in {"table_column", "table_column_name"}:
        label = item["column_name"]
        if not isinstance(value, pd.DataFrame) or label not in value or not isinstance(value[label], pd.Series):
            raise ContractFailure(f"Input {item['name']} needs exactly one column {label} in the declared table {reference}.")
        return label if access == "table_column_name" else value[label].copy(deep=True)
    return deepcopy(value)


def select_anchored_periods(policy, table):
    window = policy["data"].get("anchored_window")
    if window is None:
        return table, None
    check = next(item for item in policy["checks"] if item["id"] == window["check_id"])
    step = next(item for item in policy["steps"] if item["id"] == check["step_id"])
    parameters = {item["name"]: item["value"] for item in step["method"]["parameters"]}
    labels = window.get("resolved_period_labels") or parameters[window["labels_parameter"]]
    period = window["period_binding"]
    selected = table.loc[table[period].isin(labels)]
    units = window["unit_bindings"]
    roster_period = window.get("roster_period_parameter")
    fixed_units = None
    if roster_period is not None:
        roster = table.loc[table[period].eq(parameters[roster_period]), units].drop_duplicates()
        if roster.empty or (roster.isna() | roster.eq("")).to_numpy().any():
            selected = selected.iloc[:0]
        else:
            fixed_units = len(roster)
            roster_keys = pd.MultiIndex.from_frame(roster)
            selected_keys = pd.MultiIndex.from_frame(selected[units])
            selected = selected.loc[selected_keys.isin(roster_keys)]
    complete = selected[period].nunique() == len(labels)
    if complete and units:
        keys = selected[units]
        observed = selected.groupby(units, dropna=False, observed=True)[period].nunique()
        complete = (
            not (keys.isna() | keys.eq("")).to_numpy().any()
            and (fixed_units is None or len(observed) == fixed_units)
            and bool(observed.eq(len(labels)).all())
        )
    key_bindings = [*units, period]
    if (
        complete and check["requirement"] == "unique_complete_observation_keys"
        and set(key_bindings) == set(policy["data"]["unit_keys"])
    ):
        complete = not selected.duplicated(key_bindings).any()
    if complete:
        return selected.copy(), None
    return None, {
        "source_rows": len(table),
        "results": {},
        "checks": {
            item["id"]: {"status": "failure" if item["id"] == check["id"] else "missing"}
            for item in policy["checks"]
        },
    }


def global_failure(checks, observed):
    return any(not checks[key].get("partial_release") and failed_gate(checks[key], value)
               for key, value in observed.items() if key in checks)


def withheld_ids(policy, checks, observed):
    if global_failure(checks, observed):
        return {spec["id"] for spec in policy["results"]}
    return {identity for key, value in observed.items()
            if key in checks and failed_gate(checks[key], value)
            for identity in checks[key]["partial_release"]["withhold"]}


def run_policy(module, policy, table):
    source_rows = len(table)
    table, failure = select_anchored_periods(policy, table)
    if failure is not None:
        return failure
    values = {binding["id"]: table[binding["id"]] for binding in policy["data"]["bindings"]}
    views = policy["data"].get("source_views", [])
    if len(views) > 1 or policy["data"].get("joins"):
        raise ContractFailure("This run binds a single frozen source table. The policy requires linked sources.")
    if views:
        values[views[0]] = table
    checks = {check["id"]: check for check in policy["checks"]}
    consumed = {item["reference"] for step in policy["steps"] for item in step["inputs"]}
    consumed.update(spec["output_id"] for spec in policy["results"])
    observed = {}
    blocked = set()
    for step in ordered_steps(policy["steps"]):
        if blocked.intersection(step["depends_on"]):
            blocked.add(step["id"])
            continue
        assigned_checks = {key for key, check in checks.items() if check["step_id"] == step["id"]}
        inputs = {item["name"]: step_argument(item, values) for item in step["inputs"]}
        parameters = {item["name"]: item["value"] for item in step["method"]["parameters"]}
        try:
            returned = module.run_step(step["id"], inputs, parameters)
        except Exception as error:
            subject = f"Step {step['id']}"
            key = error.args[0] if isinstance(error, KeyError) and error.args else None
            known_key = isinstance(key, str) and key in {*table.columns, *inputs, *parameters}
            detail = f" Missing key: {key}. Declared input keys: {', '.join(inputs)}." if known_key else ""
            raise ContractFailure(
                f"{program_error(error, subject=subject)}{detail} Bound input types: {input_types(inputs)}."
            ) from None
        if returned is None:
            raise ContractFailure(
                f"Step {step['id']} returned None. Make every run_step branch reach a return "
                "with both outputs and checks, including branches with only one of them."
            )
        if not isinstance(returned, dict) or set(returned) != {"outputs", "checks"}:
            raise ContractFailure(f"Step {step['id']} must return separate outputs and checks objects.")
        new_checks, outputs = returned["checks"], returned["outputs"]
        output_bindings = check_output_bindings(step, assigned_checks)
        if not isinstance(new_checks, dict):
            raise ContractFailure(f"Step {step['id']} must return these check IDs: {', '.join(sorted(assigned_checks))}.")
        resolved = {
            key if key in assigned_checks else output_bindings.get(key, key): value
            for key, value in new_checks.items()
        }
        if len(resolved) != len(new_checks) or not resolved.keys() <= assigned_checks:
            raise ContractFailure(f"Step {step['id']} must return these check IDs: {', '.join(sorted(assigned_checks))}.")
        for key, returned_check in resolved.items():
            outcome = check_receipt(checks[key], returned_check)
            observed[key] = outcome
            if failed_gate(checks[key], outcome):
                blocked.add(step["id"])
        if resolved.keys() != assigned_checks and not any(
            observed[key]["status"] != "missing" and failed_gate(checks[key], observed[key])
            for key in resolved
        ):
            raise ContractFailure(f"Step {step['id']} must return these check IDs: {', '.join(sorted(assigned_checks))}.")
        if step["id"] in blocked:
            withhold_diagnostics_after_data_failure([checks[key] for key in assigned_checks], observed)
            if global_failure(checks, observed):
                break
            continue
        output_ids = {output["id"] for output in step["outputs"]}
        if isinstance(outputs, dict):
            outputs.update({output: observed[check] for output, check in output_bindings.items()})
        required = output_ids & consumed
        if not isinstance(outputs, dict) or not required <= outputs.keys() <= output_ids:
            raise ContractFailure(
                f"Step {step['id']} must return the consumed outputs: {', '.join(sorted(required))}. "
                f"Use only these declared output IDs: {', '.join(sorted(output_ids))}."
            )
        for output in step["outputs"]:
            columns = output.get("selectable_columns")
            if columns is None or output["id"] not in outputs:
                continue
            frame = outputs[output["id"]]
            if not isinstance(frame, pd.DataFrame) or any(
                column not in frame or not isinstance(frame[column], pd.Series) for column in columns
            ):
                raise ContractFailure(
                    f"Step {step['id']} must return {output['id']} as a DataFrame with uniquely selectable "
                    f"columns {', '.join(columns)}."
                )
        values.update(outputs)
    results = {}
    withheld = withheld_ids(policy, checks, observed)
    for spec in policy["results"]:
        if spec["id"] not in withheld:
            results[spec["id"]] = result_cells(spec, values[spec["output_id"]])
    check_finite_results(policy, results)
    return {
        "source_rows": source_rows,
        "results": results,
        "checks": {key: observed.get(key, {"status": "missing"}) for key in checks},
    }


def run_reference(module, policy, table):
    source_rows = len(table)
    table, failure = select_anchored_periods(policy, table)
    if failure is not None:
        return failure
    evaluate_checks = getattr(module, "evaluate_checks", None)
    if evaluate_checks is None:
        result = module.evaluate_reference(table)
    else:
        preflight = evaluate_checks(table)
        expected = {check["id"]: check for check in policy["checks"]}
        if not isinstance(preflight, dict) or not preflight.keys() <= expected.keys():
            raise ContractFailure("evaluate_checks must use the policy's exact check IDs.")
        absent = expected.keys() - preflight.keys()
        if absent:
            returned = {key: check_receipt(expected[key], value) for key, value in preflight.items()}
            if not any(receipt["status"] != "missing" and failed_gate(expected[key], receipt)
                       for key, receipt in returned.items()):
                raise ContractFailure("evaluate_checks must return every check unless an observed gate blocks the fit.")
            preflight = {**preflight, **{key: {"status": "missing"} for key in absent}}
        result = {"results": {}, "checks": preflight}
    if not isinstance(result, dict) or set(result) != {"results", "checks"}:
        raise ContractFailure("The reference must return only its aggregate results and checks.")
    checks = result["checks"]
    if isinstance(checks, dict):
        blocked = set()
        stop = False
        for step in ordered_steps(policy["steps"]):
            assigned = [check for check in policy["checks"] if check["step_id"] == step["id"] and check["id"] in checks]
            if stop or blocked.intersection(step["depends_on"]):
                blocked.add(step["id"])
                for check in assigned:
                    checks[check["id"]] = {"status": "missing"}
                continue
            for check in assigned:
                observed = check_receipt(check, checks[check["id"]])
                checks[check["id"]] = observed
                if failed_gate(check, observed):
                    blocked.add(step["id"])
                    stop |= not check.get("partial_release")
            if step["id"] in blocked:
                withhold_diagnostics_after_data_failure(assigned, checks)
        specs = {c["id"]: c for c in policy["checks"]}
        withheld = withheld_ids(policy, specs, checks)
        if len(withheld) == len(policy["results"]):
            result["results"] = {}
        elif evaluate_checks is not None:
            result["results"] = module.evaluate_reference(table)
            if not isinstance(result["results"], dict):
                raise ContractFailure("evaluate_reference must return a mapping keyed by ResultSpec.id.")
    if isinstance(result["results"], dict):
        for spec in policy["results"]:
            identity = spec["id"]
            if identity in result["results"]:
                result["results"][identity] = result_cells(spec, result["results"][identity])
        check_finite_results(policy, result["results"])
    result["source_rows"] = source_rows
    return result


def program_error(error, *, subject="The program"):
    location = ""
    frame = error.__traceback__
    while frame is not None:
        if frame.tb_frame.f_code.co_filename == "/task/input/bundle/program.py":
            location = f" Generated source line: {frame.tb_lineno}."
        frame = frame.tb_next
    name = getattr(error, "name", None)
    if isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,100}", name):
        return (f"{subject} raised {type(error).__name__} for {name}.{location} "
                "Check the exact field or library API against the declared inputs and pinned environment.")
    return (f"{subject} raised {type(error).__name__}.{location} "
            "Review the declared input types and the operation's feasibility conditions.")


def main():
    bundle = Path("/task/input/bundle")
    request = json.loads((bundle / "request.json").read_bytes())
    mode = request["mode"]
    try:
        module = load_program(bundle)
        if mode == "fixtures":
            result = fixture_missing_values(module.make_cases())
        else:
            table = source_table(request["policy"])
            if mode == "reference":
                result = run_reference(module, request["policy"], table)
            else:
                result = run_policy(module, request["policy"], table)
    except ContractFailure as error:
        result = {"contract_failure": str(error)}
    except Exception as error:
        result = {"contract_failure": program_error(error)}
        if isinstance(error, ImportError):
            result["import_unavailable"] = True
    try:
        output = json.dumps(result, allow_nan=False, default=numpy_scalar)
    except (ValueError, TypeError):
        label = "Synthetic fixture rows" if mode == "fixtures" else "Aggregates"
        result = {"contract_failure": f"{label} must use finite, JSON-compatible scalar numbers. Use None for missing fixture values."}
        output = json.dumps(result)
    Path("program-result.json").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
