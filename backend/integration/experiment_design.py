"""Durable delivery and trusted external adapters for outcome-blind Design."""

import json
import re
import subprocess
from collections import defaultdict
from collections.abc import Callable
from functools import cache, partial
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Any, TypedDict, cast
from uuid import UUID

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend import model_access
from backend.analysis_run.application import AnalysisRuns
from backend.analysis_run.contracts import DESIGN_SCOPES
from backend.analysis_run.design import RESPONSE_LIMIT_REPAIR, DesignController, output_allowance
from backend.analysis_run.design_contracts import (
    STEP_INPUT_REFERENCES,
    CodingEnvironment,
    CodingHandoff,
    CoverageReview,
    DesignDisposition,
    ScientificObjection,
    ScientificProposal,
    ScientificReview,
    WorkPlan,
    scientific_response_schema,
)
from backend.analysis_run.design_ports import DesignConflict, DesignProviderUnavailable
from backend.analysis_run.design_temporal import TemporalInspection
from backend.analysis_run.handoffs import Handoffs
from backend.analysis_run.policy import MAX_PARAMETER_ITEMS, NAME_PATTERN, Parameter
from backend.analysis_run.program_contracts import ReferenceSubmission
from backend.config import settings
from backend.datasets.csv_data import column_representations
from backend.db import engine
from backend.integration.analysis_run import ExperimentTransaction
from backend.integration.experiment_design_store import ExperimentDesignStore
from backend.models import DatasetVersion, ExperimentDesignState, ExperimentRun
from backend.storage import files


def _validation_hint(error: model_access.InvalidModelOutput, schema: type[BaseModel]) -> str:
    _, metrics = model_access.response_artifacts(error)
    if metrics.get("finish_reason") == "MAX_TOKENS":
        return RESPONSE_LIMIT_REPAIR
    allowed: set[str] = set()

    def fields(node: object) -> None:
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict):
                allowed.update(properties)
            for value in node.values():
                fields(value)
        elif isinstance(node, list):
            for value in node:
                fields(value)

    fields(schema.model_json_schema())
    try:
        faults = json.loads(str(error))
    except ValueError:
        return "Return one complete valid object matching the requested schema."
    if not isinstance(faults, list):
        return "Return one complete valid object matching the requested schema."
    hints = []
    identifier_fields = set()
    for fault in faults[:10]:
        if not isinstance(fault, dict):
            continue
        path = ".".join(
            str(part) if isinstance(part, int) or part in allowed else "<field>"
            for part in fault.get("loc", [])
            if isinstance(part, (int, str))
        ) or "<root>"
        kind = fault.get("type", "")
        if not isinstance(kind, str) or not re.fullmatch(r"[a-z_]{1,48}", kind):
            kind = "invalid_value"
        context = fault.get("ctx")
        maximum = next(
            (context[key] for key in ("max_length", "max_items") if isinstance(context.get(key), int)), None,
        ) if isinstance(context, dict) else None
        if maximum is not None:
            unit = "characters" if kind == "string_too_long" else "items"
            hints.append(f"{path} (use at most {maximum} {unit})")
        elif schema is ScientificProposal and ".method.parameters." in path and kind == "value_error":
            hints.append(
                f"{path} (match kind to the JSON value, using a decimal string for decimal and "
                "an array of correctly typed items for a list kind)"
            )
        elif schema is ScientificProposal and ".receipt_types." in path and kind == "string_pattern_mismatch":
            hints.append(f"{path} (use a lowercase receipt identifier, with no spaces)")
        else:
            hints.append(f"{path} ({kind})")
        if kind == "string_pattern_mismatch":
            identifier_fields.add(path)
    if not hints:
        return "Return a complete valid record."
    repair = "Return a complete record and correct: " + ", ".join(hints)
    if schema is ScientificProposal:
        if any(hint.startswith("policy.data.anchored_window.") for hint in hints):
            repair += (
                " Use the exact AnchoredWindow fields in the response schema and supply one calendar "
                "selector, month_span for a contiguous monthly window or period_labels for exact labels."
            )
        if any(path.endswith(".id") for path in identifier_fields):
            repair += ". Use lowercase identifiers starting with a letter, and update every reference to a renamed ID."
        if any(path.startswith("policy.data.bindings.") for path in identifier_fields):
            repair += " Copy each offered binding_id exactly for DataBinding.id."
        if any(path.endswith(".reference") for path in identifier_fields):
            repair += (
                ". Step references name declared bindings, source views, or predecessor outputs. "
                "Select a derived column through its table output and column_name. Put literal values in method parameters."
            )
    return repair


def _observed_tokens(value: object) -> int:
    _, metrics = model_access.response_artifacts(value)
    total = metrics.get("total_tokens")
    return total if isinstance(total, int) and total > 0 else 0


def _exact_integer(value: object) -> object:
    if isinstance(value, str) and re.fullmatch(r"0|-?[1-9][0-9]{0,18}", value):
        return int(value)
    return value


def _decode_method_parameters(step: dict[str, Any], resolve_column: Callable[[Any], Any]) -> None:
    method = step.get("method")
    parameters = method.get("parameters") if isinstance(method, dict) else None
    if not isinstance(parameters, list):
        return
    for item in parameters:
        if not isinstance(item, dict) or "value" not in item:
            continue
        kind, value = item.get("kind"), item["value"]
        if kind == "integer":
            item["value"] = _exact_integer(value)
        elif kind == "integer_list" and isinstance(value, list):
            item["value"] = [_exact_integer(part) for part in value]
        elif item.get("name") == "rank_varying_bindings" and kind == "text_list" and isinstance(value, list):
            item["value"] = [resolve_column(part) for part in value]


def _decode_anchored_literals(window: dict[str, Any], policy: dict[str, Any]) -> None:
    if "period_labels" not in window and "month_span" not in window:
        return
    if "period_labels" in window and "month_span" in window:
        raise ValueError("Provide one anchored calendar representation, either month_span or period_labels.")
    checks, steps = policy.get("checks"), policy.get("steps")
    if not isinstance(checks, list) or not isinstance(steps, list):
        raise ValueError("Attach anchored period labels to a required policy.checks entry with an existing step_id.")
    check = next((item for item in checks if isinstance(item, dict) and item.get("id") == window.get("check_id")), None)
    step = next((item for item in steps if isinstance(item, dict) and check and item.get("id") == check.get("step_id")), None)
    if check is None:
        raise ValueError("Attach anchored period labels using anchored_window.check_id from policy.checks[].id. A step or output ID does not select a check.")
    if step is None or not isinstance(method := step.get("method"), dict):
        raise ValueError("Attach anchored period labels using a check whose step_id copies an exact policy.steps[].id.")
    span = window.pop("month_span", None)
    labels = window.pop("period_labels", span)
    if span is None and isinstance(labels, list) and len(labels) > MAX_PARAMETER_ITEMS:
        raise ValueError(
            f"Attach anchored period labels with at most {MAX_PARAMETER_ITEMS} exact periods. "
            "For a contiguous monthly window, use the exact inclusive month_span endpoints instead."
        )
    roster = window.pop("roster_period", None)
    binding = next((item for item in policy["data"]["bindings"]
                    if isinstance(item, dict) and item.get("id") == window.get("period_binding")), None)
    value_type = binding.get("value_type") if binding else None
    if isinstance(labels, list) and value_type == "integer":
        labels = [_exact_integer(value) for value in labels]
        roster = _exact_integer(roster)
    elif isinstance(labels, list) and value_type == "text":
        labels = [str(value) if type(value) is int else value for value in labels]
        if type(roster) is int:
            roster = str(roster)
    scalar_kind = "integer" if isinstance(labels, list) and all(type(item) is int for item in labels) else "text"
    parameters = method.setdefault("parameters", [])
    if not isinstance(parameters, list) or any(not isinstance(item, dict) for item in parameters):
        raise ValueError("Return the anchored check step's method parameters as a list of typed records.")

    def add(field: str, default_name: str, kind: str, value: object) -> None:
        name = window.get(field) or default_name
        item = Parameter.model_validate({"name": name, "kind": kind, "value": value})
        present = [index for index, parameter in enumerate(parameters) if parameter.get("name") == name]
        if len(present) > 1:
            raise ValueError(f"Declare the anchored check parameter {item.name} at most once.")
        serialized = item.model_dump(mode="json")
        if not present:
            parameters.append(serialized)
        else:
            index = present[0]
            other = Parameter.model_validate(parameters[index])
            if other.kind == item.kind and item.kind.endswith("_list") and other.value == []:
                parameters[index] = serialized
            elif other != item:
                raise ValueError(
                    f"The anchored value for {item.name} differs from its declared check parameter. "
                    "Supply the value once in anchored_window, or repeat the same typed value."
                )
        window[field] = name

    add("labels_parameter", "anchored_period_labels", "month_span" if span is not None else f"{scalar_kind}_list", labels)
    if roster is not None:
        add("roster_period_parameter", "anchored_roster_period", scalar_kind, roster)


def _decode_policy_bindings(
    raw: dict[str, Any], offered: dict[str, str], labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    policy = raw.get("policy")
    if not isinstance(policy, dict):
        return raw
    data = policy.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("bindings"), list):
        return raw
    aliases: dict[str, list[str]] = defaultdict(list)
    identities = {alias: identity for identity, alias in offered.items()}
    if labels:
        identities = {**labels, **identities}
    for item in data["bindings"]:
        if not isinstance(item, dict):
            continue
        identity, alias = item.get("column_id"), item.get("id")
        if isinstance(identity, str) and identity in identities:
            identity = item["column_id"] = identities[identity]
        if identity is None:
            if not isinstance(alias, str) or alias not in identities:
                raise ValueError("Use the exact DataBinding.id from offered column_bindings. Do not invent a binding alias.")
            identity = item["column_id"] = identities[alias]
        if not isinstance(identity, str) or identity not in offered or not isinstance(alias, str):
            continue
        normalized = offered[identity] if alias == identity or re.fullmatch(NAME_PATTERN, alias) is None else alias
        item["id"] = normalized
        references = {identity, alias, offered[identity]}
        references.update(label for label, column in (labels or {}).items() if column == identity)
        for reference in references:
            aliases[reference].append(normalized)
    exact = {identity: matches[0] for identity, matches in aliases.items() if len(matches) == 1}

    def resolve(value: Any) -> Any:
        return exact.get(value, value) if isinstance(value, str) else value

    steps = policy.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if isinstance(step, dict):
                _decode_method_parameters(step, resolve)
    if isinstance(window := data.get("anchored_window"), dict):
        window["period_binding"] = resolve(window.get("period_binding"))
        if isinstance(units := window.get("unit_bindings"), list):
            window["unit_bindings"] = [resolve(value) for value in units]
        _decode_anchored_literals(window, policy)
    unit_keys = data.get("unit_keys")
    if isinstance(unit_keys, list):
        data["unit_keys"] = [resolve(value) for value in unit_keys]
    joins = data.get("joins")
    if isinstance(joins, list):
        for join in joins:
            if isinstance(join, dict) and isinstance(join.get("key_bindings"), list):
                join["key_bindings"] = [resolve(value) for value in join["key_bindings"]]
    if isinstance(steps, list):
        table_refs = set(value for value in data.get("source_views", []) if isinstance(value, str))
        column_refs = set(exact.values())
        outputs = {
            item["id"]: item.get("shape")
            for step in steps if isinstance(step, dict) and isinstance(step.get("outputs"), list)
            for item in step["outputs"] if isinstance(item, dict) and isinstance(item.get("id"), str)
        }
        table_outputs = {key for key, kind in outputs.items() if kind == "data"}
        table_values = table_refs | table_outputs
        qualified = {
            f"{step['id']}.{item['id']}": item["id"]
            for step in steps if isinstance(step, dict) and isinstance(step.get("id"), str)
            and isinstance(step.get("outputs"), list)
            for item in step["outputs"] if isinstance(item, dict) and isinstance(item.get("id"), str)
        }
        refs = {
            "table": table_values, "column_values": column_refs, "column_label": column_refs, "output": set(outputs),
            "table_column": table_values, "table_column_label": table_values,
        }
        selectors = {"column_label": "binding_name", "table_column": "table_column", "table_column_label": "table_column_name"}
        for step in steps:
            if not isinstance(step, dict) or not isinstance(step.get("inputs"), list):
                continue
            for item in step["inputs"]:
                if isinstance(item, dict) and isinstance(kind := item.get("kind"), str):
                    selector = STEP_INPUT_REFERENCES.get(kind)
                    if selector is not None and selector in item:
                        if "reference" in item and item["reference"] != item[selector]:
                            raise ValueError("Use table for a source view and copy only one reference for each step input.")
                        item["reference"] = item.pop(selector)
                if isinstance(item, dict) and "reference" in item:
                    reference = item["reference"] = resolve(item["reference"])
                    if "kind" not in item:
                        continue
                    kind = item.pop("kind")
                    if isinstance(reference, str):
                        reference = item["reference"] = qualified.get(reference, reference)
                    if (
                        isinstance(kind, str) and kind in {"table_column", "table_column_label"}
                        and isinstance(reference, str) and reference not in table_values
                    ):
                        prefixes = [name for name in table_values if reference.startswith(name + ".")]
                        if prefixes:
                            table = max(prefixes, key=len)
                            selected = reference[len(table) + 1:]
                            if selected and item.get("column_name") in (None, selected):
                                item["column_name"] = selected
                                reference = item["reference"] = table
                    if isinstance(reference, str) and reference in table_values and item.get("column_name"):
                        kind = {"column_values": "table_column", "column_label": "table_column_label"}.get(kind, kind) if isinstance(kind, str) else kind
                    if (
                        isinstance(kind, str) and kind in {"table_column", "table_column_label"}
                        and isinstance(reference, str) and reference in column_refs
                        and (not item.get("column_name") or resolve(item["column_name"]) == reference)
                    ):
                        kind = "column_values" if kind == "table_column" else "column_label"
                        item.pop("column_name", None)
                    if not isinstance(kind, str) or kind not in refs:
                        raise ValueError("Use table for a source view or table output, column_values or column_label for a bound column, or output for a predecessor output.")
                    if not isinstance(reference, str) or reference not in refs[kind]:
                        role = item.get("name", "")
                        if not isinstance(role, str) or re.fullmatch(NAME_PATTERN, role) is None:
                            role = "input"
                        allowed = ", ".join(sorted(ref for ref in refs[kind] if re.fullmatch(NAME_PATTERN, ref))[:8])
                        raise ValueError(f"Use table for a source view or table output, column_values or column_label for a bound column, or output for a predecessor output. Input {role} of kind {kind} needs one of: {allowed or 'none declared'}.")
                    item["access"] = selectors.get(kind)
    return raw


def _decode_coverage(
    raw: dict[str, Any], columns: dict[str, str], labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    entries = raw.get("dispositions")
    if not isinstance(entries, dict) or entries.keys() != columns.keys():
        raise ValueError("Return exactly one column disposition for each inventory review_key.")
    aliases = labels or {}
    selector_pattern = re.compile(r"\b(?:" + "|".join(re.escape(key) for key in aliases) + r")\b") if aliases else None

    def name_columns(value: object) -> object:
        if isinstance(value, str) and selector_pattern is not None:
            return selector_pattern.sub(lambda match: aliases[match[0]], value)
        return value

    reasons = name_columns(raw.get("reason"))
    by_disposition: dict[str, list[str]] = defaultdict(list)
    for key, column in columns.items():
        value = entries[key]
        if not isinstance(value, str):
            raise ValueError("Return exactly one column disposition for each inventory review_key.")
        by_disposition[value].append(column)
    supplied = raw.get("synthesis_updates", [])
    if not isinstance(supplied, list):
        raise ValueError("Return synthesis_updates as an array.")
    updates = []
    for item in supplied:
        keys = item.get("column_ids") if isinstance(item, dict) else None
        if not isinstance(keys, list) or any(not isinstance(key, str) or key not in columns for key in keys):
            raise ValueError("Use only current inventory review_key values in synthesis_updates.column_ids.")
        updates.append({
            **item, "column_ids": [columns[key] for key in keys],
            "statement": name_columns(item.get("statement")),
        })
    return {
        "groups": [{"disposition": value, "column_ids": ids, "reason": reasons}
                   for value, ids in by_disposition.items()],
        "synthesis_updates": updates,
    }


def _scope_temporal_transport(schema: dict[str, Any], kind: object) -> None:
    """Project the inquiry schema to the exact capability exposed by the current work item."""
    definitions = schema["$defs"]
    plan = definitions.get("WorkPlan", schema)
    if kind not in ("common", "staggered"):
        plan["properties"].pop("temporal_checks", None)
        definitions.pop("TemporalRequest", None)
        return
    request = definitions["TemporalRequest"]["properties"]
    timeline = {"type": "object", "required": ["name"],
                "properties": {"name": {"type": "string", "enum": ["inspect_timeline"]}, "offset": request["offset"]}}
    required = ["name", "start", "end"]
    history = {name: request[name] for name in ("start", "end")}
    history["name"] = {"type": "string", "enum": ["inspect_pre_treatment"]}
    if kind == "staggered":
        required.append("focal_cohort")
        history.update(focal_cohort=request["focal_cohort"], cohorts=request["cohorts"])
    for name in required[1:]:
        history[name] = next(option for option in request[name]["anyOf"] if option.get("type") == "string")
    definitions["TemporalRequest"] = {"anyOf": [
        timeline, {"type": "object", "required": required, "properties": history},
    ]}


def _scope_review_transport(schema: dict[str, Any], payload: dict[str, object]) -> None:
    """Keep each verdict's supporting fields within that verdict's contract."""
    fields = schema.pop("properties")
    schema.pop("required")
    schema.pop("type")
    schema["anyOf"] = [
        {"type": "object", "required": ["action", "summary", support], "properties": {
            "action": {"type": "string", "enum": [action]},
            "summary": fields["summary"],
            support: schema_field,
        }}
        for action, support, schema_field in (
            ("accept", "assessments", fields["assessments"]),
            ("material_objection", "objections", fields["objections"]),
            ("evidence_needed", "followup", {"$ref": "#/$defs/WorkPlan"}),
            ("unresolved", "limitation_evidence_keys", fields["limitation_evidence_keys"]),
        )
    ]
    if payload.get("review_mode") == "challenge":
        acceptance = schema["anyOf"][0]
        acceptance["required"].remove("assessments")
        acceptance["required"].append("scientific_checks")
        acceptance["properties"].pop("assessments")
        acceptance["properties"]["scientific_checks"] = {"$ref": "#/$defs/ScientificChecks"}
        schema["$defs"].pop("MaterialAssessment", None)
        return
    schema["$defs"].pop("ScientificChecks", None)
    assumptions = payload.get("review_conditional_claim_ids")
    if not isinstance(assumptions, list):
        return
    assessment = schema["$defs"]["MaterialAssessment"]["properties"]
    assessment["status"] = {"type": "string", "enum": ["resolved", "conditional"] if assumptions else ["resolved"]}


class VertexDesign:
    def ask[T: BaseModel](
        self, schema: type[T], instruction: str, payload: dict[str, object], *, max_output_tokens: int | None = None,
    ) -> T:
        choices: dict[str, list[str]] = {}
        aliases = payload.get("allowed_evidence_handles")
        if isinstance(aliases, list):
            handles = [value for value in aliases if isinstance(value, str)]
            choices.update(evidence_key=handles, evidence_keys=handles, limitation_evidence_keys=handles)
        decision_ids = payload.get("allowed_decision_ids")
        if isinstance(decision_ids, list):
            choices["decision_ids"] = [value for value in decision_ids if isinstance(value, str)]
        claim_ids = payload.get("review_claim_ids")
        if schema is ScientificReview and isinstance(claim_ids, list):
            choices["claim_ids"] = [value for value in claim_ids if isinstance(value, str)]
        inventory = payload.get("inventory")
        coverage_columns: dict[str, str] = {}
        coverage_labels: dict[str, str] = {}
        if schema is CoverageReview and isinstance(inventory, list):
            source_labels = [row["label"] for row in inventory if isinstance(row.get("label"), str)]
            prefix = "c"
            while any(re.search(rf"\b{prefix}[1-9]\d*\b", label) for label in source_labels):
                prefix = f"review_{prefix}"
            keyed = [
                {**row, "review_key": f"{prefix}{index}"}
                for index, row in enumerate(inventory, 1)
            ]
            coverage_columns = {row["review_key"]: row["id"] for row in keyed}
            coverage_labels = {row["review_key"]: row["label"] for row in keyed if isinstance(row.get("label"), str)}
            payload = {**payload, "inventory": keyed}
        offered = {}
        unique_labels = {}
        column_bindings = payload.get("column_bindings")
        if schema is ScientificProposal and isinstance(column_bindings, list):
            offered = {item["id"]: item["binding_id"] for item in column_bindings}
            label_counts: dict[str, list[str]] = defaultdict(list)
            for item in column_bindings:
                if isinstance(label := item.get("label"), str) and label != "[Withheld]":
                    label_counts[label].append(item["id"])
            unique_labels = {label: ids[0] for label, ids in label_counts.items() if len(ids) == 1}
        menu = payload.get("offered_scopes")
        if isinstance(menu, list):
            choices["scope_handles"] = [
                str(item["handle"]) for item in menu if isinstance(item, dict) and "handle" in item
            ]
        transport: dict[str, Any] = scientific_response_schema() if schema is ScientificProposal else schema.model_json_schema()
        decode: Callable[[dict[str, Any]], dict[str, Any]] | None = None
        if schema is ScientificProposal:
            choices["column_id"] = list(offered.values())
            decode = partial(_decode_policy_bindings, offered=offered, labels=unique_labels)
        elif schema is CoverageReview:
            updates = transport["properties"]["synthesis_updates"]
            update_definition = transport["$defs"]["SynthesisUpdate"]
            update_definition["properties"]["column_ids"]["items"] = {
                "type": "string", "enum": list(coverage_columns),
            }
            transport = {
                "$defs": {"SynthesisUpdate": update_definition},
                "type": "object", "required": ["dispositions", "reason", "synthesis_updates"],
                "properties": {
                    "dispositions": {
                        "type": "object", "required": list(coverage_columns),
                        "properties": {
                            key: {"type": "string", "enum": ["relevant", "unused", "unresolved"]}
                            for key in coverage_columns
                        },
                    },
                    "reason": {"type": "string"},
                    "synthesis_updates": updates,
                },
            }
            instruction += (
                "\nUse the exact review_key for each disposition and for each synthesis_updates.column_ids value. "
                "Give one concise reason describing the classification. Use actual column labels in prose, "
                "including synthesis statements. Review keys are temporary selectors for this page."
            )
            decode = partial(_decode_coverage, columns=coverage_columns, labels=coverage_labels)
        if schema is ReferenceSubmission:
            transport["properties"].pop("cases", None)
        if schema is ScientificReview:
            for field in ("needs_anchored_periods", "needs_anchored_roster"):
                transport["properties"].pop(field, None)
        if schema in (WorkPlan, ScientificReview):
            inspection = payload.get("temporal_inspection")
            _scope_temporal_transport(transport, inspection.get("kind") if isinstance(inspection, dict) else None)
        if schema is ScientificReview:
            _scope_review_transport(transport, payload)
        raw_schema = model_access.encode_schema(
            transport,
            choices={name: values for name, values in choices.items() if len(values) <= 24},
            schema_format="response_json_schema",
        )
        if schema is CoverageReview:
            # This bounded work item has two small list limits. Preserve them on
            # the provider wire as well as validating the accepted model output.
            raw_schema["properties"]["synthesis_updates"]["maxItems"] = updates["maxItems"]
            raw_schema["$defs"]["SynthesisUpdate"]["properties"]["column_ids"]["maxItems"] = (
                update_definition["properties"]["column_ids"]["maxItems"]
            )
        model = settings().gemini_model
        if not model_access.supports_thinking_level(model):
            raise DesignProviderUnavailable("Experiment Analysis requires Gemini 3.8 Flash with reasoning enabled.")
        allowance = max_output_tokens or output_allowance(schema, payload)
        try:
            return cast(T, model_access.structured(model_access.prepare(
                schema, instruction, payload, model, max_output_tokens=allowance,
                schema_format="response_json_schema", encoded_schema=raw_schema,
                reference_decoder=decode, thinking_level="MEDIUM",
            )))
        except model_access.InvalidModelOutput as error:
            raise DesignProviderUnavailable(_validation_hint(error, schema), _observed_tokens(error)) from None
        except model_access.ProviderResponseError as error:
            _, metrics = model_access.response_artifacts(error)
            if metrics.get("finish_reason") == "MAX_TOKENS":
                raise DesignProviderUnavailable(RESPONSE_LIMIT_REPAIR, _observed_tokens(error)) from None
            reason = str(error)
            hint = reason.removeprefix("Invalid reference selection: ") if reason.startswith(
                "Invalid reference selection: Use table for"
            ) else "Return one complete object matching the requested schema."
            if reason.startswith((
                "Invalid reference selection: Return exactly one column disposition",
                "Invalid reference selection: Use the exact DataBinding.id",
                "Invalid reference selection: Use only current inventory review_key values",
                "Invalid reference selection: Attach anchored period labels",
                "Invalid reference selection: Provide one anchored calendar representation",
                "Invalid reference selection: The anchored value for ",
                "Invalid reference selection: Declare the anchored check parameter ",
            )):
                hint = reason.removeprefix("Invalid reference selection: ")
            raise DesignProviderUnavailable(hint, _observed_tokens(error)) from None
        except Exception:
            # Provider payloads and exception text are not admitted evidence.
            raise DesignProviderUnavailable("The Design model did not return a usable response.") from None


class ReadOnlyMetadataBash:
    """Run fixed probes on admitted identifiers, with no rows or filesystem input."""

    _scripts = {
        "distinct_metadata_keys": 'seen=(); while IFS= read -r k; do '
        'for prior in "${seen[@]}"; do [[ "$k" != "$prior" ]] || exit 3; done; seen+=("$k"); done',
        "stable_column_id_format": 'while IFS= read -r k; do '
        '[[ "$k" =~ ^[[:xdigit:]]{32}$ ]] || exit 3; done',
    }

    def run(self, name: str, keys: list[str]) -> str:
        if (name not in self._scripts or not keys
            or any(re.fullmatch(r"[a-zA-Z0-9._:-]{1,250}", key) is None for key in keys)):
            raise OSError("The metadata probe is not available for this input.")
        try:
            completed = subprocess.run(
                ["bash", "--noprofile", "--norc", "-c", self._scripts[name]],
                input="\n".join(keys) + "\n", text=True, capture_output=True,
                cwd=Path("/"), env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}, timeout=3, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise OSError("The isolated metadata probe did not complete.") from None
        if completed.returncode not in {0, 3}:
            raise OSError("The isolated metadata probe could not verify the requested identifiers.")
        result = "passed" if completed.returncode == 0 else "failed"
        return f"{name}: {result} for {len(keys)} exact metadata identities."


class WorkflowState(TypedDict):
    phase: str


def _graph(controller: DesignController, store: ExperimentDesignStore, identity: UUID) -> None:
    completed = 0

    def advance(state: WorkflowState) -> dict[str, str]:
        nonlocal completed
        current = store.checkpoint(identity)
        if current is None:
            return {"phase": "stopped"}
        version, checkpoint = current
        if completed >= 64:
            store.save(controller.run, version, checkpoint, "Queued the next Design delivery.", resume=True)
            return {"phase": "yielded"}
        if completed and controller.continue_later(version, checkpoint):
            return {"phase": "yielded"}
        completed += 1
        return {"phase": controller.advance(version, checkpoint)}

    def phase(state: WorkflowState) -> str:
        current = state["phase"]
        return END if current in {"accepted", "stopped", "yielded"} else current

    scheduled = (
        "coverage", "skeptic_plan", "author_plan", "proposal", "critique", "reconsider", "seal",
    )
    graph = StateGraph(WorkflowState)
    # Graph state is a dispatch cursor only. Each completed node and provider
    # reservation commits to the application journal before the next node.
    possible = [*scheduled, END]
    graph.add_conditional_edges(START, phase, possible)
    for name in scheduled:
        graph.add_node(name, advance, input_schema=WorkflowState)
        graph.add_conditional_edges(name, phase, possible)
    current = store.checkpoint(identity)
    if current:
        graph.compile().invoke({"phase": current[1].phase}, {"recursion_limit": 155})


def process(identity: UUID, delivery_id: int | None = None) -> None:
    app = AnalysisRuns()
    deadline = monotonic() + settings().experiment_design_slice_seconds
    key = int.from_bytes(identity.bytes[:4], "big", signed=True)
    with engine().connect().execution_options(isolation_level="AUTOCOMMIT") as guard:
        got_lock = guard.scalar(text("select pg_try_advisory_lock(1730219, :id)"), {"id": key})
        if not got_lock:
            raise DesignConflict("An earlier worker still owns this Design Run.")
        try:
            with Session(engine()) as db:
                row = db.get(ExperimentRun, identity)
                if row is None or row.capability_scope not in DESIGN_SCOPES:
                    return
                store = ExperimentDesignStore(db)
                current = store.checkpoint(identity)
                if current is None or (delivery_id is not None and current[1].active_delivery_id != delivery_id):
                    return
                transaction = ExperimentTransaction(db, files())
                run = app.owned_record(transaction, row.owner_id, identity)
                selected = app.frozen_inputs(transaction, run.owner_id, run)
                dataset = db.get(DatasetVersion, selected.version.id)
                assert dataset is not None
                read_csv = cache(partial(transaction.storage.read, dataset.storage_key, selected.version.sha256))
                controller = DesignController(
                    store, VertexDesign(), ReadOnlyMetadataBash(), run, selected,
                    lambda query: app.evidence(transaction, run.owner_id, identity, "design", query),
                    should_yield=lambda: monotonic() >= deadline,
                    token_ceiling=settings().experiment_design_token_ceiling,
                    observed_tokens=_observed_tokens,
                    column_storage=cache(lambda: column_representations(
                        read_csv(),
                        selected.version.column_names,
                    )),
                    temporal_inspection=TemporalInspection.from_frozen(selected, read_csv),
                )
                _graph(controller, store, identity)
        finally:
            guard.execute(text("select pg_advisory_unlock(1730219, :id)"), {"id": key})


def read_coding_handoff(
    owner: UUID, identity: UUID, *, expected_revision: int, expected_digest: str,
) -> CodingHandoff:
    """Give Coding the exact sealed science and the platform's fixed library lock."""
    with Session(engine()) as db:
        transaction = ExperimentTransaction(db, files())
        run = AnalysisRuns().owned_record(transaction, owner, identity)
        frozen = AnalysisRuns().frozen_inputs(transaction, owner, run)
        policy = Handoffs().read_handoff(
            ExperimentDesignStore(db), run, expected_revision=expected_revision, expected_digest=expected_digest,
        )

    return CodingHandoff(
        policy=policy, environment=fixed_environment(),
        column_names={item.column_id: item.name for item in frozen.column_roster},
    )


def fixed_environment() -> CodingEnvironment:
    lock = Path(__file__).resolve().parents[2] / "docker" / "explore.requirements.txt"
    requirements = lock.read_bytes()
    packages: dict[str, str] = {}
    for line in requirements.decode().splitlines():
        pin = line.partition("#")[0].strip()
        if pin:
            name, separator, version = pin.partition("==")
            if not separator or not name or not version or name in packages:
                raise RuntimeError("The fixed Coding library lock must contain unique exact package pins.")
            packages[name] = version
    if not packages:
        raise RuntimeError("The fixed Coding library lock has no package pins.")
    return CodingEnvironment(requirements_sha256=sha256(requirements).hexdigest(), packages=packages)


def register_material_finding(
    identity: UUID, expected_version: int, frontier: tuple[tuple[str, int], ...], finding: ScientificObjection,
) -> bool:
    with Session(engine()) as db:
        row = db.get(ExperimentRun, identity)
        if row is None:
            raise DesignConflict("The Design Run is unavailable.")
        transaction = ExperimentTransaction(db, files())
        app = AnalysisRuns()
        run = app.owned_record(transaction, row.owner_id, identity)
        return Handoffs().register_material_finding(
            ExperimentDesignStore(db), run,
            lambda query: app.evidence(transaction, run.owner_id, identity, "design", query),
            expected_version, frontier, finding,
        )


def mark_failed(delivery_ids: list[int]) -> None:
    if not delivery_ids:
        return
    with Session(engine()) as db:
        matched = list(db.scalars(select(ExperimentDesignState.run_id).where(
            ExperimentDesignState.checkpoint["active_delivery_id"].as_integer().in_(delivery_ids),
        )))
        for identity in matched:
            run = db.get(ExperimentRun, identity)
            assert run is not None
            transaction = ExperimentTransaction(db, files())
            owned = transaction.owned_run(run.owner_id, identity)
            store = ExperimentDesignStore(db)
            saved = store.checkpoint(identity)
            if owned is None or saved is None:
                continue
            version, state = saved
            if state.active_delivery_id not in delivery_ids or state.phase in {"accepted", "stopped"} or state.disposition:
                continue
            state.phase = "stopped"
            state.disposition = DesignDisposition(
                kind="operational_failure",
                reason="The worker could not complete Design after its delivery retry.",
            )
            try:
                store.save(owned, version, state, "Recorded the final failure of the active Design delivery.")
            except DesignConflict:
                continue
