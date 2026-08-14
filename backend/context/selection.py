"""Pure keyed selection for revision reads and frozen analysis evidence."""

from typing import Any

from backend.context.contracts import (
    COLUMN_FIELDS,
    DATASET_FIELDS,
    ContextContent,
    DatasetStatement,
    Relationship,
    brief_source_keys,
    selected_question,
    statement_entries,
)


def slot(content: ContextContent, key: str) -> dict[str, Any]:
    parts = key.split(".")
    if len(parts) == 2 and parts[0] == "dataset" and parts[1] in DATASET_FIELDS:
        return getattr(content.dataset, parts[1])  # type: ignore[no-any-return]
    if (
        len(parts) == 3
        and parts[0] == "columns"
        and parts[1] in content.columns
        and parts[2] in COLUMN_FIELDS
    ):
        return getattr(content.columns[parts[1]], parts[2])  # type: ignore[no-any-return]
    if key == "concepts":
        return content.concepts
    if key == "relationships":
        return content.relationships
    raise ValueError(f"Unknown context field: {key}")


def related_to(content: ContextContent) -> dict[str, dict[str, list[str]]]:
    """Index co-participation, never assert pairwise causal edges or direction."""
    result: dict[str, dict[str, list[str]]] = {}
    for rid, relationship in content.relationships.items():
        if relationship.status == "withdrawn":
            continue
        participants = sorted({p.id for p in relationship.participants})
        for participant in participants:
            others = result.setdefault(participant, {})
            for other in participants:
                if other != participant:
                    others.setdefault(other, []).append(rid)
    return result


def project_context(content: ContextContent, keys: list[str]) -> tuple[ContextContent, list[str], set[str]]:
    """Select roots, then semantic dependencies, without walking unrelated edges."""
    if not keys:
        keys = ["dataset", "columns", "concepts", "relationships"]
        if content.analysis_brief is not None:
            keys.append("analysis_brief")
    if len(keys) > 100:
        raise ValueError("Read at most 100 keys at a time.")
    entries = dict(statement_entries(content))
    chosen: set[str] = set()
    selected_columns: set[str] = set()
    included: set[str] = set()
    include_brief = False
    for key in keys:
        if key == "analysis_brief":
            include_brief = True
            included.add(key)
            if content.analysis_brief:
                chosen.update(brief_source_keys(content.analysis_brief) & entries.keys())
                question = selected_question(content.analysis_brief)
                selected_columns.update(set(question.outcome_columns) & content.columns.keys())
                selected_columns.update(cid for item in question.exposures for cid in item.column_ids if cid in content.columns)
            continue
        if key.startswith("columns.") and key.endswith(".identity") and len(key.split(".")) == 3:
            cid = key.split(".")[1]
            if cid not in content.columns:
                raise ValueError(f"Unknown context key: {key}")
            selected_columns.add(cid)
            included.add(key)
            continue
        if key in {"dataset", "columns", "concepts", "relationships"}:
            chosen.update(k for k in entries if k.startswith(key + "."))
            if key == "columns":
                selected_columns.update(content.columns)
            included.add(key)
        elif key in entries:
            chosen.add(key)
        elif key.startswith("columns.") and len(key.split(".")) == 2:
            cid = key.split(".")[1]
            if cid not in content.columns:
                raise ValueError(f"Unknown context key: {key}")
            selected_columns.add(cid)
            chosen.update(k for k in entries if k.startswith(key + "."))
            for k, statement in entries.items():
                if isinstance(statement, DatasetStatement) and (
                    not statement.column_ids or cid in statement.column_ids
                ):
                    chosen.add(k)
                if isinstance(statement, Relationship) and any(
                    p.kind == "column" and p.id == cid for p in statement.participants
                ):
                    chosen.add(k)
            included.add(key)
        else:
            slot(content, key)  # Reject malformed or absent keys; valid empty fields remain readable.
            chosen.update(k for k in entries if k.startswith(key + "."))
            if key.startswith("columns."):
                selected_columns.add(key.split(".")[1])
            included.add(key)
    # Include reference targets and replacement history. A referenced withdrawn
    # concept remains withdrawn; it must not be revived by a read.
    by_id = {key.rsplit(".", 1)[-1]: key for key in entries}
    while True:
        before = (len(chosen), len(selected_columns))
        for key in list(chosen):
            statement = entries[key]
            chosen.update(statement.conflicts_with or [])
            chosen.update(other for other, record in entries.items() if key in (record.conflicts_with or []))
            if key.startswith("columns."):
                selected_columns.add(key.split(".")[1])
            if isinstance(statement, DatasetStatement):
                selected_columns.update(statement.column_ids)
            if isinstance(statement, Relationship):
                for participant in statement.participants:
                    if participant.kind == "column":
                        selected_columns.add(participant.id)
                        chosen.update(k for k in entries if k.startswith(f"columns.{participant.id}."))
                    else:
                        chosen.add(f"concepts.{participant.id}")
            if statement.replaces:
                chosen.add(by_id[statement.replaces])
        if before == (len(chosen), len(selected_columns)):
            break
    result = ContextContent(
        analysis_brief=content.analysis_brief.model_copy(deep=True)
        if include_brief and content.analysis_brief
        else None,
        columns={
            cid: type(content.columns[cid])(identity=content.columns[cid].identity)
            for cid in content.columns
            if cid in selected_columns
        },
    )
    for key in sorted(chosen):
        target, sid = key.rsplit(".", 1)
        slot(result, target)[sid] = entries[key].model_copy(deep=True)
    included.update(chosen)
    included.update(f"columns.{cid}.identity" for cid in selected_columns)
    source_ids = {str(cite.source_id) for key in chosen for cite in entries[key].citations}
    return ContextContent.model_validate(result.model_dump()), sorted(included), source_ids
