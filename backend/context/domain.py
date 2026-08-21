"""Pure edit, evidence validation, and dependency-preserving keyed reads."""

from collections.abc import Mapping
from itertools import accumulate
from uuid import UUID, uuid5

from backend.context.contracts import (
    AppliedQuestion,
    Concept,
    ContextContent,
    ContextEdit,
    DatasetStatement,
    QuestionEvidence,
    QuestionSelection,
    Relationship,
    SourceReference,
    Statement,
    Status,
    statement_entries,
)
from backend.context.selection import slot


def line_offsets(sources: Mapping[str, str]) -> dict[str, list[int]]:
    """Code-point boundaries in the original text, including its exact line endings."""
    return {
        sid: list(accumulate(map(len, text.splitlines(keepends=True)), initial=0))
        for sid, text in sources.items()
    }


def validate_evidence(content: ContextContent, sources: Mapping[str, str]) -> None:
    offsets = line_offsets(sources)
    for _, statement in statement_entries(content):
        for cite in statement.citations:
            sid = str(cite.source_id)
            if sid not in sources:
                raise ValueError("Citation names a source outside this revision.")
            bounds = offsets[sid]
            if cite.source_line >= len(bounds):
                raise ValueError("Citation line does not exist.")
            if (
                not (bounds[cite.source_line - 1] <= cite.start < cite.end <= bounds[cite.source_line])
                or sources[sid][cite.start : cite.end] != cite.quote
            ):
                raise ValueError("Citation does not match the exact original source passage.")


def _applied_key(key: str, edits: list[ContextEdit], revision: UUID) -> str:
    if not key.startswith("edit:"):
        return key
    suffix = key.removeprefix("edit:")
    if not suffix.isdecimal() or str(int(suffix)) != suffix or int(suffix) >= len(edits):
        raise ValueError("Edit references must select an exact zero-based proposal index.")
    index = int(suffix)
    edit = edits[index]
    if edit.action not in {"add", "replace"}:
        raise ValueError("An edit reference must select a newly added or replaced statement.")
    collection = edit.key if edit.action == "add" else edit.key.rsplit(".", 1)[0]
    return collection + "." + uuid5(revision, f"statement:{index}").hex


def apply_edits(
    content: ContextContent, edits: list[ContextEdit], author: UUID, revision: UUID
) -> ContextContent:
    result = content.model_copy(deep=True)
    entries = dict(statement_entries(result))
    touched: set[str] = set()
    for index, edit in enumerate(edits):
        if edit.action != "add":
            previous = entries.get(edit.key)
            if previous is None or previous.status == "withdrawn":
                raise ValueError("The selected statement is not current context.")
            if edit.key in touched:
                raise ValueError("Only one action per statement can be saved at a time.")
            touched.add(edit.key)
        else:
            previous = None
        if edit.action in {"replace", "withdraw"} and not edit.reason.strip():
            raise ValueError("Explain why the statement is being replaced or withdrawn.")
        source = SourceReference(kind="review", id=revision, author_id=author, text=edit.reason)
        if edit.action in {"add", "replace"}:
            if edit.statement is None:
                raise ValueError("Supply a statement to add or replace.")
            target = edit.key if edit.action == "add" else edit.key.rsplit(".", 1)[0]
            try:
                container = slot(result, target)
            except ValueError as error:
                raise ValueError(
                    f"{error}. For action=add select an existing collection such as dataset.qualifications, "
                    "without a statement ID or invented suffix. New statement identities are server assigned."
                ) from error
            conflicts = edit.statement.conflicts_with
            if conflicts is None and previous:
                inherited = set(previous.conflicts_with or [])
                inherited.update(key for key, record in entries.items() if record.status != "withdrawn"
                                 and edit.key in (record.conflicts_with or []))
                conflicts = sorted(inherited) or None
            model: type[Statement] = Statement
            if target.startswith("dataset."):
                model = DatasetStatement
            elif target == "concepts":
                model = Concept
            elif target == "relationships":
                model = Relationship
            values = edit.statement.model_dump(include=set(model.model_fields))
            values.update(
                source=source,
                status="reviewed",
                reason=edit.reason,
                replaces=edit.key.rsplit(".", 1)[-1] if previous else None,
                conflicts_with=conflicts,
            )
            sid = uuid5(revision, f"statement:{index}").hex
            container[sid] = model.model_validate(values)
        elif edit.statement is not None:
            raise ValueError("This action does not accept replacement content.")
        if previous:
            status: Status = (
                "withdrawn"
                if edit.action in {"replace", "withdraw"}
                else ("reviewed" if edit.action == "review" else "unresolved")
            )
            if previous.status == status and previous.reason == edit.reason:
                continue
            previous.status = status
            previous.review_source = source
            previous.reason = edit.reason
    for _, statement in statement_entries(result):
        if statement.conflicts_with is not None:
            statement.conflicts_with = [_applied_key(key, edits, revision) for key in statement.conflicts_with]
    return ContextContent.model_validate(result.model_dump())


def revise_content(
    content: ContextContent, question: QuestionSelection | None,
    edits: list[ContextEdit], author: UUID, revision: UUID, source_text: str,
) -> ContextContent:
    content = apply_edits(content, edits, author, revision)
    if question is None:
        return content
    selection = resolve_question(content, question, edits, revision)
    content.analysis_brief = AppliedQuestion(
        **selection.model_dump(),
        source=SourceReference(kind="review", id=revision, author_id=author, text=source_text[:10000]),
    )
    return content


def resolve_question(
    content: ContextContent, question: QuestionSelection, edits: list[ContextEdit], revision: UUID,
) -> QuestionSelection:
    if not question.question.strip():
        raise ValueError("Write a question before applying it.")
    columns = set(question.outcome_columns) | {cid for exposure in question.exposures for cid in exposure.column_ids}
    if not columns <= content.columns.keys():
        raise ValueError("Question columns must belong to the selected dataset.")
    entries = dict(statement_entries(content))

    def resolve(key: str) -> str:
        selected = _applied_key(key, edits, revision)
        if selected not in entries or entries[selected].status == "withdrawn":
            raise ValueError("The applied question must reference exact context statements that still exist.")
        return selected

    return QuestionSelection(
        question=question.question,
        outcome_columns=question.outcome_columns,
        evidence=QuestionEvidence(
            outcome=[resolve(key) for key in question.evidence.outcome],
            scope=[resolve(key) for key in question.evidence.scope],
            timing=[resolve(key) for key in question.evidence.timing],
        ),
        exposures=[item.model_copy(update={
            "event_key": resolve(item.event_key) if item.event_key else None,
            "source_keys": [resolve(key) for key in item.source_keys],
        }) for item in question.exposures],
        optional_unknowns=question.optional_unknowns,
    )
