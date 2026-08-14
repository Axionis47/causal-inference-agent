"""Bounded preparation, durable model steps, and atomic draft publication."""

import logging
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Protocol, cast, get_args
from uuid import UUID, uuid5

from pydantic import BaseModel, ValidationError

from backend.context.application import check_parent, stored_revision
from backend.context.contracts import (
    COLUMN_FIELDS,
    DATASET_FIELDS,
    ContextContent,
    RelationshipKind,
    empty_content,
)
from backend.context.extraction import (
    ASSESS,
    EXTRACT,
    Assessment,
    Extraction,
    materialize,
    schema_digest,
    validate_assessment,
)
from backend.context.persistence import ContextRepository, NewRevision, Preparation, now
from backend.context.ports import ContextConflict, ContextNotFound


class InvalidPreparationOutput(ValueError):
    def __init__(self, message: str, raw: object):
        super().__init__(message)
        self.raw = raw


class ContextPreparationModel(Protocol):
    def ask[T: BaseModel](self, schema: type[T], system: str, data: dict[str, object], model: str) -> T: ...

    def tracing(
        self,
        trace_id: UUID,
        *,
        inputs: dict[str, object],
        metadata: dict[str, object],
    ) -> AbstractContextManager[Callable[[dict[str, object]], None]]: ...


class ContextPreparationWorker:
    def __init__(self, repository: ContextRepository, model: ContextPreparationModel):
        self.repository, self.model = repository, model

    def _persist(self, operation: Preparation) -> None:
        self.repository.update_preparation(operation)
        self.repository.commit()

    def run(self, identity: UUID) -> None:
        with self.repository.try_preparation_lock(identity) as acquired:
            if acquired:
                self._run_locked(identity)

    def _run_locked(self, identity: UUID) -> None:
        loaded = self.repository.preparation(identity)
        if loaded is None or loaded.status in {"succeeded", "failed"}:
            return
        operation = loaded
        operation.status, operation.error, operation.updated_at = "running", None, now()
        self._persist(operation)
        try:
            inputs = operation.inputs
            if inputs.get("schema_digest", schema_digest()) != schema_digest():
                raise ValueError("This preparation uses an earlier model contract. Start a new preparation.")
            extract_prompt = str(inputs.get("extract_prompt", EXTRACT))
            assess_prompt = str(inputs.get("assess_prompt", ASSESS))
            version = UUID(str(inputs["version_id"]))
            parent = (
                stored_revision(self.repository, version, operation.base_revision_id)
                if operation.base_revision_id
                else None
            )
            base = (
                ContextContent.model_validate(parent.content)
                if parent
                else empty_content(version, cast(list[str], inputs["columns"]))
            )
            source_records: dict[str, dict[str, str]] = inputs["sources"]
            sources = {sid: entry["text"] for sid, entry in source_records.items()}
            payload: dict[str, object] = {
                "columns": [column.identity.model_dump() for column in base.columns.values()],
                "existing_concepts": {
                    key: value.model_dump(mode="json") for key, value in base.concepts.items()
                },
                "dataset_fields": list(DATASET_FIELDS),
                "column_fields": list(COLUMN_FIELDS),
                "relationship_kinds": list(get_args(RelationshipKind)),
                "sources": [
                    {
                        "source_id": sid,
                        "title": source_records[sid]["title"],
                        "lines": [
                            {"source_line": n, "text": line}
                            for n, line in enumerate(source.splitlines(keepends=True), 1)
                        ],
                    }
                    for sid, source in sources.items()
                ],
            }
            with self.model.tracing(
                operation.trace_id,
                inputs={
                    "preparation_id": str(identity),
                    "version_id": str(version),
                    "sources": inputs["sources"],
                    "model": inputs["model"],
                },
                metadata={"extractor_version": inputs["extractor_version"]},
            ) as finish:

                def ask[T: BaseModel](stage: str, schema: type[T], system: str, data: dict[str, object]) -> T:
                    steps = operation.steps
                    if stage in steps:
                        return schema.model_validate(steps[stage])
                    if operation.calls >= 4:
                        raise ValueError("Preparation reached its four-call limit. No context was replaced.")
                    operation.stage = stage
                    operation.calls += (
                        1  # Reserve before contacting the provider, including interrupted calls.
                    )
                    operation.updated_at = now()
                    attempts = cast(list[dict[str, object]], operation.steps.get("attempts", []))
                    operation.steps = {
                        **operation.steps,
                        "attempts": [
                            *attempts,
                            {"call": operation.calls, "stage": stage, "started_at": now().isoformat()},
                        ],
                    }
                    self._persist(operation)
                    attempts = cast(list[dict[str, object]], operation.steps["attempts"])
                    try:
                        result = self.model.ask(schema, system, data, str(inputs["model"]))
                    except Exception as error:
                        operation.steps = {
                            **operation.steps,
                            "attempts": [
                                *attempts[:-1],
                                {
                                    **attempts[-1],
                                    "error": str(error)[:3500],
                                    "ended_at": now().isoformat(),
                                },
                            ],
                        }
                        self._persist(operation)
                        raise
                    operation.steps = {
                        **operation.steps,
                        stage: result.model_dump(mode="json"),
                        "attempts": [*attempts[:-1], {**attempts[-1], "completed_at": now().isoformat()}],
                    }
                    operation.updated_at = now()
                    self._persist(operation)
                    return result

                correction = operation.steps.get("validation_correction")
                if correction is None:
                    try:
                        extracted = ask("extract", Extraction, extract_prompt, payload)
                        candidate = materialize(extracted, base, sources, identity, operation.author_id)
                        assessment = ask(
                            "assess",
                            Assessment,
                            assess_prompt,
                            {
                                **payload,
                                "extraction_contract": Extraction.model_json_schema(),
                                "extraction": extracted.model_dump(mode="json"),
                            },
                        )
                        validate_assessment(assessment, extracted, sources)
                        if assessment.corrections:
                            correction = {
                                "previous": extracted.model_dump(mode="json"),
                                "corrections": assessment.model_dump(mode="json"),
                            }
                    except ValueError as error:
                        correction = {
                            "previous": getattr(error, "raw", operation.steps.get("extract")),
                            "validation_errors": str(error),
                        }
                    if correction is not None:
                        operation.steps = {**operation.steps, "validation_correction": correction}
                        self._persist(operation)
                if correction is not None:
                    extracted = ask(
                        "correct", Extraction, extract_prompt, {**payload, "correction": correction}
                    )
                    candidate = materialize(extracted, base, sources, identity, operation.author_id)
                    assessment = ask(
                        "reassess",
                        Assessment,
                        assess_prompt,
                        {
                            **payload,
                            "extraction_contract": Extraction.model_json_schema(),
                            "extraction": extracted.model_dump(mode="json"),
                        },
                    )
                    validate_assessment(assessment, extracted, sources)
                    if assessment.corrections:
                        raise ValueError(
                            "Source assessment still found unsupported or omitted context. Review the source material and start a new preparation."
                        )
                operation.steps = {**operation.steps, "candidate": candidate.model_dump(mode="json")}
                self._persist(operation)
                pack = self.repository.lock_pack(version)
                check_parent(pack, operation.base_revision_id)
                record = self.repository.append_revision(
                    pack,
                    parent,
                    NewRevision(
                        uuid5(identity, "revision"),
                        operation.submission_id,
                        operation.request_hash,
                        operation.author_id,
                        candidate.model_dump(mode="json"),
                        [UUID(sid) for sid in cast(list[str], inputs["source_ids"])],
                        "draft",
                    ),
                )
                operation.status, operation.stage, operation.result_revision_id = (
                    "succeeded",
                    "published",
                    record.summary.id,
                )
                operation.updated_at = now()
                self._persist(operation)
                finish(
                    {
                        "revision_id": str(record.summary.id),
                        "calls": operation.calls,
                        "content": candidate.model_dump(mode="json"),
                    }
                )
        except Exception as exc:
            self.repository.rollback()
            failed = self.repository.preparation(identity)
            if failed is None:
                raise
            operation = failed
            if isinstance(exc, (ContextConflict, ContextNotFound)):
                message = str(exc)
            elif isinstance(exc, (InvalidPreparationOutput, ValidationError)):
                message = "The prepared statements did not pass validation after correction. No context was replaced. Start a new preparation."
                operation.stage = "rejected"
            elif isinstance(exc, ValueError):
                message = str(exc)[:3500]
                operation.stage = "rejected"
            else:
                message = f"Preparation failed ({type(exc).__name__}). Saved context is retained. Check worker logs and retry."
            logging.getLogger(__name__).exception("Context preparation %s failed", identity)
            operation.status, operation.error, operation.updated_at = "failed", message, now()
            attempts = cast(list[dict[str, object]], operation.steps.get("attempts", []))
            if attempts and "completed_at" not in attempts[-1]:
                operation.steps = {
                    **operation.steps,
                    "attempts": [
                        *attempts[:-1],
                        {**attempts[-1], "error": message, "ended_at": now().isoformat()},
                    ],
                }
            self._persist(operation)
