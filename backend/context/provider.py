"""Model Access and tracing adapter for Context preparation."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import cast
from uuid import UUID

from langsmith import trace, tracing_context
from pydantic import BaseModel

from backend import model_access
from backend.context.preparation import InvalidPreparationOutput


class PreparedContextModel:
    def __init__(self, project: str):
        self.project = project

    def ask[T: BaseModel](self, schema: type[T], system: str, data: dict[str, object], model: str) -> T:
        try:
            return cast(T, model_access.structured(model_access.prepare(schema, system, data, model)))
        except model_access.InvalidModelOutput as error:
            raise InvalidPreparationOutput(str(error), error.raw) from error

    @contextmanager
    def tracing(
        self,
        trace_id: UUID,
        *,
        inputs: dict[str, object],
        metadata: dict[str, object],
    ) -> Iterator[Callable[[dict[str, object]], None]]:
        with tracing_context(project_name=self.project):
            with trace("context-preparation", run_id=trace_id, inputs=inputs, metadata=metadata) as span:

                def finish(outputs: dict[str, object]) -> None:
                    span.end(outputs=outputs)

                yield finish
