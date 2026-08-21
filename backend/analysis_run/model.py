"""Typed provider contract shared by Design and Coding."""

from typing import Protocol

from pydantic import BaseModel

RESPONSE_LIMIT_REPAIR = (
    "The provider stopped before completing the response. Keep explanations concise "
    "and include all required fields in one complete record."
)


class AnalysisProviderUnavailable(ValueError):
    def __init__(self, message: str, observed_tokens: int = 0) -> None:
        super().__init__(message)
        self.observed_tokens = observed_tokens


class AnalysisResponseLimit(AnalysisProviderUnavailable):
    """The provider exhausted its output allowance."""


class AnalysisModel(Protocol):
    def ask[T: BaseModel](
        self, schema: type[T], instruction: str, payload: dict[str, object], *, max_output_tokens: int | None = None,
    ) -> T: ...
