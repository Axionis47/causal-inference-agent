"""Ports used by the Design application. Adapters own storage and provider delivery."""

from typing import Protocol
from uuid import UUID

from pydantic import BaseModel

from backend.analysis_run.design_contracts import (
    DesignCheckpoint,
    PolicyRecord,
    PolicySummary,
)
from backend.analysis_run.ports import RunRecord


class DesignConflict(ValueError):
    """Another accepted decision, evidence receipt or seal won the transaction."""


class DesignProviderUnavailable(ValueError):
    def __init__(self, message: str, observed_tokens: int = 0) -> None:
        super().__init__(message)
        self.observed_tokens = observed_tokens


class DesignRepository(Protocol):
    def checkpoint(self, run_id: UUID) -> tuple[int, DesignCheckpoint] | None: ...
    def policies(self, run_id: UUID) -> list[PolicySummary]: ...
    def policy(self, run_id: UUID, revision: int) -> PolicyRecord | None: ...

    def save(
        self, run: RunRecord, expected_version: int, state: DesignCheckpoint, summary: str,
        policy: PolicyRecord | None = None, *, resume: bool = False,
    ) -> int: ...


class DesignModel(Protocol):
    def ask[T: BaseModel](self, schema: type[T], instruction: str, payload: dict[str, object]) -> T: ...


class MetadataProbe(Protocol):
    def run(self, name: str, keys: list[str]) -> str: ...
