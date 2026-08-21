"""Ports used by the Design application. Adapters own durable records and metadata inspection."""

from typing import Protocol
from uuid import UUID

from backend.analysis_run.design_contracts import (
    DesignCheckpoint,
    PolicyRecord,
    PolicySummary,
)
from backend.analysis_run.ports import RunRecord


class DesignConflict(ValueError):
    """Another accepted decision, evidence receipt or seal won the transaction."""


class DesignRepository(Protocol):
    def checkpoint(self, run_id: UUID) -> tuple[int, DesignCheckpoint] | None: ...
    def policies(self, run_id: UUID, current: int | None = None) -> list[PolicySummary]: ...
    def policy(self, run_id: UUID, revision: int) -> PolicyRecord | None: ...

    def save(
        self, run: RunRecord, expected_version: int, state: DesignCheckpoint, summary: str,
        policy: PolicyRecord | None = None, *, resume: bool = False, publish: bool = True,
    ) -> int: ...
