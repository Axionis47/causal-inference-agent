"""Dataset reads available to Context, Chat and Analysis."""

from dataclasses import dataclass
from typing import Literal, Protocol
from uuid import UUID

CsvRepresentation = Literal["numeric_compatible", "number_or_text", "text_required"]


@dataclass(frozen=True)
class DatasetVersionRef:
    id: UUID
    dataset_id: UUID
    owner_id: UUID
    sha256: str
    columns: tuple[str, ...]
    row_count: int
    version_number: int | None = None


class DatasetReader(Protocol):
    def find_owned_version(
        self, owner_id: UUID, version_id: UUID, *, lock: bool = False
    ) -> DatasetVersionRef | None: ...

    def find_bound_version(self, version_id: UUID) -> DatasetVersionRef | None:
        """Resolve a version from an already authorized or persisted record."""
        ...

    def read_bound_csv(self, version_id: UUID, expected_sha256: str) -> bytes:
        """Read the exact bound version, checking both its metadata and original bytes."""
        ...
