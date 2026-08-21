"""Dataset use cases and the persistence operations they require."""

import hashlib
from collections.abc import Hashable
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Protocol
from uuid import UUID, uuid5

from backend.contracts import DatasetList, DatasetView, Preview
from backend.datasets.csv_data import CsvInfo, CsvLimits, CsvPreview, inspect_csv
from backend.datasets.ports import DatasetVersionRef


@dataclass(frozen=True)
class NewDataset:
    id: UUID
    owner_id: UUID
    submission_id: UUID
    title: str
    filename: str
    storage_key: str
    sha256: str
    size_bytes: int
    info: CsvInfo


class SavedDataset(NamedTuple):
    view: DatasetView
    storage_key: str


class DatasetRepository(Protocol):
    def find_initial(self, owner_id: UUID, dataset_id: UUID) -> SavedDataset | None: ...
    def list_owned(self, owner_id: UUID, page: int, page_size: int, search: str) -> DatasetList: ...
    def lock_submission(self, dataset_id: UUID) -> None: ...
    def add_initial(self, dataset: NewDataset) -> DatasetView: ...
    def commit(self) -> None: ...
    def find_version(
        self, version_id: UUID, *, owner_id: UUID | None = None, lock: bool = False
    ) -> DatasetVersionRef | None: ...
    def source_key(self, version_id: UUID, expected_sha256: str) -> str | None: ...


class SourceStore(Hashable, Protocol):
    def put(self, key: str, content: bytes) -> None: ...
    def read(self, key: str, checksum: str) -> bytes: ...
    def revision(self, key: str) -> tuple[int, ...]: ...


@lru_cache(maxsize=4)
def _preview_index(store: SourceStore, key: str, checksum: str, revision: tuple[int, ...]) -> CsvPreview:
    """Only reuse verified bytes while the source and its storage revision are unchanged."""
    return CsvPreview(store.read(key, checksum))


class DatasetNotFound(LookupError):
    pass


class SubmissionConflict(ValueError):
    pass


class DatasetLibrary:
    def __init__(self, repository: DatasetRepository, sources: SourceStore, limits: CsvLimits):
        self.repository, self.sources, self.limits = repository, sources, limits

    def upload(
        self, owner_id: UUID, submission_id: UUID, title: str, filename: str, content: bytes
    ) -> DatasetView:
        title = title.strip()
        filename = filename.replace("\\", "/").split("/")[-1]
        if not title or not filename or len(filename) > 255 or any(ord(c) < 32 for c in filename):
            raise ValueError("Supply a title and a valid CSV filename.")
        size_bytes = len(content)
        if size_bytes > self.limits.max_upload_bytes:
            raise ValueError(f"The CSV may be at most {self.limits.max_upload_bytes:,} bytes.")
        checksum = hashlib.sha256(content).hexdigest()
        dataset_id = uuid5(owner_id, str(submission_id))
        self.repository.lock_submission(dataset_id)
        existing = self.repository.find_initial(owner_id, dataset_id)
        if existing is not None:
            dataset = existing.view
            version = dataset.version
            if (dataset.title, version.filename, version.sha256) != (title, filename, checksum):
                raise SubmissionConflict(
                    "This submission was already saved with different content. Start a new upload."
                )
        else:
            if not filename.lower().endswith(".csv"):
                raise ValueError("Choose a .csv file.")
            info = inspect_csv(content, self.limits)
            key = f"{owner_id}/{dataset_id}/{checksum}.csv"
            self.sources.put(key, content)
            dataset = self.repository.add_initial(
                NewDataset(
                    id=dataset_id,
                    owner_id=owner_id,
                    submission_id=submission_id,
                    title=title,
                    filename=filename,
                    storage_key=key,
                    sha256=checksum,
                    size_bytes=size_bytes,
                    info=info,
                )
            )
        self.repository.commit()
        return dataset

    def _owned(self, owner_id: UUID, dataset_id: UUID) -> SavedDataset:
        dataset = self.repository.find_initial(owner_id, dataset_id)
        if dataset is None:
            raise DatasetNotFound("Dataset not found.")
        return dataset

    def get(self, owner_id: UUID, dataset_id: UUID) -> DatasetView:
        return self._owned(owner_id, dataset_id).view

    def list(self, owner_id: UUID, page: int, page_size: int, search: str) -> DatasetList:
        return self.repository.list_owned(owner_id, page, page_size, search)

    def preview(self, owner_id: UUID, dataset_id: UUID, page: int, page_size: int) -> Preview:
        dataset, key = self._owned(owner_id, dataset_id)
        version = dataset.version
        index = _preview_index(self.sources, key, version.sha256, self.sources.revision(key))
        return Preview(
            version_id=version.id,
            columns=version.columns,
            rows=index.rows((page - 1) * page_size, page_size),
            total_rows=version.row_count,
            page=page,
            page_size=page_size,
        )

    def download(self, owner_id: UUID, dataset_id: UUID) -> tuple[str, bytes]:
        dataset, key = self._owned(owner_id, dataset_id)
        return dataset.version.filename, self.sources.read(key, dataset.version.sha256)

    def find_owned_version(
        self, owner_id: UUID, version_id: UUID, *, lock: bool = False
    ) -> DatasetVersionRef | None:
        return self.repository.find_version(version_id, owner_id=owner_id, lock=lock)

    def find_bound_version(self, version_id: UUID) -> DatasetVersionRef | None:
        return self.repository.find_version(version_id)

    def read_bound_csv(self, version_id: UUID, expected_sha256: str) -> bytes:
        key = self.repository.source_key(version_id, expected_sha256)
        if key is None:
            raise OSError("Stored source checksum or dataset version does not match the binding.")
        return self.sources.read(key, expected_sha256)
