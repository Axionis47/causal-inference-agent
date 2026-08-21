"""PostgreSQL dataset metadata and transaction-scoped locks."""

from uuid import UUID

from sqlalchemy import Select, insert, select, text
from sqlalchemy.orm import Bundle, Session

from backend.contracts import DatasetList, DatasetView, VersionView
from backend.datasets.application import NewDataset, SavedDataset
from backend.datasets.ports import DatasetVersionRef
from backend.models import Dataset, DatasetVersion


def view(dataset: Dataset, version: DatasetVersion) -> DatasetView:
    return DatasetView(
        id=dataset.id,
        title=dataset.title,
        created_at=dataset.created_at,
        version=VersionView.model_validate(version),
    )


def _owned_initial_rows(owner_id: UUID) -> Select[Dataset, DatasetVersion]:
    return (
        select(Dataset, DatasetVersion)
        .select_from(Dataset)
        .join(DatasetVersion)
        .where(Dataset.owner_id == owner_id, DatasetVersion.number == 1)
    )


class PostgresDatasets:
    def __init__(self, db: Session):
        self.db = db

    def find_initial(self, owner_id: UUID, dataset_id: UUID) -> SavedDataset | None:
        row = self.db.execute(_owned_initial_rows(owner_id).where(Dataset.id == dataset_id)).first()
        if row is None:
            return None
        dataset, version = row
        return SavedDataset(view(dataset, version), version.storage_key)

    def list_owned(self, owner_id: UUID, page: int, page_size: int, search: str) -> DatasetList:
        query = _owned_initial_rows(owner_id)
        if search:
            query = query.where(Dataset.title.icontains(search, autoescape=True))
        rows = self.db.execute(
            query.with_only_columns(
                Dataset.id, Dataset.title, Dataset.created_at,
                Bundle("version", *(getattr(DatasetVersion, field) for field in VersionView.model_fields)),
            )
            .order_by(Dataset.created_at.desc(), Dataset.id)
            .offset((page - 1) * page_size)
            .limit(page_size + 1)
        ).mappings().all()
        return DatasetList(
            items=[DatasetView.model_validate(row, from_attributes=True) for row in rows[:page_size]],
            has_next=len(rows) > page_size,
            page=page,
            page_size=page_size,
        )

    def lock_submission(self, dataset_id: UUID) -> None:
        key = int.from_bytes(dataset_id.bytes[:8], "big", signed=True)
        self.db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": key})

    def add_initial(self, upload: NewDataset) -> DatasetView:
        dataset = self.db.scalars(
            insert(Dataset)
            .values(id=upload.id, owner_id=upload.owner_id, title=upload.title, submission_id=upload.submission_id)
            .returning(Dataset)
        ).one()
        version = self.db.scalars(
            insert(DatasetVersion)
            .values(
                dataset_id=dataset.id,
                number=1,
                filename=upload.filename,
                storage_key=upload.storage_key,
                sha256=upload.sha256,
                size_bytes=upload.size_bytes,
                row_count=upload.info.rows,
                columns=list(upload.info.columns),
            )
            .returning(DatasetVersion)
        ).one()
        return view(dataset, version)

    def commit(self) -> None:
        self.db.commit()

    def find_version(
        self, version_id: UUID, *, owner_id: UUID | None = None, lock: bool = False
    ) -> DatasetVersionRef | None:
        query = (
            select(DatasetVersion, Dataset.owner_id)
            .join(Dataset, DatasetVersion.dataset_id == Dataset.id)
            .where(DatasetVersion.id == version_id)
        )
        if owner_id is not None:
            query = query.where(Dataset.owner_id == owner_id)
        if lock:
            query = query.with_for_update(of=DatasetVersion)
        row = self.db.execute(query).first()
        if row is None:
            return None
        version, owner = row
        return DatasetVersionRef(
            version.id, version.dataset_id, owner, version.sha256, tuple(version.columns), version.row_count, version.number
        )

    def source_key(self, version_id: UUID, expected_sha256: str) -> str | None:
        return self.db.scalar(
            select(DatasetVersion.storage_key).where(
                DatasetVersion.id == version_id, DatasetVersion.sha256 == expected_sha256
            )
        )
