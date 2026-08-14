"""Bind dataset use cases to the transaction owned by their caller."""

from sqlalchemy.orm import Session

from backend.config import settings
from backend.datasets.application import DatasetLibrary, SourceStore
from backend.datasets.csv_data import CsvLimits
from backend.datasets.csv_data import column_representations as column_representations
from backend.datasets.ports import DatasetReader
from backend.datasets.postgres import PostgresDatasets
from backend.storage import files


def dataset_library(db: Session, storage: SourceStore) -> DatasetLibrary:
    config = settings()
    return DatasetLibrary(
        PostgresDatasets(db), storage, CsvLimits(config.max_upload_bytes, config.max_columns, config.max_rows)
    )


def dataset_reader(db: Session) -> DatasetReader:
    return dataset_library(db, files())
