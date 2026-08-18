"""Create controlled revision fixtures for local acceptance scripts and tests."""

from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from backend.context.contracts import ContextContent, RevisionState, empty_content
from backend.context.persistence import NewRevision
from backend.context.postgres import PostgresContext
from backend.integration.datasets import dataset_reader


def seed_revision(
    db: Session,
    version_id: UUID,
    content: ContextContent | None = None,
    *,
    source_ids: tuple[UUID, ...] = (),
    state: RevisionState = "reviewed",
) -> UUID:
    version = dataset_reader(db).find_bound_version(version_id)
    assert version is not None
    repository = PostgresContext(db)
    pack = repository.lock_pack(version_id)
    parent = repository.revision(version_id, pack.current_revision_id) if pack.current_revision_id else None
    content = content if content is not None else empty_content(version_id, list(version.columns))
    return repository.append_revision(
        pack,
        parent,
        NewRevision(
            uuid4(),
            uuid4(),
            "f" * 64,
            version.owner_id,
            content.model_dump(mode="json"),
            list(source_ids),
            state,
        ),
    ).summary.id
