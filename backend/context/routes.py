"""Authenticated HTTP entry points for Context."""

from collections.abc import Callable
from typing import Annotated, Literal
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.auth import Db, Principal
from backend.config import settings
from backend.context.application import ContextLibrary
from backend.context.contracts import (
    PreparationView,
    PrepareInput,
    RetrievedContext,
    RevisionView,
    SaveInput,
    SourceText,
    SourceView,
    WorkspaceView,
)
from backend.datasets.ports import DatasetReader, DatasetVersionRef


def router(
    datasets: Callable[[Session], DatasetReader],
    context_library: Callable[..., ContextLibrary],
) -> APIRouter:
    router = APIRouter(prefix="/api/versions/{version_id}/context", tags=["context"])

    def owned(version_id: UUID, db: Db, user: Principal) -> DatasetVersionRef:
        version = datasets(db).find_owned_version(user.id, version_id)
        if version is None:
            raise HTTPException(404, "Dataset version not found.")
        return version

    Version = Annotated[DatasetVersionRef, Depends(owned)]
    Context = Annotated[ContextLibrary, Depends(context_library)]

    @router.get("", response_model=WorkspaceView)
    def workspace(version: Version, context: Context) -> WorkspaceView:
        return context.workspace(version)

    @router.post("/sources", response_model=SourceView, status_code=201)
    def upload(
        version: Version,
        db: Db,
        context: Context,
        submission_id: Annotated[UUID, Form()],
        title: Annotated[str, Form(min_length=1, max_length=200)],
        kind: Annotated[Literal["file", "note"], Form()],
        file: Annotated[UploadFile, File()],
    ) -> SourceView:
        try:
            source = context.upload_source(
                version.id,
                submission_id,
                title,
                file.filename or "",
                kind,
                file.file.read(settings().context_source_bytes + 1),
            )
            db.commit()
            return source
        finally:
            file.file.close()

    @router.get("/sources/{source_id}", response_model=SourceText)
    def read_source(source_id: UUID, version: Version, context: Context) -> SourceText:
        return context.source_text(version.id, source_id)

    @router.get("/sources/{source_id}/file")
    def download_source(source_id: UUID, version: Version, context: Context) -> Response:
        filename, data = context.download_source(version.id, source_id)
        return Response(
            data,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}"},
        )

    @router.post("/preparations", response_model=PreparationView, status_code=202)
    def prepare(body: PrepareInput, version: Version, db: Db, context: Context) -> PreparationView:
        operation = context.prepare(version, body)
        db.commit()
        return operation

    @router.get("/preparations/{preparation_id}", response_model=PreparationView)
    def preparation(preparation_id: UUID, version: Version, context: Context) -> PreparationView:
        return context.preparation(version.id, preparation_id)

    @router.post("/preparations/{preparation_id}/retry", response_model=PreparationView, status_code=202)
    def retry(preparation_id: UUID, version: Version, db: Db, context: Context) -> PreparationView:
        operation = context.retry_preparation(version.id, preparation_id)
        db.commit()
        return operation

    @router.get("/revisions/{revision_id}", response_model=RevisionView)
    def revision(revision_id: UUID, version: Version, context: Context) -> RevisionView:
        return context.revision(version.id, revision_id)

    @router.post("/revisions", response_model=RevisionView, status_code=201)
    def save(body: SaveInput, version: Version, db: Db, context: Context) -> RevisionView:
        revision = context.save_revision(version, body)
        db.commit()
        return revision

    @router.get("/revisions/{revision_id}/read", response_model=RetrievedContext)
    def read(
        revision_id: UUID,
        version: Version,
        context: Context,
        key: Annotated[list[str] | None, Query(max_length=100)] = None,
    ) -> RetrievedContext:
        return context.read_revision_keys(version.id, revision_id, key or [])

    return router
