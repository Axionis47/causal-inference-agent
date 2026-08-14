from collections.abc import Callable
from typing import Annotated
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import Response

from backend.auth import Principal
from backend.config import settings
from backend.contracts import DatasetList, DatasetView, Preview
from backend.datasets.application import DatasetLibrary

Page = Annotated[int, Query(ge=1, le=100_000)]
PageSize = Annotated[int, Query(ge=1, le=100)]


def router(dataset_library: Callable[..., DatasetLibrary]) -> APIRouter:
    routes = APIRouter(prefix="/api/datasets", tags=["datasets"])
    Library = Annotated[DatasetLibrary, Depends(dataset_library)]

    @routes.get("", response_model=DatasetList)
    def list_datasets(
        library: Library,
        user: Principal,
        page: Page = 1,
        page_size: PageSize = 20,
        search: Annotated[str, Query(max_length=200)] = "",
    ) -> DatasetList:
        return library.list(user.id, page, page_size, search)

    @routes.post("", response_model=DatasetView, status_code=201)
    def upload_dataset(
        library: Library,
        user: Principal,
        title: Annotated[str, Form(min_length=1, max_length=200)],
        submission_id: Annotated[UUID, Form()],
        file: Annotated[UploadFile, File()],
    ) -> DatasetView:
        try:
            content = file.file.read(settings().max_upload_bytes + 1)
            return library.upload(user.id, submission_id, title, file.filename or "", content)
        finally:
            file.file.close()

    @routes.get("/{dataset_id}", response_model=DatasetView)
    def get_dataset(dataset_id: UUID, library: Library, user: Principal) -> DatasetView:
        return library.get(user.id, dataset_id)

    @routes.get("/{dataset_id}/preview", response_model=Preview)
    def get_preview(
        dataset_id: UUID, library: Library, user: Principal, page: Page = 1, page_size: PageSize = 25
    ) -> Preview:
        return library.preview(user.id, dataset_id, page, page_size)

    @routes.get("/{dataset_id}/file")
    def download(dataset_id: UUID, library: Library, user: Principal) -> Response:
        filename, content = library.download(user.id, dataset_id)
        return Response(
            content,
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}"},
        )

    return routes
