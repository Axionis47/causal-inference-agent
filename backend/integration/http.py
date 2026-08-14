"""Assemble HTTP adapters with production dependencies."""

from typing import Annotated

from fastapi import APIRouter, Depends

from backend.analysis_run.routes import artifacts_router
from backend.analysis_run.routes import router as analysis_run_router
from backend.auth import Db
from backend.chat.application import ChatApplication
from backend.chat.routes import router as chat_router
from backend.context.application import ContextLibrary
from backend.context.routes import router as context_router
from backend.datasets.application import DatasetLibrary
from backend.datasets.routes import router as datasets_router
from backend.integration.chat import chat_application
from backend.integration.context import context_library
from backend.integration.datasets import dataset_library, dataset_reader
from backend.storage import LocalFiles, files


def library(db: Db, storage: Annotated[LocalFiles, Depends(files)]) -> DatasetLibrary:
    return dataset_library(db, storage)


def context(db: Db, storage: Annotated[LocalFiles, Depends(files)]) -> ContextLibrary:
    return context_library(db, storage)


def chat(db: Db) -> ChatApplication:
    return chat_application(db)


def routers() -> tuple[APIRouter, ...]:
    return (
        datasets_router(library),
        context_router(dataset_reader, context),
        chat_router(chat),
        analysis_run_router(),
        artifacts_router(),
    )
