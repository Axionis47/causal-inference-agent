"""Authenticated chat HTTP boundary."""

from collections.abc import Callable
from typing import Annotated
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Depends
from fastapi.responses import Response

from backend.auth import Principal
from backend.chat.application import ChatApplication
from backend.chat.contracts import (
    ConversationDetail,
    ConversationView,
    CreateConversation,
    SendTurn,
    TurnView,
)


def router(application: Callable[..., ChatApplication]) -> APIRouter:
    router = APIRouter(tags=["chat"])
    chat = Depends(application)

    @router.get("/api/versions/{version_id}/conversations", response_model=list[ConversationView])
    def conversations(
        version_id: UUID, user: Principal, boundary: Annotated[ChatApplication, chat]
    ) -> list[ConversationView]:
        return boundary.list(user.id, version_id)

    @router.post("/api/versions/{version_id}/conversations", response_model=ConversationView, status_code=201)
    def create(
        version_id: UUID,
        body: CreateConversation,
        user: Principal,
        boundary: Annotated[ChatApplication, chat],
    ) -> ConversationView:
        return boundary.create(user.id, version_id, body)

    @router.get("/api/conversations/{conversation_id}", response_model=ConversationDetail)
    def conversation(
        conversation_id: UUID, user: Principal, boundary: Annotated[ChatApplication, chat]
    ) -> ConversationDetail:
        return boundary.open(user.id, conversation_id)

    @router.post("/api/conversations/{conversation_id}/turns", response_model=TurnView, status_code=202)
    def send(
        conversation_id: UUID, body: SendTurn, user: Principal, boundary: Annotated[ChatApplication, chat]
    ) -> TurnView:
        return boundary.send(user.id, conversation_id, body)

    @router.post(
        "/api/conversations/{conversation_id}/turns/{turn_id}/retry", response_model=TurnView, status_code=202
    )
    def retry(
        conversation_id: UUID, turn_id: UUID, user: Principal, boundary: Annotated[ChatApplication, chat]
    ) -> TurnView:
        return boundary.retry(user.id, conversation_id, turn_id)

    @router.post(
        "/api/conversations/{conversation_id}/turns/{turn_id}/apply-context",
        response_model=ConversationDetail,
    )
    def apply_context(
        conversation_id: UUID, turn_id: UUID, user: Principal, boundary: Annotated[ChatApplication, chat]
    ) -> ConversationDetail:
        return boundary.apply(user.id, conversation_id, turn_id)

    @router.get("/api/conversations/{conversation_id}/artifacts/{artifact_id}/files/{filename}")
    def artifact_file(
        conversation_id: UUID,
        artifact_id: UUID,
        filename: str,
        user: Principal,
        boundary: Annotated[ChatApplication, chat],
    ) -> Response:
        filename, raw = boundary.download(user.id, conversation_id, artifact_id, filename)
        image = filename == "figure.png"
        return Response(
            raw,
            media_type="image/png" if image else "application/octet-stream",
            headers={
                "Content-Disposition": f"{'inline' if image else 'attachment'}; filename*=UTF-8''{quote(filename, safe='')}"
            },
        )

    return router
