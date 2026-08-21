"""Authenticated chat HTTP boundary."""

from collections.abc import AsyncIterator, Callable
from typing import Annotated
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from fastapi.sse import EventSourceResponse

from backend.auth import Principal
from backend.chat.application import ChatApplication
from backend.chat.contracts import (
    ConversationDetail,
    ConversationView,
    CreateConversation,
    SaveQuestion,
    SendTurn,
    TurnProgress,
    TurnView,
)
from backend.chat.ports import ChatNotFound
from backend.progress import watch


def router(application: Callable[..., ChatApplication]) -> APIRouter:
    router = APIRouter(tags=["chat"])
    Chat = Annotated[ChatApplication, Depends(application)]

    @router.get("/api/versions/{version_id}/conversations")
    def conversations(version_id: UUID, user: Principal, boundary: Chat) -> list[ConversationView]:
        return boundary.list(user.id, version_id)

    @router.post("/api/versions/{version_id}/conversations", status_code=201)
    def create(
        version_id: UUID,
        body: CreateConversation,
        user: Principal,
        boundary: Chat,
    ) -> ConversationView:
        return boundary.create(user.id, version_id, body)

    @router.get("/api/conversations/{conversation_id}")
    def conversation(conversation_id: UUID, user: Principal, boundary: Chat) -> ConversationDetail:
        return boundary.open(user.id, conversation_id)

    @router.post("/api/conversations/{conversation_id}/questions")
    def save_question(
        conversation_id: UUID, body: SaveQuestion, user: Principal, boundary: Chat,
    ) -> ConversationDetail:
        return boundary.save_question(user.id, conversation_id, body)

    @router.post("/api/conversations/{conversation_id}/turns", status_code=202)
    def send(conversation_id: UUID, body: SendTurn, user: Principal, boundary: Chat) -> TurnView:
        return boundary.send(user.id, conversation_id, body)

    def subscribe(request: Request, conversation_id: UUID, turn_id: UUID) -> AsyncIterator[TurnProgress]:
        return watch(
            request,
            lambda db, owner, _: application(db).progress(owner, conversation_id, turn_id),
            missing=ChatNotFound,
        )

    @router.get(
        "/api/conversations/{conversation_id}/turns/{turn_id}/progress", response_class=EventSourceResponse
    )
    async def turn_progress(
        changes: Annotated[AsyncIterator[TurnProgress], Depends(subscribe)],
    ) -> AsyncIterator[TurnProgress]:
        async for progress in changes:
            yield progress

    @router.post("/api/conversations/{conversation_id}/turns/{turn_id}/retry", status_code=202)
    def retry(conversation_id: UUID, turn_id: UUID, user: Principal, boundary: Chat) -> TurnView:
        return boundary.retry(user.id, conversation_id, turn_id)

    @router.post("/api/conversations/{conversation_id}/turns/{turn_id}/apply-context")
    def apply_context(
        conversation_id: UUID, turn_id: UUID, user: Principal, boundary: Chat
    ) -> ConversationDetail:
        return boundary.apply(user.id, conversation_id, turn_id)

    @router.get("/api/conversations/{conversation_id}/artifacts/{artifact_id}/files/{filename}")
    def artifact_file(
        conversation_id: UUID,
        artifact_id: UUID,
        filename: str,
        user: Principal,
        boundary: Chat,
    ) -> Response:
        raw = boundary.download(user.id, conversation_id, artifact_id, filename)
        image = filename == "figure.png"
        return Response(
            raw,
            media_type="image/png" if image else "application/octet-stream",
            headers={
                "Content-Disposition": f"{'inline' if image else 'attachment'}; filename*=UTF-8''{quote(filename, safe='')}"
            },
        )

    return router
