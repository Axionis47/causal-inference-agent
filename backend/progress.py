"""Stream committed status changes without keeping a database session open between reads."""

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Protocol
from uuid import UUID

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.auth import current_user
from backend.db import engine


class Progress(Protocol):
    terminal: bool


def watch[Snapshot: Progress](
    request: Request, read: Callable[[Session, UUID, Snapshot | None], Snapshot], *, missing: type[Exception],
) -> AsyncIterator[Snapshot]:
    def load(previous: Snapshot | None) -> Snapshot:
        with Session(engine()) as db:
            return read(db, current_user(request, db).id, previous)

    # Resolve the first snapshot in the sync dependency so 401/404 precede SSE headers.
    first = load(None)

    async def changes() -> AsyncIterator[Snapshot]:
        current = first
        yield current
        while not current.terminal:
            await asyncio.sleep(1)
            if await request.is_disconnected():
                return
            try:
                latest = await run_in_threadpool(load, current)
            except (HTTPException, missing):
                # A reconnect must authenticate again, including after a logout.
                return
            if latest != current:
                current = latest
                yield current

    return changes()
