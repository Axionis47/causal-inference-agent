"""Authenticated HTTP adapter for new Analysis Runs."""

from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from fastapi.sse import EventSourceResponse
from sqlalchemy.orm import Session

from backend.analysis_run.application import AnalysisRuns
from backend.analysis_run.coding_contracts import CodingView
from backend.analysis_run.contracts import (
    CAPABILITY_SCOPE,
    DESIGN_SCOPE,
    LIVE_SCOPE,
    EvidencePage,
    EvidenceQuery,
    RunBinding,
    RunEvent,
    RunList,
    StartInput,
)
from backend.analysis_run.design_contracts import DesignView, HistoricalHandoff
from backend.analysis_run.handoffs import Handoffs
from backend.analysis_run.live_contracts import (
    ArtifactDiscovery,
    ExecutionView,
    RunProgress,
    VerifiedArtifact,
)
from backend.analysis_run.ports import RunNotFound, RunRecord
from backend.auth import Db, Principal
from backend.config import settings
from backend.integration import experiment_live
from backend.integration.analysis_run import ExperimentTransaction
from backend.integration.experiment_coding import view as coding_view
from backend.integration.experiment_design_store import ExperimentDesignStore
from backend.integration.experiment_progress import run_progress
from backend.progress import watch
from backend.storage import LocalFiles, files


def _transaction(db: Db, storage: Annotated[LocalFiles, Depends(files)]) -> ExperimentTransaction:
    return ExperimentTransaction(db, storage)


Transaction = Annotated[ExperimentTransaction, Depends(_transaction)]


def _launches() -> AnalysisRuns:
    flags = settings()
    if flags.experiment_design_enabled and flags.experiment_coding_enabled and flags.experiment_live_enabled:
        return AnalysisRuns(LIVE_SCOPE)
    return AnalysisRuns(DESIGN_SCOPE if flags.experiment_design_enabled else CAPABILITY_SCOPE)


def router() -> APIRouter:
    routes = APIRouter(prefix="/api/analysis-runs", tags=["analysis-runs"])
    runs = AnalysisRuns()

    @routes.post("", status_code=201)
    def start(body: StartInput, transaction: Transaction, user: Principal) -> RunBinding:
        return _launches().start(transaction, user.id, body)

    @routes.get("")
    def list_runs(
        conversation_id: UUID,
        transaction: Transaction,
        user: Principal,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> RunList:
        return _launches().list_runs(transaction, user.id, conversation_id, offset)

    @routes.get("/{run_id}")
    def detail(run_id: UUID, transaction: Transaction, user: Principal) -> RunBinding:
        return runs.detail(transaction, user.id, run_id)

    def subscribe(
        request: Request,
        run_id: UUID,
        storage: Annotated[LocalFiles, Depends(files)],
    ) -> AsyncIterator[RunProgress]:
        def read(db: Session, owner: UUID, previous: RunProgress | None) -> RunProgress:
            transaction = ExperimentTransaction(db, storage)
            run = runs.owned_record(transaction, owner, run_id)
            return run_progress(transaction, run, previous)

        return watch(request, read, missing=RunNotFound)

    @routes.get("/{run_id}/progress", response_class=EventSourceResponse)
    async def progress(
        changes: Annotated[AsyncIterator[RunProgress], Depends(subscribe)],
    ) -> AsyncIterator[RunProgress]:
        async for state in changes:
            yield state

    @routes.get("/{run_id}/events")
    def events(
        run_id: UUID,
        transaction: Transaction,
        user: Principal,
        after: Annotated[int, Query(ge=0)] = 0,
    ) -> list[RunEvent]:
        return runs.events(transaction, user.id, run_id, after)

    @routes.get("/{run_id}/evidence", response_model=EvidencePage)
    def evidence(
        run_id: UUID,
        transaction: Transaction,
        user: Principal,
        query: Annotated[EvidenceQuery, Query()],
    ) -> Response:
        result = runs.evidence(transaction, user.id, run_id, "inspector", query)
        return Response(result, media_type="application/json")

    def owned(run_id: UUID, transaction: Transaction, user: Principal) -> RunRecord:
        return runs.owned_record(transaction, user.id, run_id)

    Run = Annotated[RunRecord, Depends(owned)]

    @routes.get("/{run_id}/design")
    def design(run: Run, transaction: Transaction) -> DesignView:
        return Handoffs().view(ExperimentDesignStore(transaction.db), run)

    @routes.get("/{run_id}/design/policies/{revision}")
    def policy(run_id: UUID, revision: int, transaction: Transaction, user: Principal) -> HistoricalHandoff:
        run = owned(run_id, transaction, user)
        return Handoffs().historical(ExperimentDesignStore(transaction.db), run, revision)

    @routes.get("/{run_id}/coding")
    def coding(run: Run, transaction: Transaction) -> CodingView:
        return coding_view(transaction.db, run)

    @routes.get("/{run_id}/execution")
    def execution(run: Run, transaction: Transaction) -> ExecutionView:
        return experiment_live.view(transaction.db, run)

    @routes.post("/{run_id}/execution/revoke")
    def revoke_execution(run: Run, transaction: Transaction) -> ExecutionView:
        return experiment_live.revoke(transaction.db, run)

    return routes


def artifacts_router() -> APIRouter:
    routes = APIRouter(prefix="/api/conversations", tags=["analysis-runs"])

    @routes.get("/{conversation_id}/analysis-results")
    def published_results(
        conversation_id: UUID,
        transaction: Transaction,
        user: Principal,
        offset: Annotated[int, Query(ge=0)] = 0,
        search: Annotated[str, Query(max_length=200)] = "",
    ) -> ArtifactDiscovery:
        return experiment_live.discover(transaction, user.id, conversation_id, offset, search.strip())

    @routes.get(
        "/{conversation_id}/analysis-runs/{run_id}/artifacts/{artifact_id}/{version}",
    )
    def exact_result(
        conversation_id: UUID,
        run_id: UUID,
        artifact_id: UUID,
        version: int,
        kind: str,
        transaction: Transaction,
        user: Principal,
    ) -> VerifiedArtifact:
        try:
            return experiment_live.open_artifact(
                transaction,
                user.id,
                conversation_id,
                run_id,
                artifact_id,
                version,
                kind,
            )
        except (OSError, ValueError):
            raise HTTPException(503, "The verified artifact failed its integrity check.") from None

    return routes
