"""Authenticated HTTP adapter for new Analysis Runs."""

from collections.abc import Callable
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response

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
from backend.analysis_run.live_contracts import ArtifactDiscovery, ExecutionView, VerifiedArtifact
from backend.analysis_run.ports import EvidenceInvalid, LaunchConflict, RunNotFound
from backend.auth import Db, Principal
from backend.config import settings
from backend.integration import experiment_live
from backend.integration.analysis_run import ExperimentTransaction
from backend.integration.experiment_coding import view as coding_view
from backend.integration.experiment_design_store import ExperimentDesignStore
from backend.storage import LocalFiles, files


def _http[Result](action: Callable[[], Result]) -> Result:
    try:
        return action()
    except RunNotFound as error:
        raise HTTPException(404, str(error)) from None
    except LaunchConflict as error:
        raise HTTPException(409, str(error)) from None
    except EvidenceInvalid as error:
        raise HTTPException(422, str(error)) from None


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

    @routes.post("", response_model=RunBinding, status_code=201)
    def start(body: StartInput, transaction: Transaction, user: Principal) -> RunBinding:
        return _http(lambda: _launches().start(transaction, user.id, body))

    @routes.get("", response_model=RunList)
    def list_runs(
        conversation_id: UUID, transaction: Transaction, user: Principal, offset: Annotated[int, Query(ge=0)] = 0,
    ) -> RunList:
        return _http(lambda: _launches().list_runs(transaction, user.id, conversation_id, offset))

    @routes.get("/{run_id}", response_model=RunBinding)
    def detail(run_id: UUID, transaction: Transaction, user: Principal) -> RunBinding:
        return _http(lambda: runs.detail(transaction, user.id, run_id))

    @routes.get("/{run_id}/events", response_model=list[RunEvent])
    def events(
        run_id: UUID, transaction: Transaction, user: Principal, after: Annotated[int, Query(ge=0)] = 0,
    ) -> list[RunEvent]:
        return _http(lambda: runs.events(transaction, user.id, run_id, after))

    @routes.get("/{run_id}/evidence", response_model=EvidencePage)
    def evidence(
        run_id: UUID, transaction: Transaction, user: Principal, query: Annotated[EvidenceQuery, Query()],
    ) -> Response:
        result = _http(lambda: runs.evidence(transaction, user.id, run_id, "inspector", query))
        return Response(result, media_type="application/json")

    @routes.get("/{run_id}/design", response_model=DesignView)
    def design(run_id: UUID, transaction: Transaction, user: Principal) -> DesignView:
        run = _http(lambda: runs.owned_record(transaction, user.id, run_id))
        return Handoffs().view(ExperimentDesignStore(transaction.db), run)

    @routes.get("/{run_id}/design/policies/{revision}", response_model=HistoricalHandoff)
    def policy(run_id: UUID, revision: int, transaction: Transaction, user: Principal) -> HistoricalHandoff:
        run = _http(lambda: runs.owned_record(transaction, user.id, run_id))
        return _http(lambda: Handoffs().historical(ExperimentDesignStore(transaction.db), run, revision))

    @routes.get("/{run_id}/coding", response_model=CodingView)
    def coding(run_id: UUID, transaction: Transaction, user: Principal) -> CodingView:
        run = _http(lambda: runs.owned_record(transaction, user.id, run_id))
        return coding_view(transaction.db, run)

    @routes.get("/{run_id}/execution", response_model=ExecutionView)
    def execution(run_id: UUID, transaction: Transaction, user: Principal) -> ExecutionView:
        run = _http(lambda: runs.owned_record(transaction, user.id, run_id))
        return experiment_live.view(transaction.db, run)

    @routes.post("/{run_id}/execution/revoke", response_model=ExecutionView)
    def revoke_execution(run_id: UUID, transaction: Transaction, user: Principal) -> ExecutionView:
        run = _http(lambda: runs.owned_record(transaction, user.id, run_id))
        return _http(lambda: experiment_live.revoke(transaction.db, run))

    return routes


def artifacts_router() -> APIRouter:
    routes = APIRouter(prefix="/api/conversations", tags=["analysis-runs"])

    @routes.get("/{conversation_id}/analysis-results", response_model=ArtifactDiscovery)
    def published_results(
        conversation_id: UUID, transaction: Transaction, user: Principal,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> ArtifactDiscovery:
        return _http(lambda: experiment_live.discover(transaction, user.id, conversation_id, offset))

    @routes.get(
        "/{conversation_id}/analysis-runs/{run_id}/artifacts/{artifact_id}/{version}",
        response_model=VerifiedArtifact,
    )
    def exact_result(
        conversation_id: UUID, run_id: UUID, artifact_id: UUID, version: int, kind: str,
        transaction: Transaction, user: Principal,
    ) -> VerifiedArtifact:
        try:
            return _http(lambda: experiment_live.open_artifact(
                transaction, user.id, conversation_id, run_id, artifact_id, version, kind,
            ))
        except (OSError, ValueError):
            raise HTTPException(503, "The verified artifact failed its integrity check.") from None

    return routes
