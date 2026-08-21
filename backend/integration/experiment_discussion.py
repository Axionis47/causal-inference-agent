"""Project verified, conversation-bound Analysis Run results into Chat."""

from uuid import UUID

from sqlalchemy import Select, and_, select
from sqlalchemy.orm import Session

from backend.analysis_run.design_contracts import PolicyRecord
from backend.analysis_run.live_contracts import ARTIFACT_KIND, PolicyAggregate
from backend.handoffs import AnalysisBinding, AnalysisMaterial
from backend.integration import experiment_live
from backend.integration.analysis_run import ExperimentTransaction, run_titles
from backend.models import (
    ExperimentArtifact,
    ExperimentCandidate,
    ExperimentDesignState,
    ExperimentLiveIntent,
    ExperimentLiveRevocation,
    ExperimentPolicy,
    ExperimentRun,
)
from backend.storage import files


def _published(conversation: UUID) -> Select[ExperimentArtifact, ExperimentRun, ExperimentPolicy]:
    return (
        select(ExperimentArtifact, ExperimentRun, ExperimentPolicy)
        .join(ExperimentRun, ExperimentRun.id == ExperimentArtifact.run_id)
        .join(ExperimentLiveIntent, ExperimentLiveIntent.id == ExperimentArtifact.intent_id)
        .join(ExperimentCandidate, ExperimentCandidate.id == ExperimentLiveIntent.candidate_id)
        .join(ExperimentPolicy, and_(
            ExperimentPolicy.run_id == ExperimentRun.id,
            ExperimentPolicy.revision == ExperimentCandidate.policy_revision,
        ))
        .outerjoin(ExperimentLiveRevocation, ExperimentLiveRevocation.run_id == ExperimentRun.id)
        .where(ExperimentRun.conversation_id == conversation, ExperimentLiveRevocation.run_id.is_(None),
               ExperimentLiveIntent.state == "published")
    )


def _facts(result: PolicyAggregate) -> dict[str, float]:
    facts: dict[str, float] = {"source_rows": float(result.source_rows)}
    for part in result.results:
        for cell in part.cells:
            path = ".".join([part.id, *cell.index])
            facts.update({f"{path}.{name}": value for name, value in cell.metrics.items()})
            if len(facts) >= 200:
                return dict(list(facts.items())[:200])
    return facts


class ConversationAnalysisDiscussion:
    def __init__(self, db: Session):
        self.db = db

    def capture(
        self, conversation_id: UUID, identities: list[UUID], *, lock: bool = False
    ) -> dict[str, AnalysisBinding]:
        if not identities:
            return {}
        if lock:
            # Serialize final publication with revocation, then check visibility on a fresh snapshot.
            self.db.execute(
                select(ExperimentDesignState.run_id)
                .join(ExperimentRun, ExperimentRun.id == ExperimentDesignState.run_id)
                .where(ExperimentRun.conversation_id == conversation_id, ExperimentRun.id.in_(identities))
                .order_by(ExperimentDesignState.run_id)
                .with_for_update(read=True, of=ExperimentDesignState)
            ).all()
        query = _published(conversation_id).where(ExperimentRun.id.in_(identities))
        return {
            str(run): {"snapshot_hash": digest, "result_hash": checksum, "status": "published"}
            for run, digest, checksum in self.db.execute(
                query.with_only_columns(ExperimentRun.id, ExperimentPolicy.digest, ExperimentArtifact.sha256)
            )
        }

    def views(
        self, conversation_id: UUID, identities: list[UUID], bindings: dict[str, AnalysisBinding],
    ) -> list[AnalysisMaterial]:
        if not identities:
            return []
        result = {}
        titles = run_titles()
        query = (
            _published(conversation_id).where(ExperimentRun.id.in_(identities))
            .join(titles, titles.c.id == ExperimentRun.id)
            .add_columns(titles.c.title)
        )
        for artifact, run, policy, question in self.db.execute(query):
            bound = bindings.get(str(run.id))
            if bound is None or bound["snapshot_hash"] != policy.digest or bound["result_hash"] != artifact.sha256:
                continue
            verified = experiment_live.open_artifact(
                ExperimentTransaction(self.db, files()), run.owner_id, conversation_id, run.id, artifact.id, artifact.version, ARTIFACT_KIND,
            )
            stored = PolicyRecord.model_validate(policy.record)
            science = stored.scientific_policy
            result[run.id] = AnalysisMaterial(
                run.id, question, bound, {
                    "effect": [item.model_dump(mode="json") for item in science.effects],
                    "assumptions": [claim.statement for claim in science.claims if claim.basis == "conditional_assumption"],
                    "methods": [step.method.definition for step in science.steps if step.purpose == "primary"],
                },
                {"facts": _facts(verified.result), "verified_result": verified.result.model_dump(mode="json")},
            )
        return [result[identity] for identity in identities if identity in result]
