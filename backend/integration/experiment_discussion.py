"""Project verified, conversation-bound Analysis Run results into Chat."""

from fractions import Fraction
from uuid import UUID

from sqlalchemy import Select, and_, select
from sqlalchemy.orm import Session

from backend.analysis_run.design_contracts import PolicyRecord
from backend.analysis_run.live_contracts import ARTIFACT_KIND, PolicyAggregate, VerifiedResult
from backend.handoffs import AnalysisBinding, AnalysisMaterial
from backend.integration import experiment_live
from backend.integration.analysis_run import ExperimentTransaction
from backend.integration.context import revision_questions
from backend.models import (
    ExperimentArtifact,
    ExperimentCandidate,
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


def _facts(result: VerifiedResult | PolicyAggregate) -> dict[str, float]:
    if isinstance(result, VerifiedResult):
        return {
            f"{label}.{metric}": float(Fraction(int(value.numerator), int(value.denominator)))
            for label, statistic in (("primary", result.primary), ("placebo", result.placebo))
            for metric, value in (("effect", statistic.effect), ("p_value", statistic.p_value))
        }
    facts: dict[str, float] = {"source_rows": float(result.source_rows)}
    for part in result.results:
        for cell in part.cells:
            path = ".".join([part.id, *cell.index])
            facts.update({f"{path}.{name}": value for name, value in cell.metrics.items()})
            if len(facts) >= 200:
                return dict(list(facts.items())[:200])
    return facts


def views(
    db: Session, conversation: UUID, identities: list[UUID], bindings: dict[str, AnalysisBinding] | None,
) -> list[AnalysisMaterial]:
    if bindings is None or not identities:
        return []
    result = []
    rows = list(db.execute(_published(conversation).where(ExperimentRun.id.in_(identities))))
    questions = revision_questions(db, {run.context_revision_id for _, run, _ in rows})
    for artifact, run, policy in rows:
        bound = bindings.get(str(run.id))
        if bound is None or bound["snapshot_hash"] != policy.digest or bound["result_hash"] != artifact.sha256:
            continue
        verified = experiment_live.open_artifact(
            ExperimentTransaction(db, files()), run.owner_id, conversation, run.id, artifact.id, artifact.version, ARTIFACT_KIND,
        )
        stored = PolicyRecord.model_validate(policy.record)
        science = stored.scientific_policy
        result.append(AnalysisMaterial(
            run.id, questions[run.context_revision_id], bound, {
                "effect": [item.model_dump(mode="json") for item in science.effects],
                "assumptions": [claim.statement for claim in science.claims if claim.basis == "conditional_assumption"],
                "methods": [step.method.definition for step in science.steps if step.purpose == "primary"],
                "policy_digest": stored.digest,
            },
            {"facts": _facts(verified.result), "verified_result": verified.result.model_dump(mode="json")},
        ))
    return result


class ConversationAnalysisDiscussion:
    def __init__(self, db: Session):
        self.db = db

    def capture(self, conversation_id: UUID) -> dict[str, AnalysisBinding]:
        return {
            str(run.id): {"snapshot_hash": policy.digest, "result_hash": artifact.sha256, "status": "published"}
            for artifact, run, policy in self.db.execute(_published(conversation_id))
        }

    def views(
        self, conversation_id: UUID, identities: list[UUID], bindings: dict[str, AnalysisBinding] | None,
    ) -> list[AnalysisMaterial]:
        if bindings is None or not identities:
            return []
        result = []
        rows = list(self.db.execute(_published(conversation_id).where(ExperimentRun.id.in_(identities))))
        questions = revision_questions(self.db, {run.context_revision_id for _, run, _ in rows})
        for artifact, run, policy in rows:
            bound = bindings.get(str(run.id))
            if bound is None or bound["snapshot_hash"] != policy.digest or bound["result_hash"] != artifact.sha256:
                continue
            verified = experiment_live.open_artifact(
                ExperimentTransaction(self.db, files()), run.owner_id, conversation_id, run.id, artifact.id, artifact.version, ARTIFACT_KIND,
            )
            stored = PolicyRecord.model_validate(policy.record)
            science = stored.scientific_policy
            result.append(AnalysisMaterial(
                run.id, questions[run.context_revision_id], bound, {
                    "effect": [item.model_dump(mode="json") for item in science.effects],
                    "assumptions": [claim.statement for claim in science.claims if claim.basis == "conditional_assumption"],
                    "methods": [step.method.definition for step in science.steps if step.purpose == "primary"],
                    "policy_digest": stored.digest,
                },
                {"facts": _facts(verified.result), "verified_result": verified.result.model_dump(mode="json")},
            ))
        return result
