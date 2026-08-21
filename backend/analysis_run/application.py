"""Own launch authorization, the immutable binding, and the Run journal."""

from dataclasses import replace
from datetime import UTC, datetime
from secrets import token_hex
from uuid import UUID, uuid4

from backend.analysis_run.contracts import (
    CAPABILITY_SCOPE,
    LIVE_SCOPE,
    POLICY_CONTRACT,
    SELECTION_CONTRACT,
    EvidenceQuery,
    ReaderPurpose,
    RunBinding,
    RunEvent,
    RunList,
    SelectionPreview,
    StartInput,
)
from backend.analysis_run.evidence import evidence_bytes
from backend.analysis_run.ports import FrozenInputs, LaunchConflict, RunNotFound, RunRecord, RunTransaction
from backend.handoffs import ConversationScope

RUN_PAGE_SIZE = 30


class AnalysisRuns:
    def __init__(self, scope: str = CAPABILITY_SCOPE) -> None:
        self.scope = scope

    def _selection(
        self, transaction: RunTransaction, owner: UUID, conversation: ConversationScope,
    ) -> tuple[FrozenInputs, str] | None:
        if conversation.context_revision_id is None:
            return None
        inputs = transaction.frozen(owner, conversation.version_id, conversation.context_revision_id)
        inputs = replace(inputs, task=conversation.question)
        if not inputs.question.strip():
            return None
        return inputs, inputs.selection_sha256(owner, conversation.id, self.scope)

    def list_runs(self, transaction: RunTransaction, owner: UUID, conversation_id: UUID, offset: int) -> RunList:
        conversation = transaction.conversation(owner, conversation_id)
        applied = self._selection(transaction, owner, conversation)
        preview = None
        if applied is not None:
            selection, selection_sha256 = applied
            preview = SelectionPreview(
                question_id=selection.task.id if selection.task else None,
                question_revision=selection.task.revision if selection.task else None,
                question=selection.question,
                dataset_id=selection.version.dataset_id,
                version_id=selection.version.id,
                dataset_version_number=selection.version.number,
                context_revision_id=selection.revision.id,
                context_revision_number=selection.revision.number,
                live_execution=self.scope == LIVE_SCOPE,
                fingerprint=selection_sha256,
            )
        runs = transaction.recent(owner, conversation.id, offset, RUN_PAGE_SIZE + 1)
        return RunList(
            selection=preview,
            runs=runs[:RUN_PAGE_SIZE],
            next_offset=offset + RUN_PAGE_SIZE if len(runs) > RUN_PAGE_SIZE else None,
        )

    def start(self, transaction: RunTransaction, owner: UUID, body: StartInput) -> RunBinding:
        # Serialize with Apply and competing Starts before checking for a replay.
        conversation = transaction.conversation(owner, body.conversation_id, lock=True)
        run = transaction.submission(owner, conversation.id, body.submission_id)
        if run is not None:
            if run.selection_sha256 != body.expected_selection_fingerprint:
                raise LaunchConflict("This submission was already used for a different selection.")
            return self._binding(run, self.frozen_inputs(transaction, owner, run))
        applied = self._selection(transaction, owner, conversation)
        if applied is None:
            raise LaunchConflict("Apply a Context Pack with a finalized Question before starting Analysis.")
        selection, selection_sha256 = applied
        if selection_sha256 != body.expected_selection_fingerprint:
            raise LaunchConflict("The applied selection changed. Review it before starting Analysis.")
        run = RunRecord(
            id=uuid4(),
            owner_id=owner,
            conversation_id=conversation.id,
            version_id=selection.version.id,
            context_revision_id=selection.revision.id,
            submission_id=body.submission_id,
            selection_sha256=selection_sha256,
            dataset_sha256=selection.version.sha256,
            context_sha256=selection.context_sha256,
            question_id=selection.task.id if selection.task else None,
            question_sha256=selection.question_sha256,
            column_roster_sha256=selection.column_roster_sha256,
            column_count=len(selection.column_roster),
            selection_contract=SELECTION_CONTRACT,
            policy_contract=POLICY_CONTRACT,
            capability_scope=self.scope,
            cursor_key=token_hex(32),
            created_at=datetime.now(UTC),
        )
        event = RunEvent(
            run_id=run.id,
            sequence=1,
            actor_id=owner,
            stage="evidence_ready",
            operation_id=body.submission_id,
            context_revision_id=run.context_revision_id,
            summary="Bound the applied Question, Dataset version, and Context Pack.",
            created_at=run.created_at,
        )
        binding = self._binding(run, selection)
        transaction.append_launch(run, event)
        return binding

    def owned_record(self, transaction: RunTransaction, owner: UUID, identity: UUID) -> RunRecord:
        run = transaction.owned_run(owner, identity)
        if run is None:
            raise RunNotFound("Analysis Run not found.")
        conversation = transaction.conversation(owner, run.conversation_id)
        if conversation.version_id != run.version_id:
            raise OSError("The Run's Dataset version does not match its Conversation.")
        return run

    def frozen_inputs(self, transaction: RunTransaction, owner: UUID, run: RunRecord) -> FrozenInputs:
        selection = transaction.frozen(owner, run.version_id, run.context_revision_id)
        if run.question_id:
            task = transaction.question(run.conversation_id, run.question_id)
            if not task or task.context_revision_id != run.context_revision_id:
                raise OSError("The frozen question is unavailable.")
            selection = replace(selection, task=task)
        if run.selection_contract == SELECTION_CONTRACT and selection.selection_sha256(
            owner, run.conversation_id, run.capability_scope,
        ) != run.selection_sha256:
            raise OSError("The saved launch no longer matches its exact inputs.")
        if (
            selection.version.sha256 != run.dataset_sha256
            or selection.context_sha256 != run.context_sha256
            or selection.question_sha256 != run.question_sha256
            or selection.column_roster_sha256 != run.column_roster_sha256
            or len(selection.column_roster) != run.column_count
        ):
            raise OSError("Stored Analysis Run inputs do not match the frozen binding.")
        return selection

    def _binding(self, run: RunRecord, selection: FrozenInputs) -> RunBinding:
        return RunBinding(
            id=run.id,
            context_revision_id=run.context_revision_id,
            created_at=run.created_at,
            owner_id=run.owner_id,
            conversation_id=run.conversation_id,
            version_id=run.version_id,
            dataset_id=selection.version.dataset_id,
            dataset_version_number=selection.version.number,
            dataset_sha256=run.dataset_sha256,
            context_pack_id=selection.revision.pack_id,
            context_revision_number=selection.revision.number,
            context_sha256=run.context_sha256,
            question=selection.question,
            question_id=run.question_id,
            question_revision=selection.task.revision if selection.task else None,
            question_sha256=run.question_sha256,
            column_count=run.column_count,
            column_roster_sha256=run.column_roster_sha256,
            selection_sha256=run.selection_sha256,
            selection_contract=run.selection_contract,
            policy_contract=run.policy_contract,
            capability_scope=run.capability_scope,
        )

    def detail(self, transaction: RunTransaction, owner: UUID, identity: UUID) -> RunBinding:
        run = self.owned_record(transaction, owner, identity)
        return self._binding(run, self.frozen_inputs(transaction, owner, run))

    def events(self, transaction: RunTransaction, owner: UUID, identity: UUID, after: int) -> list[RunEvent]:
        run = self.owned_record(transaction, owner, identity)
        return transaction.events(run.id, after, 32)

    def evidence(
        self, transaction: RunTransaction, owner: UUID, identity: UUID, purpose: ReaderPurpose, query: EvidenceQuery,
    ) -> bytes:
        run = self.owned_record(transaction, owner, identity)
        selected = self.frozen_inputs(transaction, owner, run)
        return evidence_bytes(run, owner, purpose, selected, transaction.source_text, query)
