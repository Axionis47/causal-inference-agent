"""Context review, source access, and preparation submission use cases."""

import hashlib
from dataclasses import dataclass
from typing import Literal
from uuid import UUID, uuid4, uuid5

from backend.context.contracts import (
    ContextContent,
    ContextStatus,
    PreparationView,
    PrepareInput,
    QuestionSelection,
    RetrievedContext,
    RevisionView,
    SaveInput,
    SourceReference,
    SourceText,
    SourceView,
    WorkspaceView,
    column_identities,
    statement_entries,
)
from backend.context.domain import resolve_question, revise_content, validate_evidence
from backend.context.extraction import ASSESS, EXTRACT, schema_digest
from backend.context.persistence import (
    ContextPreparationQueue,
    ContextRepository,
    ContextSourceStore,
    NewRevision,
    Pack,
    Preparation,
    StoredRevision,
    StoredSource,
    now,
)
from backend.context.ports import (
    ChatContextProposal,
    ContextConflict,
    ContextNotFound,
)
from backend.context.selection import project_context, related_to
from backend.datasets.ports import DatasetVersionRef
from backend.fingerprints import fingerprint


@dataclass(frozen=True)
class ContextSettings:
    source_bytes: int
    max_sources: int
    max_characters: int
    model: str


def check_parent(pack: Pack, expected: UUID | None) -> None:
    if pack.current_revision_id != expected:
        raise ContextConflict(
            "Context changed. Reload the current revision before saving; your edits have not been merged."
        )


def stored_revision(repository: ContextRepository, version: UUID, revision_id: UUID) -> StoredRevision:
    revision = repository.revision(version, revision_id)
    if revision is None:
        raise ContextNotFound("Context revision not found.")
    return revision


class ContextLibrary:
    """Stage writes on the caller's transaction and return detached values."""

    def __init__(
        self,
        repository: ContextRepository,
        sources: ContextSourceStore,
        queue: ContextPreparationQueue,
        config: ContextSettings,
    ):
        self.repository, self.sources, self.queue, self.config = repository, sources, queue, config

    def _source(self, version: UUID, source_id: UUID) -> StoredSource:
        source = self.repository.sources(version, [source_id]).get(source_id)
        if source is None:
            raise ContextNotFound("Source not found.")
        return source

    def _source_bytes(self, source: StoredSource) -> bytes:
        return self.sources.read(source.storage_key, source.view.sha256)

    def source_text(self, version: UUID, source_id: UUID) -> SourceText:
        source = self._source(version, source_id)
        return SourceText(source=source.view, text=self._source_bytes(source).decode("utf-8"))

    def download_source(self, version: UUID, source_id: UUID) -> tuple[str, bytes]:
        source = self._source(version, source_id)
        return source.view.filename, self._source_bytes(source)

    def upload_source(
        self,
        version: UUID,
        submission: UUID,
        title: str,
        filename: str,
        kind: Literal["file", "note"],
        content: bytes,
    ) -> SourceView:
        title = title.strip()
        filename = filename.replace("\\", "/").split("/")[-1]
        if (
            not title
            or len(title) > 200
            or not filename
            or len(filename) > 255
            or any(ord(c) < 32 for c in filename)
        ):
            raise ValueError("Supply a title and valid filename.")
        if not filename.lower().endswith((".txt", ".md")):
            raise ValueError("Choose a .txt or .md source.")
        if not content or len(content) > self.config.source_bytes:
            raise ValueError("Choose a nonempty source up to 1 MiB.")
        try:
            decoded = content.decode("utf-8")
        except UnicodeError as exc:
            raise ValueError("Sources must be UTF-8 text.") from exc
        if "\x00" in decoded or not decoded.strip("\ufeff \t\r\n"):
            raise ValueError("The source must contain readable text without NUL bytes.")
        checksum = hashlib.sha256(content).hexdigest()
        self.repository.lock_pack(version)
        identity = uuid5(version, f"source:{submission}")
        existing = self.repository.sources(version, [identity]).get(identity)
        if existing:
            saved = existing.view
            if (saved.title, saved.filename, saved.kind, saved.sha256) != (title, filename, kind, checksum):
                raise ContextConflict("This submission was saved with different source content.")
            return saved
        if self.repository.source_count(version) >= self.config.max_sources:
            raise ValueError("This dataset version already has ten sources.")
        key = f"context/{version}/{identity}/{checksum}"
        self.sources.put(key, content)
        view = SourceView(
            id=identity,
            version_id=version,
            title=title,
            filename=filename,
            kind=kind,
            sha256=checksum,
            size_bytes=len(content),
            character_count=len(decoded),
            created_at=now(),
        )
        self.repository.add_source(StoredSource(view, key), submission)
        return view

    def current_revision_id(self, version_id: UUID) -> UUID | None:
        return self.repository.current_revision_id(version_id)

    def require_revision(self, version_id: UUID, revision_id: UUID) -> None:
        record = stored_revision(self.repository, version_id, revision_id)
        ContextContent.model_validate(record.content)

    def _revision_view(
        self, revision: StoredRevision, sources: list[StoredSource] | None = None
    ) -> RevisionView:
        if sources is None:
            sources = self.repository.revision_sources(revision.summary.id)
        return RevisionView(
            **revision.summary.model_dump(),
            version_id=revision.version_id,
            schema_version=revision.schema_version,
            content=ContextContent.model_validate(revision.content),
            sources={str(source.view.id): source.view for source in sources},
        )

    def revision(self, version_id: UUID, revision_id: UUID) -> RevisionView:
        return self._revision_view(stored_revision(self.repository, version_id, revision_id))

    def status(self, version_id: UUID) -> ContextStatus:
        return self.repository.status(version_id)

    def workspace(self, version: DatasetVersionRef) -> WorkspaceView:
        current_revision_id = self.current_revision_id(version.id)
        sources, current_source_ids = self.repository.workspace_sources(version.id, current_revision_id)
        return WorkspaceView(
            version_id=version.id,
            current_revision_id=current_revision_id,
            current_source_ids=current_source_ids,
            sources=sources,
            revisions=self.repository.revisions(version.id),
            preparations=self.repository.preparations(version.id),
            columns=column_identities(version.id, version.columns),
        )

    def _validate_evidence(self, content: ContextContent, sources: list[StoredSource]) -> None:
        validate_evidence(
            content, {str(source.view.id): self._source_bytes(source).decode("utf-8") for source in sources}
        )

    def save_revision(self, version: DatasetVersionRef, body: SaveInput) -> RevisionView:
        return self._save_revision(version, body, "Applied analysis question.")

    def _save_revision(
        self,
        version: DatasetVersionRef,
        body: SaveInput,
        source_text: str,
        *,
        preserve_review_state: bool = False,
    ) -> RevisionView:
        pack = self.repository.lock_pack(version.id)
        digest = fingerprint(body.model_dump(mode="json"))
        existing = self.repository.revision_by_submission(pack.id, body.submission_id)
        if existing:
            if existing.request_hash != digest:
                raise ContextConflict("This submission already saved different changes.")
            return self._revision_view(existing)
        check_parent(pack, body.expected_revision_id)
        parent = stored_revision(self.repository, version.id, body.expected_revision_id)
        state = parent.summary.state if preserve_review_state else body.state
        identity = uuid5(pack.id, f"revision:{body.submission_id}")
        previous = ContextContent.model_validate(parent.content)
        content = revise_content(previous, body.analysis_brief, body.edits,
                                 version.owner_id, identity, source_text)
        if body.leave_remaining_unresolved or state == "reviewed":
            for _, statement in statement_entries(content):
                if statement.status != "proposed":
                    continue
                if not body.leave_remaining_unresolved:
                    raise ValueError("Review the remaining proposals or explicitly leave them unresolved.")
                statement.status = "unresolved"
                statement.review_source = SourceReference(
                    kind="review",
                    id=identity,
                    author_id=version.owner_id,
                    text="Explicitly left unresolved during review.",
                )
        if body.temporal is not None:
            content.temporal = None if body.temporal == "remove" else body.temporal
        if content.temporal and not content.timing_supported(version.columns):
            raise ValueError("Select a reviewed, undisputed study process and valid timing columns or remove the timing declaration.")
        if state == parent.summary.state and content == previous:
            raise ValueError("There are no context or review-state changes to save.")
        if body.analysis_brief is None:
            # A historical brief belongs only to its exact revision.
            content.analysis_brief = None
        sources = self.repository.revision_sources(parent.summary.id)
        self._validate_evidence(content, sources)
        saved = self.repository.append_revision(
            pack,
            parent,
            NewRevision(
                identity,
                body.submission_id,
                digest,
                version.owner_id,
                content.model_dump(mode="json"),
                [source.view.id for source in sources],
                state,
            ),
        )
        return self._revision_view(saved, sources)

    def validate_proposal(self, version: DatasetVersionRef, proposal: ChatContextProposal) -> None:
        parent = stored_revision(self.repository, version.id, proposal.base_revision_id)
        identity = uuid5(proposal.turn_id, "proposal-validation")
        content = revise_content(
            ContextContent.model_validate(parent.content), proposal.brief, proposal.edits,
            version.owner_id, identity, proposal.supporting_passage,
        )
        self._validate_evidence(content, self.repository.revision_sources(parent.summary.id))

    def stage_chat_application(
        self, version: DatasetVersionRef, proposal: ChatContextProposal,
    ) -> tuple[UUID, QuestionSelection | None]:
        if not proposal.edits:
            self.validate_proposal(version, proposal)
            return proposal.base_revision_id, proposal.brief
        provenance = f"Applied chat proposal {proposal.turn_id}. User message: {proposal.message}"
        changes = [
            edit.model_copy(update={"reason": f"{provenance}\n{edit.reason}"[:10000]})
            for edit in proposal.edits
        ]
        saved = self._save_revision(
            version,
            SaveInput(
                submission_id=uuid5(proposal.turn_id, "apply-context"),
                expected_revision_id=proposal.base_revision_id,
                edits=changes,
            ),
            provenance,
            preserve_review_state=True,
        )
        question = resolve_question(saved.content, proposal.brief, changes, saved.id) if proposal.brief else None
        return saved.id, question

    def prepare(self, version: DatasetVersionRef, body: PrepareInput) -> PreparationView:
        pack = self.repository.lock_pack(version.id)
        digest = fingerprint(body.model_dump(mode="json"))
        identity = uuid5(pack.id, f"prepare:{body.submission_id}")
        existing = self.repository.preparation(identity)
        if existing:
            if existing.request_hash != digest:
                raise ContextConflict("This preparation submission has different inputs.")
            return existing.view()
        check_parent(pack, body.expected_revision_id)
        if len(body.source_ids) != len(set(body.source_ids)):
            raise ValueError("Select each source once.")
        previous = (
            self.repository.revision_sources(body.expected_revision_id) if body.expected_revision_id else []
        )
        if {source.view.id for source in previous}.intersection(body.source_ids):
            raise ValueError("Select new sources; included sources are already preserved in the pack.")
        selected = self.repository.sources(version.id, body.source_ids)
        if len(selected) != len(body.source_ids):
            raise ContextNotFound("Source not found.")
        sources = [selected[sid] for sid in body.source_ids]
        all_sources = [*previous, *sources]
        if (
            len(all_sources) > self.config.max_sources
            or sum(source.view.character_count for source in all_sources) > self.config.max_characters
        ):
            raise ValueError(
                "Preparation supports at most ten sources and 100,000 decoded characters. Sources were not truncated."
            )
        if self.repository.has_active_preparation(pack.id):
            raise ContextConflict("A preparation is already queued or running for this version.")
        operation = Preparation(
            id=identity,
            pack_id=pack.id,
            base_revision_id=body.expected_revision_id,
            submission_id=body.submission_id,
            request_hash=digest,
            author_id=version.owner_id,
            trace_id=uuid4(),
            inputs={
                "version_id": str(version.id),
                "columns": list(version.columns),
                "sources": {
                    str(source.view.id): {
                        "title": source.view.title,
                        "sha256": source.view.sha256,
                        "text": self._source_bytes(source).decode("utf-8"),
                    }
                    for source in sources
                },
                "source_ids": [str(source.view.id) for source in all_sources],
                "model": self.config.model,
                "extractor_version": "keyed-context-10",
                "extract_prompt": EXTRACT,
                "assess_prompt": ASSESS,
                "schema_digest": schema_digest(),
            },
        )
        operation.job_id = self.queue.enqueue(operation.id)
        self.repository.add_preparation(operation)
        return operation.view()

    def _preparation(self, version: UUID, identity: UUID) -> Preparation:
        operation = self.repository.preparation(identity, version_id=version)
        if operation is None:
            raise ContextNotFound("Preparation not found.")
        return operation

    def preparation(self, version: UUID, identity: UUID) -> PreparationView:
        return self._preparation(version, identity).view()

    def retry_preparation(self, version: UUID, identity: UUID) -> PreparationView:
        pack = self.repository.lock_pack(version)
        operation = self._preparation(version, identity)
        if operation.status != "failed":
            return operation.view()
        check_parent(pack, operation.base_revision_id)
        if operation.calls >= 4 or operation.stage == "rejected":
            raise ContextConflict(
                "This preparation exhausted its bounded attempts. Start a new preparation after reviewing the failure."
            )
        if self.repository.has_active_preparation(pack.id):
            raise ContextConflict("Another preparation is active.")
        operation.status, operation.error, operation.updated_at = "queued", None, now()
        operation.job_id = self.queue.enqueue(operation.id)
        self.repository.update_preparation(operation)
        return operation.view()

    def read_revision_keys(self, version_id: UUID, revision_id: UUID, keys: list[str]) -> RetrievedContext:
        record = stored_revision(self.repository, version_id, revision_id)
        source_map = {str(s.view.id): s.view for s in self.repository.revision_sources(revision_id)}
        semantic_keys = [key for key in keys if key != "sources" and not key.startswith("sources.")]
        if semantic_keys or not keys:
            content, included, source_ids = project_context(
                ContextContent.model_validate(record.content), semantic_keys
            )
        else:
            content, included, source_ids = ContextContent(), [], set()
        for key in keys:
            if key == "sources":
                source_ids.update(source_map)
            elif key.startswith("sources."):
                sid = key.removeprefix("sources.")
                if sid not in source_map:
                    raise ValueError("Unknown source key in this revision.")
                source_ids.add(sid)
        if not keys:
            source_ids.update(source_map)
        included.extend(f"sources.{sid}" for sid in source_ids)
        return RetrievedContext(
            revision_id=revision_id,
            version_id=version_id,
            requested_keys=keys,
            included_keys=sorted(set(included)),
            content=content,
            related_to=related_to(content),
            sources={sid: source_map[sid] for sid in source_ids},
        )
