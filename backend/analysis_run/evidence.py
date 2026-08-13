"""Read only explicitly selected evidence from a Run's frozen Context Pack."""

from collections.abc import Callable, Iterable
from functools import cached_property
from hashlib import sha256
from hmac import compare_digest, digest
from typing import Literal
from uuid import UUID

from backend.analysis_run.contracts import (
    MAX_BYTES,
    MAX_KEYS,
    AnchorKind,
    EvidenceHit,
    EvidencePage,
    EvidenceQuery,
    EvidenceRecord,
    InventoryItem,
    LinkItem,
    ReaderPurpose,
    RecordSpan,
    SourceSpan,
    canonical_bytes,
)
from backend.analysis_run.ports import EvidenceInvalid, FrozenInputs, RunNotFound, RunRecord
from backend.context.contracts import Concept, DatasetStatement, Relationship, Statement, statement_entries

Role = Literal["requested", "dependency"]


class FrozenEvidence:
    def __init__(self, selected: FrozenInputs, source_text: Callable[[UUID, UUID, UUID], str]) -> None:
        self.selected = selected
        self.source_text = source_text
        self.source_texts: dict[UUID, str] = {}

    @cached_property
    def entries(self) -> dict[str, Statement]:
        return dict(statement_entries(self.selected.content))

    @cached_property
    def columns(self) -> dict[str, InventoryItem]:
        return {
            column.column_id: InventoryItem(
                kind="column", id=column.column_id, key=f"columns.{column.column_id}.identity",
                label=column.name, position=column.position,
            )
            for column in self.selected.column_roster
        }

    def inventory(self, kind: AnchorKind) -> list[InventoryItem]:
        if kind == "column":
            return [entry.model_copy(update={"label": entry.label[:200]}) for entry in self.columns.values()]
        if kind == "source":
            return [
                InventoryItem(kind="source", id=str(source.id), key=f"sources.{source.id}", label=source.title)
                for source in sorted(self.selected.sources.values(), key=lambda source: source.id)
            ]
        return [
            InventoryItem(kind=kind, id=cid, key=f"concepts.{cid}", label=concept.value[:200])
            for cid, concept in sorted(self.selected.content.concepts.items())
            if concept.kind == kind
        ]

    def links(self, kind: AnchorKind, identity: str) -> list[LinkItem]:
        if not any(entry.id == identity for entry in self.inventory(kind)):
            raise RunNotFound("The evidence anchor does not exist in this Run.")
        return [
            LinkItem(
                key=key,
                kind="relationship" if isinstance(statement, Relationship) else "statement",
                status=statement.status,
            )
            for key, statement in sorted(self.entries.items())
            if self._linked(kind, identity, key, statement)
        ]

    def _linked(self, kind: AnchorKind, identity: str, key: str, statement: Statement) -> bool:
        if kind == "source":
            return any(str(citation.source_id) == identity for citation in statement.citations)
        if isinstance(statement, Relationship):
            return any(p.kind == kind and p.id == identity for p in statement.participants)
        if kind == "column":
            return key.startswith(f"columns.{identity}.") or (
                isinstance(statement, DatasetStatement) and identity in statement.column_ids
            )
        return key == f"concepts.{identity}"

    def _pointer_keys(self, statement: Statement) -> Iterable[str]:
        if isinstance(statement, Relationship):
            for participant in statement.participants:
                if participant.kind == "column":
                    yield f"columns.{participant.id}.identity"
                else:
                    yield f"concepts.{participant.id}"
        if isinstance(statement, DatasetStatement):
            yield from (f"columns.{cid}.identity" for cid in statement.column_ids)
        yield from (f"sources.{citation.source_id}" for citation in statement.citations)
        yield from statement.conflicts_with or ()
        if statement.replaces:
            yield next(key for key in self.entries if key.rsplit(".", 1)[-1] == statement.replaces)

    def _is_key(self, key: str) -> bool:
        if key.startswith("columns.") and key.endswith(".identity"):
            return key.split(".")[1] in self.columns and key.count(".") == 2
        if key.startswith("sources."):
            return any(f"sources.{source_id}" == key for source_id in self.selected.sources)
        return key in self.entries

    def exact_scope(self, keys: list[str]) -> list[tuple[str, Role]]:
        selected = sorted(keys)
        if not all(self._is_key(key) for key in selected):
            raise RunNotFound("An exact evidence key does not exist in this Run.")
        dependencies = {
            dependency
            for key in selected
            if key in self.entries
            for dependency in self._pointer_keys(self.entries[key])
        } - set(selected)
        return [(key, "requested") for key in selected] + [(key, "dependency") for key in sorted(dependencies)]

    def record(self, key: str) -> EvidenceRecord:
        if key.startswith("columns.") and key.endswith(".identity"):
            return EvidenceRecord(kind="column", key=key, value=self.columns[key.split(".")[1]].label)
        if key.startswith("sources."):
            source = self.selected.sources[UUID(key.removeprefix("sources."))]
            return EvidenceRecord(kind="source", key=key, value=source.title, source_sha256=source.sha256)
        statement = self.entries[key]
        relationship = statement if isinstance(statement, Relationship) else None
        spans = []
        for citation in statement.citations:
            source = self.selected.sources[citation.source_id]
            if source.id not in self.source_texts:
                self.source_texts[source.id] = self.source_text(self.selected.version.id, self.selected.revision.id, source.id)
            quote = self.source_texts[source.id][citation.start:citation.end]
            if quote != citation.quote:
                raise OSError("Frozen evidence quote does not match its pinned source.")
            spans.append(SourceSpan(
                source_id=source.id,
                source_title=source.title,
                source_sha256=source.sha256,
                line=citation.source_line,
                start=citation.start,
                end=citation.end,
                quote=quote,
            ))
        return EvidenceRecord(
            kind="statement",
            key=key,
            value=statement.value,
            status=statement.status,
            basis=statement.basis,
            qualifications=statement.qualifications,
            timing=relationship.timing if relationship else "",
            conditions=relationship.conditions if relationship else "",
            classification=statement.kind if isinstance(statement, (Relationship, Concept)) else None,
            directness=relationship.directness if relationship else None,
            absence_scope=relationship.absence_scope if relationship else None,
            participants=relationship.participants if relationship else [],
            column_ids=statement.column_ids if isinstance(statement, DatasetStatement) else [],
            provenance=statement.source,
            review=statement.review_source,
            replaces=statement.replaces,
            conflicts_with=statement.conflicts_with or [],
            reason=statement.reason,
            spans=spans,
        )


def _body(page: EvidencePage) -> bytes:
    return canonical_bytes(page.model_dump(mode="json"))


class EvidenceContinuation:
    def __init__(self, run: RunRecord, owner: UUID, purpose: ReaderPurpose, query: EvidenceQuery) -> None:
        self.secret = bytes.fromhex(run.cursor_key)
        self.scope = canonical_bytes({
            "run": str(run.id),
            "owner": str(owner),
            "snapshot": run.context_sha256,
            "purpose": purpose,
            "projection": "frozen-evidence-v1",
            "mode": query.mode,
            "anchor_kind": query.anchor_kind or ("column" if query.mode == "inventory" else None),
            "anchor_id": query.anchor_id,
            "keys": sorted(query.keys),
        })

    def encode(self, index: int, start: int) -> str:
        fields = f"{index}:{start}"
        check = digest(self.secret, self.scope + b"\x00" + fields.encode("ascii"), "sha256").hex()
        return f"{fields}.{check}"

    def decode(self, token: str | None) -> tuple[int, int]:
        if token is None:
            return 0, 0
        try:
            position, _ = token.split(".", 1)
            offset, start = (int(number) for number in position.split(":"))
        except (TypeError, ValueError):
            raise EvidenceInvalid("Invalid evidence cursor.") from None
        if min(offset, start) < 0 or not compare_digest(self.encode(offset, start), token):
            raise EvidenceInvalid("The cursor does not belong to this evidence read.")
        return offset, start


def _position(
    page: EvidencePage, continuation: EvidenceContinuation, index: int, start: int, total: int,
) -> bytes:
    page.delivery_complete = index == total
    page.scope_exhausted = index == total or (start > 0 and index + 1 == total)
    page.next_cursor = None if page.delivery_complete else continuation.encode(index, start)
    return _body(page)


def _fragment(
    page: EvidencePage, continuation: EvidenceContinuation, hit: EvidenceHit, payload: bytes,
    index: int, start: int, total: int,
) -> bytes:
    text = payload[start:].decode("utf-8")
    low, high = 1, min(len(text), MAX_BYTES)
    best = b""
    while low <= high:
        count = (low + high) // 2
        segment = text[:count]
        end = start + len(segment.encode("utf-8"))
        page.evidence = [hit.model_copy(update={
            "record": None, "span": RecordSpan(start_byte=start, end_byte=end, text=segment),
        })]
        next_index, next_start = (index + 1, 0) if end == len(payload) else (index, end)
        candidate = _position(page, continuation, next_index, next_start, total)
        if len(candidate) <= MAX_BYTES:
            best = candidate
            low = count + 1
        else:
            high = count - 1
    if not best:
        raise OSError("Frozen evidence span cannot fit its response envelope.")
    return best


def evidence_bytes(
    run: RunRecord,
    owner: UUID,
    purpose: ReaderPurpose,
    selected: FrozenInputs,
    source_text: Callable[[UUID, UUID, UUID], str],
    query: EvidenceQuery,
) -> bytes:
    reader = FrozenEvidence(selected, source_text)
    continuation = EvidenceContinuation(run, owner, purpose, query)
    index, start = continuation.decode(query.cursor)
    page = EvidencePage(mode=query.mode, scope_exhausted=False, delivery_complete=False)
    if query.mode == "inventory":
        page.inventory = []
        records = reader.inventory(query.anchor_kind or "column")
        for item in records[index:index + MAX_KEYS]:
            page.inventory.append(item)
            candidate = _position(page, continuation, index + 1, 0, len(records))
            if len(candidate) > MAX_BYTES:
                page.inventory.pop()
                break
            index += 1
        return _position(page, continuation, index, 0, len(records))
    if query.mode == "links":
        assert query.anchor_kind is not None and query.anchor_id is not None
        links = reader.links(query.anchor_kind, query.anchor_id)
        for link in links[index:index + MAX_KEYS]:
            page.links.append(link)
            candidate = _position(page, continuation, index + 1, 0, len(links))
            if len(candidate) > MAX_BYTES:
                page.links.pop()
                break
            index += 1
        return _position(page, continuation, index, 0, len(links))

    scope = reader.exact_scope(query.keys)
    for key, role in scope[index:index + MAX_KEYS]:
        record = reader.record(key)
        payload = canonical_bytes(record.model_dump(mode="json"))
        hit = EvidenceHit(key=key, role=role, sha256=sha256(payload).hexdigest(), size_bytes=len(payload), record=record)
        page.evidence.append(hit)
        candidate = _position(page, continuation, index + 1, 0, len(scope))
        if start or len(candidate) > MAX_BYTES:
            page.evidence.pop()
            if not page.evidence:
                return _fragment(page, continuation, hit, payload, index, start, len(scope))
            break
        index += 1
    return _position(page, continuation, index, 0, len(scope))
