"""Outcome-blind scoped evidence delivery for Design work items."""

from collections.abc import Callable, Iterator
from hashlib import sha256
from typing import Literal

from backend.analysis_run.contracts import (
    MAX_BYTES,
    MAX_KEYS,
    EvidencePage,
    EvidenceQuery,
    EvidenceRecord,
    canonical_bytes,
    fingerprint,
)
from backend.analysis_run.design_contracts import (
    MAX_REVIEW_ITEMS,
    DesignCheckpoint,
    EvidenceReceipt,
    InputDecision,
    InputReview,
    SafeEvidence,
)
from backend.analysis_run.policy import PolicyRejected
from backend.analysis_run.ports import EvidenceInvalid, RunNotFound
from backend.context.contracts import Relationship, Statement


class DesignLimit(ValueError):
    """An evidence or work allowance prevented complete scientific review."""


class Passage:
    """Only the fields that may reach Design. Keep raw source text and review history private."""

    def __init__(self, key: str, kind: str, value: str, **details: str):
        self.data = {"kind": kind, "value": value, **{k: v for k, v in details.items() if v}}
        self.digest = fingerprint({"key": key, **self.data})

    @classmethod
    def statement(cls, key: str, record: Statement | EvidenceRecord) -> "Passage":
        details = {"qualifications": record.qualifications}
        if isinstance(record, (Relationship, EvidenceRecord)):
            details.update(timing=record.timing, conditions=record.conditions)
        return cls(key, "statement", record.value, **details)

    @classmethod
    def column(cls, cid: str, name: str) -> "Passage":
        return cls(f"columns.{cid}.identity", "column", name)

    def allowed(self, state: DesignCheckpoint) -> bool:
        return state.input_reviews.get(self.digest) == "allow"


def review_batches(items: list[Passage], state: DesignCheckpoint) -> Iterator[list[Passage]]:
    pending = {item.digest: item for item in items if item.digest not in state.input_reviews}
    batch: list[Passage] = []
    size = 0
    for item in pending.values():
        cost = len(canonical_bytes(item.data))
        if batch and (len(batch) >= MAX_REVIEW_ITEMS or size + cost > 32_768):
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += cost
    if batch:
        yield batch


def input_decisions(batch: list[Passage], review: InputReview) -> dict[str, InputDecision]:
    decisions = {v.item: v.decision for v in review.verdicts}
    if len(review.verdicts) != len(batch) or decisions.keys() != set(range(len(batch))):
        raise PolicyRejected("Return one decision for each supplied item number, with no omissions or duplicates.")
    return {entry.digest: decisions[i] for i, entry in enumerate(batch)}


def passage(record: EvidenceRecord) -> Passage | None:
    if record.kind == "source":
        return None
    if record.kind == "column":
        return Passage(record.key, "column", record.value)
    return Passage.statement(record.key, record)


def safe_record(record: EvidenceRecord, state: DesignCheckpoint) -> SafeEvidence:
    item = passage(record)
    masking = item is not None and not item.allowed(state)
    return SafeEvidence(
        key=record.key,
        value="[Pinned source]" if item is None else "[Passage withheld]" if masking else record.value,
        status=record.status,
        basis=record.basis,
        qualifications="" if masking else record.qualifications,
        timing="" if masking else record.timing,
        conditions="" if masking else record.conditions,
        participants=list(dict.fromkeys([
            *(participant.id for participant in record.participants), *record.column_ids,
            *([record.key.split(".")[1]] if record.key.startswith("columns.") else []),
        ])),
        sources=sorted({f"{span.source_id}:{span.source_sha256}" for span in record.spans}),
        conflicts_with=record.conflicts_with,
        masked=masking,
    )


def cursor_position(token: str | None) -> tuple[int, int]:
    if token is None:
        return 0, 0
    index, offset = token.split(".", 1)[0].split(":")
    return int(index), int(offset)


def next_exact_scope(keys: set[str]) -> EvidenceQuery:
    selected: list[str] = []
    for key in sorted(keys)[:MAX_KEYS]:
        # Reserve room for the signed continuation token on later requests.
        candidate = {"mode": "exact", "keys": [*selected, key], "cursor": "0" * 96}
        if len(canonical_bytes(candidate)) > MAX_BYTES:
            break
        selected.append(key)
    return EvidenceQuery(mode="exact", keys=selected)


class ScopeReader:
    def __init__(self, read: Callable[[EvidenceQuery], bytes], state: DesignCheckpoint) -> None:
        self.read = read
        self.state = state

    def read_page(self, query: EvidenceQuery) -> tuple[EvidencePage, str]:
        try:
            raw = self.read(query)
        except OSError:
            raw = self.read(query)
        return EvidencePage.model_validate_json(raw), sha256(raw).hexdigest()

    def scopes(
        self, query: EvidenceQuery,
    ) -> Iterator[tuple[EvidenceQuery, EvidencePage, str]]:
        while True:
            try:
                page, digest = self.read_page(query)
            except (RunNotFound, EvidenceInvalid, OSError) as error:
                raise DesignLimit("Design could not reopen the required scope from its frozen evidence.") from error
            if page.mode != query.mode:
                raise DesignLimit("The evidence response does not match its requested scope.")
            if page.next_cursor is not None:
                # Cursors carry a signed record index and byte offset. The reader
                # verifies the signature when the next page is opened.
                try:
                    position = cursor_position(page.next_cursor)
                    prior = cursor_position(query.cursor)
                except ValueError as error:
                    raise DesignLimit("The evidence reader returned an invalid continuation.") from error
                if position <= prior or page.delivery_complete:
                    raise DesignLimit("The evidence continuation did not advance its frozen scope.")
            elif not page.scope_exhausted or not page.delivery_complete:
                raise DesignLimit("A required evidence scope did not report complete delivery.")
            yield query, page, digest
            if page.next_cursor is None:
                return
            query = query.model_copy(update={"cursor": page.next_cursor})

    def exact(
        self, keys: set[str], role: Literal["author", "skeptic", "followup"], review: Callable[[list[Passage]], None],
    ) -> Iterator[int]:
        """Yield the actual page cost after each completed exact scope."""
        pending = keys | {
            key for record in self.state.evidence.values() for key in record.conflicts_with
        }
        # Each completed scope adds its records and reveals any further conflicts.
        while missing := pending - self.state.evidence.keys():
            pages_before = len(self.state.receipts)
            pending.update(self.collect(next_exact_scope(missing), role, review))
            yield len(self.state.receipts) - pages_before

    def collect(
        self, query: EvidenceQuery, role: Literal["author", "skeptic", "followup"],
        review: Callable[[list[Passage]], None] | None = None,
    ) -> set[str]:
        fragments: dict[str, bytearray] = {}
        records: dict[str, EvidenceRecord] = {}
        receipts = []
        for actual_query, page, digest in self.scopes(query):
            delivered = []
            for hit in page.evidence:
                if hit.record is not None:
                    record = hit.record
                else:
                    if hit.span is None:
                        raise DesignLimit("An evidence record is missing its required span.")
                    current = fragments.setdefault(hit.key, bytearray())
                    if hit.span.start_byte != len(current):
                        raise DesignLimit("An exact evidence span was skipped.")
                    current.extend(hit.span.text.encode("utf-8"))
                    if hit.span.end_byte != len(current):
                        raise DesignLimit("An evidence span reported the wrong extent.")
                    if len(current) < hit.size_bytes:
                        continue
                    if len(current) != hit.size_bytes or sha256(current).hexdigest() != hit.sha256:
                        raise DesignLimit("An exact evidence manifest did not match its spans.")
                    record = EvidenceRecord.model_validate_json(current)
                    del fragments[hit.key]
                if record.key != hit.key:
                    raise DesignLimit("An evidence record does not match its requested identity.")
                records[hit.key] = record
                delivered.append(hit.key)
            receipts.append(EvidenceReceipt(
                role=role,
                query=fingerprint(actual_query.model_dump(mode="json")),
                request=actual_query,
                response_sha256=digest,
                delivered_keys=delivered,
                scope_exhausted=page.scope_exhausted,
                delivery_complete=page.delivery_complete and not fragments,
                masked=False,
            ))
        if fragments or not set(query.keys) <= records.keys():
            raise DesignLimit("At least one required evidence record was not fully delivered.")
        if review:
            review([item for record in records.values() if (item := passage(record)) is not None])
        admitted = {key: safe_record(record, self.state) for key, record in records.items()}
        for receipt in receipts:
            receipt.masked = any(admitted[key].masked for key in receipt.delivered_keys)
        self.state.evidence.update(admitted)
        self.state.receipts.extend(receipts)
        return {key for record in records.values() for key in record.conflicts_with}

    def admitted(
        self, preferred: list[str], *, optional: list[str] | None = None, limit: int = 10_000,
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        required = set(preferred)
        candidates = optional if optional is not None else reversed(self.state.evidence)
        order = dict.fromkeys([*preferred, *candidates])
        used = 2  # JSON array brackets
        for key in order:
            record = self.state.evidence.get(key)
            if not record or record.masked:
                continue
            entry: dict[str, object] = record.model_dump(mode="json")
            size = len(canonical_bytes(entry)) + bool(rows)
            if key in required or used + size <= limit:
                rows.append(entry)
                used += size
        return rows

    def assert_material_read(self, keys: set[str]) -> None:
        if not keys <= self.state.evidence.keys():
            raise PolicyRejected("A material scientific choice cites a record that was not delivered.")
        if any(self.state.evidence[key].masked for key in keys):
            raise PolicyRejected("A material scientific choice depends on a withheld result-bearing passage.")


class EvidenceAliases:
    """A model may cite only the exact safe excerpts released in this work item."""

    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.keys: dict[str, str] = {}
        self.rows: list[dict[str, object]] = []
        for index, row in enumerate(rows):
            key = row.get("key")
            if not isinstance(key, str):
                raise AssertionError("An admitted evidence record needs an exact key.")
            alias = f"e{index}"
            self.keys[alias] = key
            self.rows.append({
                "evidence_handle": alias, **{field: value for field, value in row.items() if field != "key"},
            })

    def decode(self, references: list[str]) -> list[str]:
        if not set(references) <= self.keys.keys():
            raise PolicyRejected("Cite only the offered evidence handles from this work item. The Question is not an evidence handle.")
        if len(references) != len(set(references)):
            raise PolicyRejected("Use each exact evidence handle at most once per claim or decision.")
        return [self.keys[reference] for reference in references]

    def preview(self, value: object) -> object:
        """Display historic citations as this item's handles only when offered."""
        aliases = {key: alias for alias, key in self.keys.items()}

        def visit(node: object) -> object:
            if isinstance(node, list):
                return [visit(item) for item in node]
            if isinstance(node, dict):
                result: dict[str, object] = {}
                for key, item in node.items():
                    if key in {"evidence_keys", "exact_keys"} and isinstance(item, list):
                        result[key] = [aliases[value] for value in item if value in aliases]
                    elif key == "evidence_key" and isinstance(item, str):
                        result[key] = aliases.get(item)
                    else:
                        result[key] = visit(item)
                return result
            return node
        return visit(value)
