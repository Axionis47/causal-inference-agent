"""Outcome-blind scoped evidence delivery for Design work items."""

import re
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
from backend.analysis_run.design_contracts import DesignCheckpoint, EvidenceReceipt, SafeEvidence
from backend.analysis_run.policy import PolicyRejected
from backend.analysis_run.ports import EvidenceInvalid, RunNotFound

# No raw citation text, attachment name, file path, source title, or provider error
# crosses this interface. Flag result-bearing prose before constructing work items.
_RESULT_TEXT = re.compile(
    r"\b(?:"
    r"(?:prior|previous|historical|reported|estimated|computed|published)\s+"
    r"(?:positive\s+|negative\s+|primary\s+|target\s+|causal\s+)*(?:results?|effect|estimates?|p[ -]?values?|sign)"
    r"|(?:effect|estimate|coefficient|point estimate|contrast|risk difference)\s*(?:was|were|=|:|of)\s*"
    r"(?:[+−-]?\s*\d|positive\b|negative\b|above\b|below\b)"
    r"|(?:increased|decreased|improved|reduced|raised|lowered|positive|negative)\s+(?:by|effect|estimate|result|sign)\b"
    r"|p\s*(?:[=<]|-value\s*[=:])\s*\d"
    r"|(?:target|outcome|effect|estimate)_(?:value|result|sign|sentinel)\b"
    r"|(?:file|attachment|result)[_-](?:positive|negative|[+−-]?\d)"
    r")", re.I,
)


_IDENTITY_TERM = re.compile(r"\b(?:id|identifier|identity|record key|identifies)\b", re.I)
_UNIQUE_UNIT = re.compile(r"\b(?:unique(?:ly)?|distinct for each|one per)\b", re.I)
_NONUNIQUE = re.compile(r"\b(?:not unique|non[- ]unique|does not uniquely identify|may repeat|can repeat)\b", re.I)


def is_reviewed_identity(text: str) -> bool:
    return (
        outcome_safe(text) and bool(_IDENTITY_TERM.search(text))
        and bool(_UNIQUE_UNIT.search(text)) and not _NONUNIQUE.search(text)
    )


_ROW_KEY = re.compile(
    r"\b(?:input|source|observation|row)(?:\s+row)?\s+(?:primary\s+)?key\s+"
    r"(?:is|consists of|comprises)\s+([^\n.;]+?)\s+(?:together with|and)\s+([^\n.;]+)(?=[.;\n]|$)",
    re.I,
)


def exact_reviewed_compound_key(text: str, column_names: dict[str, str]) -> tuple[str, str] | None:
    if not outcome_safe(text):
        return None
    match = _ROW_KEY.search(text)
    if match is None:
        return None
    left, right = (name.strip().strip(chr(96) + chr(34) + chr(39)) for name in match.groups())
    if left == right or left not in column_names or right not in column_names:
        return None
    return column_names[left], column_names[right]


class DesignLimit(ValueError):
    """An evidence or work allowance prevented complete scientific review."""


def outcome_safe(text: str) -> bool:
    return _RESULT_TEXT.search(text) is None


def safe_record(record: EvidenceRecord) -> SafeEvidence:
    texts = (record.value, record.qualifications, record.timing, record.conditions, record.reason)
    masking = not all(map(outcome_safe, texts))
    return SafeEvidence(
        key=record.key,
        value=("[Result-bearing passage withheld]" if masking else record.value) if record.kind != "source" else "[Pinned source]",
        status=record.status,
        basis=record.basis,
        qualifications="" if masking else record.qualifications,
        timing="" if masking else record.timing,
        conditions="" if masking else record.conditions,
        participants=list(dict.fromkeys([
            *(participant.id for participant in record.participants), *record.column_ids,
            *([record.key.split(".")[1]] if record.kind == "column" else []),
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
        self, keys: set[str], role: Literal["author", "skeptic", "followup"],
    ) -> Iterator[int]:
        """Yield the actual page cost after each completed exact scope."""
        pending = set(keys) | {
            key for record in self.state.evidence.values() for key in record.conflicts_with
            if key not in self.state.evidence
        }
        inspected: set[str] = set()
        while pending:
            known = pending & self.state.evidence.keys()
            if known:
                inspected.update(known)
                pending.difference_update(known)
                pending.update(
                    conflict for key in known for conflict in self.state.evidence[key].conflicts_with
                    if conflict not in inspected
                )
                continue
            query = next_exact_scope(pending)
            pages_before = len(self.state.receipts)
            pending.update(self.collect(query, role) - inspected)
            yield len(self.state.receipts) - pages_before

    def collect(
        self, query: EvidenceQuery, role: Literal["author", "skeptic", "followup"],
    ) -> set[str]:
        fragments: dict[str, bytearray] = {}
        records: dict[str, SafeEvidence] = {}
        receipts = []
        for actual_query, page, digest in self.scopes(query):
            delivered = []
            masked = False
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
                safe = safe_record(record)
                records[hit.key] = safe
                delivered.append(hit.key)
                masked = masked or safe.masked
            receipts.append(EvidenceReceipt(
                role=role,
                query=fingerprint(actual_query.model_dump(mode="json")),
                request=actual_query,
                response_sha256=digest,
                delivered_keys=delivered,
                scope_exhausted=page.scope_exhausted,
                delivery_complete=page.delivery_complete and not fragments,
                masked=masked,
            ))
        if fragments or not set(query.keys) <= records.keys():
            raise DesignLimit("At least one required evidence record was not fully delivered.")
        self.state.evidence.update(records)
        self.state.receipts.extend(receipts)
        return {key for record in records.values() for key in record.conflicts_with}

    def admitted(self, preferred: list[str] | None = None, limit: int = 10_000) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        required = set(preferred or [])
        order = dict.fromkeys([*(preferred or []), *reversed(self.state.evidence)])
        for key in order:
            record = self.state.evidence.get(key)
            if not record:
                continue
            entry: dict[str, object] = record.model_dump(mode="json")
            if key in required or len(canonical_bytes([*rows, entry])) <= limit:
                rows.append(entry)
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
