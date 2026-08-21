"""Bounded Design controller over frozen reads, a model port and durable Run state."""

from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
from functools import partial
from typing import Literal

from pydantic import BaseModel

from backend.analysis_run.contracts import AnchorKind, EvidenceQuery, canonical_bytes, fingerprint
from backend.analysis_run.design_contracts import (
    CodingEnvironment,
    CoverageReview,
    DecisionProposal,
    DesignCheckpoint,
    DesignDisposition,
    ImplementationReview,
    InputReview,
    Investigation,
    LimitationReview,
    PendingInquiry,
    PendingLimitation,
    ReviewReceipt,
    SavedDecision,
    ScientificChallengeReceipt,
    ScientificProposal,
    ScientificReview,
    ScopeDisposition,
    WorkPlan,
    scientific_response_schema,
)
from backend.analysis_run.design_evidence import (
    DesignLimit,
    EvidenceAliases,
    Passage,
    ScopeReader,
    input_decisions,
    review_batches,
)
from backend.analysis_run.design_instructions import (
    AUTHOR_INQUIRY,
    COLUMN_REVIEW,
    EVIDENCE_CITATIONS,
    FROZEN_INPUT_RULES,
    INDEPENDENT_REVIEW,
    INPUT_REVIEW,
    LIMITATION_REVIEW,
    POLICY_RECORD,
    POLICY_REVISION,
    POLICY_SCIENCE,
    SCIENTIFIC_CHALLENGE,
    SCOPE_SELECTION,
    SKEPTIC_INQUIRY,
    SYNTHESIS_GUIDANCE,
    TEMPORAL_SELECTION,
)
from backend.analysis_run.design_ports import DesignRepository
from backend.analysis_run.design_synthesis import SynthesisFinding, synthesis_view
from backend.analysis_run.design_temporal import TemporalInspection, TemporalRequest
from backend.analysis_run.handoffs import (
    Handoffs,
    current_decisions,
    decision_frontier,
    decision_revisions,
    material_review_digest,
    material_subjects,
    reopen,
    reopen_decisions,
    require_effect_target_scope,
    review_obligations,
    validate_material_review,
    validate_resolutions,
    validate_selection_rules,
    validate_temporal_evidence,
)
from backend.analysis_run.model import AnalysisModel, AnalysisProviderUnavailable, AnalysisResponseLimit
from backend.analysis_run.policy import PolicyRejected, policy_digest
from backend.analysis_run.policy_bindings import (
    anchored_parameters,
    bind_anchored_parameters,
    bind_effect_results,
    bind_step_dependencies,
    expand_anchored_labels,
    frozen_claim_evidence,
    reconcile_source_row_key,
    resolve_binding_keys,
    unique,
    validate_window_key_coverage,
)
from backend.analysis_run.policy_support import (
    validate_assignment_inference,
    validate_causal_support,
    validate_comparative_trajectory,
    validate_instrumented_fit_support,
    validate_method_reporting,
    validate_rank_gate_witnesses,
    validate_serial_inference,
)
from backend.analysis_run.policy_validation import validate_policy
from backend.analysis_run.ports import FrozenInputs, RunRecord
from backend.context.contracts import (
    DatasetStatement,
    HistoricalBrief,
    Relationship,
    brief_source_keys,
    selected_question,
    statement_entries,
)
from backend.datasets.ports import CsvRepresentation


class DesignYield(Exception):
    """The checkpoint and its next delivery were saved atomically."""


REJECTED_PROPOSAL_BYTES = 24_576


def output_allowance(schema: type[BaseModel], payload: dict[str, object]) -> int:
    if schema is ScientificProposal:
        columns = payload.get("column_bindings")
        ordinary = min(24_576, 12_288 + 768 * (len(columns) if isinstance(columns, list) else 0))
        cutoffs = payload.get("draft_provider_cutoffs")
        if type(cutoffs) is not int:
            cutoffs = 0
        return min(32_768, ordinary + 8192 * max(0, min(cutoffs, 2)))
    if schema is ScientificReview:
        if payload.get("review_mode") == "challenge":
            return 12_288
        subjects = payload.get("required_material_subjects")
        return min(24_576, 6144 + 320 * (len(subjects) if isinstance(subjects, list) else 0))
    if schema is CoverageReview:
        inventory = payload.get("inventory")
        return 2048 + 160 * (len(inventory) if isinstance(inventory, list) else 0)
    return 4096 if schema is WorkPlan else 8192


class DesignController:
    def __init__(
        self, store: DesignRepository, model: AnalysisModel, run: RunRecord,
        inputs: FrozenInputs, reader: Callable[[EvidenceQuery], bytes],
        *, should_yield: Callable[[], bool] | None = None, token_ceiling: int | None = None,
        observed_tokens: Callable[[BaseModel], int] | None = None,
        column_storage: Callable[[], dict[str, CsvRepresentation]] | None = None,
        environment: CodingEnvironment,
        temporal_inspection: TemporalInspection | None = None,
    ) -> None:
        self.store, self.model = store, model
        self.run, self.inputs, self.read = run, inputs, reader
        self.should_yield = should_yield
        self.token_ceiling = token_ceiling
        self.observed_tokens = observed_tokens
        self.column_storage = column_storage
        self.temporal_inspection = temporal_inspection
        self.environment = environment
        self.column_labels = {item.column_id: item.name for item in inputs.column_roster}
        self.columns = set(self.column_labels)
        self.entries = dict(statement_entries(inputs.content))
        self.brief = inputs.brief
        self.dataset_keys = {key for key in self.entries if key.startswith("dataset.")}
        self.question_keys = brief_source_keys(self.brief) if self.brief else set()
        if isinstance(self.brief, HistoricalBrief):
            self.comparison_keys = sorted(set(self.brief.comparison.source_keys))
        else:
            self.comparison_keys = sorted(
                key for key in self.question_keys
                if key.startswith("dataset.question.") and key in self.entries
                and self.entries[key].status == "reviewed"
            )
        self.links: dict[str, set[str]] = defaultdict(set)
        self.descriptions: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        self.by_anchor: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.column_by_name: dict[str, str] = {}
        self.question = Passage("question", "question", inputs.question)
        self.labels = {cid: Passage.column(cid, name) for cid, name in self.column_labels.items()}
        for key, statement in self.entries.items():
            for cite in statement.citations:
                self.by_anchor["source", str(cite.source_id)].add(key)
            if statement.status == "withdrawn":
                continue
            if isinstance(statement, DatasetStatement):
                for cid in statement.column_ids:
                    self.by_anchor["column", cid].add(key)
            if key.startswith("columns."):
                self.by_anchor["column", key.split(".")[1]].add(key)
            if key.startswith("concepts.") and key.split(".")[1] in inputs.content.concepts:
                cid = key.split(".")[1]
                self.by_anchor[inputs.content.concepts[cid].kind, cid].add(key)
            if isinstance(statement, Relationship):
                for participant in statement.participants:
                    self.by_anchor[participant.kind, participant.id].add(key)
                    if participant.kind == "column":
                        self.links[participant.id].add(key)
            if key.startswith("columns.") and statement.status == "reviewed":
                _, cid, field, _ = key.split(".", 3)
                if field in {"definition", "collection_time", "reference_period", "derivation", "missingness"}:
                    self.descriptions[cid].append((field, statement.value, key))
        question = selected_question(self.brief) if self.brief else None
        self.anchors = set(question.outcome_columns) | {
            cid for exposure in question.exposures for cid in exposure.column_ids
        } if question else set()

    def _asked[T: BaseModel, R](
        self, version: int, state: DesignCheckpoint, work: str, schema: type[T],
        instruction: str, payload: dict[str, object], validate: Callable[[T], R],
    ) -> tuple[int, R]:
        repairs = state.pending_model_repairs.setdefault(work, [])
        # A killed worker can leave a reservation without either a result or a
        # recorded repair. Allow one replacement for that interrupted attempt.
        if state.pending_model_calls.get(work, 0) - len(repairs) >= 2:
            raise AnalysisProviderUnavailable(f"Design could not recover the interrupted {work} call.")
        instructions = instruction if schema is InputReview else FROZEN_INPUT_RULES + "\n\n" + instruction
        response_schema = scientific_response_schema() if schema is ScientificProposal else schema.model_json_schema()
        while True:
            scoped_payload = {**payload, **({"last_rejection": repairs[-1]} if repairs else {})}
            if schema in {ScientificProposal, ScientificReview} and len(repairs) > 1:
                scoped_payload["earlier_rejections"] = repairs[-4:-1]
            if schema is ScientificProposal and work in state.output_cutoffs:
                scoped_payload["draft_provider_cutoffs"] = state.output_cutoffs[work]
            if schema is ScientificProposal and repairs and state.pending_rejected_proposal is not None:
                scoped_payload["previous_rejected_proposal"] = state.pending_rejected_proposal.model_dump(mode="json")
            # Reserve wire size plus the typed output allowance. Provider
            # observations are recorded separately when available.
            reserved = (
                len(instructions.encode()) + len(canonical_bytes(scoped_payload))
                + len(canonical_bytes(response_schema)) + output_allowance(schema, scoped_payload)
            )
            if self.token_ceiling is not None and state.model_tokens_reserved + reserved > self.token_ceiling:
                raise DesignLimit(f"Design's operational spending ceiling leaves {work} unfinished.")
            state.model_tokens_reserved += reserved
            state.model_calls += 1
            state.pending_model_calls[work] = state.pending_model_calls.get(work, 0) + 1
            version = self.store.save(self.run, version, state, f"Reserved {reserved} token units for Design work {work}.", publish=False)
            rejected_proposal = None
            try:
                result = self.model.ask(schema, instructions, scoped_payload)
                if isinstance(result, ScientificProposal):
                    # Copy before validators translate local evidence handles and
                    # derive policy bindings, so a repair receives the same view.
                    if len(canonical_bytes(result.model_dump(mode="json"))) <= REJECTED_PROPOSAL_BYTES:
                        rejected_proposal = result.model_copy(deep=True)
                observed = self.observed_tokens(result) if self.observed_tokens else 0
                if observed:
                    state.model_tokens_observed += observed
                    version = self.store.save(self.run, version, state, f"Provider reported {observed} tokens for {work}.", publish=False)
                accepted = validate(result)
            except (AnalysisProviderUnavailable, PolicyRejected) as error:
                if isinstance(error, AnalysisProviderUnavailable) and error.observed_tokens:
                    state.model_tokens_observed += error.observed_tokens
                    version = self.store.save(
                        self.run, version, state, f"Provider reported {error.observed_tokens} tokens for {work}.", publish=False,
                    )
                rejection = str(error)
                if isinstance(error, AnalysisResponseLimit):
                    if state.output_cutoffs.get(work, 0) >= 2:
                        raise
                    state.output_cutoffs[work] = state.output_cutoffs.get(work, 0) + 1
                elif rejection in repairs:
                    raise
                repairs.append(rejection)
                if schema is ScientificProposal and not isinstance(error, AnalysisProviderUnavailable):
                    state.pending_rejected_proposal = rejected_proposal
                version = self.store.save(self.run, version, state, f"Registered a distinct repair for Design work {work}.")
                if self.continue_later(version, state):
                    raise DesignYield from None
            else:
                state.output_cutoffs.pop(work, None)
                del state.pending_model_calls[work]
                del state.pending_model_repairs[work]
                if schema is ScientificProposal:
                    state.pending_rejected_proposal = None
                return version, accepted

    def _review_inputs(self, version: int, state: DesignCheckpoint, items: list[Passage]) -> int:
        for batch in review_batches(items, state):
            payload: dict[str, object] = {
                "items": [{"item": index, **entry.data} for index, entry in enumerate(batch)],
            }
            if self.question.allowed(state):
                payload["approved_question"] = self.inputs.question
            version, decisions = self._asked(
                version, state, "input_review", InputReview, INPUT_REVIEW, payload,
                partial(input_decisions, batch),
            )
            state.input_reviews.update(decisions)
            if not self.question.allowed(state):
                break
            withheld = sum(value != "allow" for value in decisions.values())
            version = self.store.save(
                self.run, version, state,
                f"Reviewed {len(batch)} frozen inputs for prior findings. Withheld {withheld}.",
                publish=bool(withheld),
            )
            if self.continue_later(version, state):
                raise DesignYield
        return version

    def _context(self, state: DesignCheckpoint, aliases: EvidenceAliases | None = None) -> dict[str, object]:
        root_keys = sorted(self.dataset_keys | self.question_keys)
        inspection = self._inspection(state)
        return {
            "question": self.inputs.question,
            "dataset_evidence_keys": root_keys[:32],
            "dataset_scope_has_more_keys": len(root_keys) > 32,
            "study_synthesis": self._synthesis_payload(state, synthesis_view(state.synthesis), aliases),
            **({"temporal_inspection": inspection.menu(),
                "temporal_observations": state.temporal_observations} if inspection else {}),
        }

    @staticmethod
    def _synthesis_payload(
        state: DesignCheckpoint, findings: list[SynthesisFinding], aliases: EvidenceAliases | None = None,
    ) -> dict[str, object]:
        records = [entry.preview() for entry in findings]
        return {"findings": aliases.preview(records) if aliases else records,
                "earlier_findings": len(state.synthesis) - len(findings)}

    @staticmethod
    def _synthesis_keys(state: DesignCheckpoint) -> list[str]:
        return list(dict.fromkeys(key for entry in synthesis_view(state.synthesis) for key in entry.evidence_keys))

    def _coverage(self, version: int, state: DesignCheckpoint, reader: ScopeReader) -> tuple[int, str]:
        query = EvidenceQuery(mode="inventory", cursor=state.inventory_cursor)
        _, page, digest = next(reader.scopes(query))
        ids = {item.id for item in page.inventory}
        if not ids or not ids <= self.columns or ids & state.coverage.keys():
            raise DesignLimit("The frozen column inventory did not advance its stable-ID roster.")
        descriptions = {
            item.id: sorted(self.descriptions[item.id], key=lambda pair: pair[0] != "definition")[:2]
            for item in page.inventory
        }
        previews = {
            key: Passage.statement(key, self.entries[key])
            for fields in descriptions.values() for _, _, key in fields
        }
        version = self._review_inputs(version, state, [
            self.question, *(self.labels[item.id] for item in page.inventory), *previews.values(),
        ])
        if not self.question.allowed(state):
            state.phase = "stopped"
            state.disposition = DesignDisposition(
                kind="scientific_limitation",
                reason="The question could disclose a prior finding. Ask the study question without a suggested answer.",
            )
            return version, "Withheld the question before Design because prior findings could not be ruled out."
        batch: list[dict[str, object]] = [
            {"id": item.id, "label": (self.column_labels[item.id][:100] if self.labels[item.id].allowed(state) else "[Withheld]"),
             "relationship_count": len(self.links[item.id])}
            for item in page.inventory
        ]
        source_keys: dict[str, list[str]] = {}
        for row, item in zip(batch, page.inventory, strict=True):
            fields = [field for field in descriptions[item.id] if previews[field[2]].allowed(state)]
            row["reviewed_meaning_timing"] = [{"field": field, "text": value[:120]} for field, value, _ in fields]
            row["relationship_pointers"] = sorted(self.links[item.id])[:2]
            if len(canonical_bytes(batch)) > 8192:
                row.pop("reviewed_meaning_timing")
                row.pop("relationship_pointers")
            else:
                source_keys[item.id] = [key for _, _, key in fields]

        visible = synthesis_view(state.synthesis)
        prior_findings = {item.id for item in visible}

        def check(review: CoverageReview) -> CoverageReview:
            submitted = unique((cid for group in review.groups for cid in group.column_ids), "inventory disposition")
            if submitted != ids:
                raise PolicyRejected("The review must cover each requested column exactly once.")
            for update in review.synthesis_updates:
                if not unique(update.column_ids, "synthesis column") <= ids:
                    raise PolicyRejected("Synthesis updates must name columns from the current inventory page.")
                if not update.statement.strip():
                    raise PolicyRejected("A synthesis update must contain an outcome-blind lead or question.")
                if update.related_finding and update.related_finding not in prior_findings:
                    raise PolicyRejected("Relate a synthesis update only to a finding offered on this page.")
            return review

        version, reviewed = self._asked(
            version, state, f"coverage_{state.inventory_pages}", CoverageReview,
            COLUMN_REVIEW,
            {"question": self.inputs.question, "inventory": batch,
             "study_synthesis": self._synthesis_payload(state, visible)}, check,
        )
        for group in reviewed.groups:
            for cid in group.column_ids:
                state.coverage[cid] = ScopeDisposition(
                    disposition=group.disposition, reason=group.reason, inventory_sha256=digest,
                )
        for index, update in enumerate(reviewed.synthesis_updates, 1):
            state.synthesis.append(SynthesisFinding(
                **update.model_dump(), id=f"f{state.inventory_pages + 1}-{index}", inventory_sha256=digest,
                evidence_keys=list(dict.fromkeys(key for cid in update.column_ids for key in source_keys.get(cid, []))),
            ))
        state.inventory_pages += 1
        state.inventory_cursor = page.next_cursor
        if page.next_cursor is None:
            if not page.scope_exhausted or set(state.coverage) != self.columns:
                raise DesignLimit("The final inventory page does not match the pinned stable-ID roster.")
            state.phase = "skeptic_plan"
        return version, f"Accepted a bounded column relevance review with {len(reviewed.synthesis_updates)} synthesis updates."

    def continue_later(self, version: int, state: DesignCheckpoint) -> bool:
        if self.should_yield is None or not self.should_yield():
            return False
        self.store.save(self.run, version, state, "Checkpointed Design and queued its continuation.", resume=True)
        return True

    def _read_exact(
        self, version: int, state: DesignCheckpoint, reader: ScopeReader,
        keys: set[str], role: Literal["author", "skeptic", "followup"],
    ) -> int:
        def review(passages: list[Passage]) -> None:
            nonlocal version
            version = self._review_inputs(version, state, passages)

        for pages in reader.exact(keys, role, review):
            version = self.store.save(
                self.run, version, state, f"Completed a frozen {role} evidence scope in {pages} page(s).",
            )
            if self.continue_later(version, state):
                raise DesignYield
        return version

    def _collect(
        self, version: int, state: DesignCheckpoint, reader: ScopeReader,
        role: Literal["author", "skeptic", "followup"], plan: Investigation | None = None,
    ) -> int:
        if plan is None:
            relevant = {cid for cid, item in state.coverage.items() if item.disposition != "unused"} | self.anchors
            linked = {key for cid in relevant for key in self.links[cid]}
            mandatory = self.question_keys | {
                key for key, record in self.entries.items()
                if isinstance(record, Relationship) and record.status == "reviewed"
                and (record.kind in {"assignment_rule", "selection_rule"} or key in linked)
            }
            state.required_evidence_keys = sorted(set(state.required_evidence_keys) | mandatory)
            version = self._read_exact(version, state, reader, mandatory | self.dataset_keys | set(self._synthesis_keys(state)), role)
            # Meaning and timing for considered columns are already indexed. Scope
            # these directly instead of walking relationship pages per column.
            definitions = {
                key for cid in relevant for key in self.by_anchor["column", cid]
                if key.startswith("columns.")
            }
            return self._read_exact(version, state, reader, definitions, role)
        requested = set(plan.exact_keys) | {
            key for item in plan.inquiries for key in self.by_anchor[item.kind, item.id]
        }
        version = self._read_exact(version, state, reader, requested, role)
        for probe in plan.probes:
            if not self._novel_probe(state, probe.name, probe.keys):
                continue
            state.probe_fingerprints.append(self._probe_key(probe.name, probe.keys))
            passed = (len(probe.keys) == len(set(probe.keys)) if probe.name == "distinct_metadata_keys"
                      else all(key in self.columns for key in probe.keys))
            result = "passed" if passed else "failed"
            state.probe_notes.append(f"{probe.name}: {result} for {len(probe.keys)} exact metadata identities.")
        for check in plan.temporal_checks:
            self._record_temporal(state, check)
        return version

    def _scope_menu(
        self, state: DesignCheckpoint, *, for_followup: bool = False,
    ) -> dict[str, tuple[str, AnchorKind | None, str]]:
        relevant = set(self.anchors) | {key for key, item in state.coverage.items() if item.disposition != "unused"}
        anchors: list[tuple[str, AnchorKind | None, str]] = []
        for cid in sorted(self.column_labels, key=lambda cid: cid not in relevant):
            if self.by_anchor["column", cid] - state.evidence.keys():
                anchors.append(("links", "column", cid))
                if len(anchors) == 16:
                    break
        exact = self.dataset_keys | self.question_keys
        exact |= {key for cid in relevant for key in self.links[cid]}
        exact |= {
            key for key, record in self.entries.items()
            if isinstance(record, Relationship) and record.status == "reviewed"
            and record.kind in {"assignment_rule", "selection_rule", "temporal_order", "measurement"}
        }
        for key, concept in sorted(self.inputs.content.concepts.items())[:8]:
            anchors.append(("links", concept.kind, key))
        for source_id in sorted(self.inputs.sources)[:8]:
            anchors.append(("links", "source", str(source_id)))
        direct: list[tuple[str, AnchorKind | None, str]] = []
        synthesis_sources = dict.fromkeys(key for entry in reversed(state.synthesis) for key in entry.evidence_keys
                                         if key not in state.evidence)
        direct.extend(("exact", None, key) for key in list(synthesis_sources)[:8])
        for key in sorted(exact - synthesis_sources.keys() - (state.evidence.keys() if for_followup else set()))[:24]:
            direct.append(("exact", None, key))
        if for_followup:
            anchors = [
                (mode, kind, identity) for mode, kind, identity in anchors
                if kind is not None and self.by_anchor[kind, identity] - state.evidence.keys()
            ]
        return {f"s{index}": scope for index, scope in enumerate([*anchors, *direct])}

    @staticmethod
    def _probe_key(name: str, keys: list[str]) -> str:
        return fingerprint({"name": name, "keys": sorted(keys)})

    def _novel_probe(self, state: DesignCheckpoint, name: str, keys: list[str]) -> bool:
        return (
            set(keys) <= self.columns | state.evidence.keys()
            and self._probe_key(name, keys) not in state.probe_fingerprints
        )

    def _inspection(self, state: DesignCheckpoint) -> TemporalInspection | None:
        inspection = self.temporal_inspection
        if inspection is None:
            return None
        source = state.evidence.get(inspection.source_key)
        return inspection if source and not source.masked and source.status == "reviewed" else None

    def _novel_temporal(self, state: DesignCheckpoint, check: TemporalRequest) -> bool:
        return (self._inspection(state) is not None and len(state.temporal_observations) < 8
                and fingerprint(check.model_dump()) not in state.probe_fingerprints)

    def _record_temporal(self, state: DesignCheckpoint, check: TemporalRequest) -> bool:
        inspection = self._inspection(state)
        if inspection is None or not self._novel_temporal(state, check):
            return False
        state.probe_fingerprints.append(fingerprint(check.model_dump()))
        state.temporal_observations.append(inspection.run(check))
        return True

    def _menu_payload(
        self, state: DesignCheckpoint, menu: dict[str, tuple[str, AnchorKind | None, str]],
    ) -> list[dict[str, object]]:
        result: list[dict[str, object]] = []
        for handle, (mode, kind, identity) in menu.items():
            statement = self.entries.get(identity)
            hint = ""
            if kind == "column" and self.labels[identity].allowed(state):
                hint = self.column_labels[identity]
            elif statement is not None and Passage.statement(identity, statement).allowed(state):
                hint = statement.value
            result.append({
                "handle": handle, "mode": mode, "kind": kind, "id": identity,
                "safe_hint": hint[:120] if hint else None,
            })
        return result

    def _resolve(
        self, state: DesignCheckpoint, plan: WorkPlan, menu: dict[str, tuple[str, AnchorKind | None, str]],
    ) -> Investigation:
        selected = unique(plan.scope_handles, "offered scope handle")
        if not selected <= menu.keys():
            raise PolicyRejected("Select only exact handles from the offered scope menu.")
        if plan.temporal_checks and self._inspection(state) is None:
            raise PolicyRejected("Temporal checks require an offered reviewed temporal inspection.")
        inquiries = []
        exact = []
        for handle in plan.scope_handles:
            mode, kind, identity = menu[handle]
            if mode == "exact":
                exact.append(identity)
            elif kind is not None:
                inquiries.append({"kind": kind, "id": identity})
        for breakdown in plan.requested_breakdowns:
            labels = unique(breakdown.labels, "requested result label")
            if breakdown.question_excerpt not in self.inputs.question or any(
                not label.strip() or label not in breakdown.question_excerpt for label in labels
            ):
                raise PolicyRejected("Copy each reporting group label and its exact excerpt from the Question.")
        return Investigation.model_validate({
            **plan.model_dump(exclude={"scope_handles"}), "inquiries": inquiries, "exact_keys": exact,
        })

    def _approach(self, version: int, state: DesignCheckpoint, reader: ScopeReader) -> tuple[int, str]:
        role: Literal["author", "skeptic"] = "skeptic" if state.phase == "skeptic_plan" else "author"
        if state.pending_inquiry is None:
            version = self._collect(version, state, reader, role)
            menu = self._scope_menu(state)

            evidence: EvidenceAliases | None = None

            def check(plan: WorkPlan) -> Investigation:
                resolved = self._resolve(state, plan, menu)
                if key := resolved.source_row_key:
                    if evidence is None:
                        raise PolicyRejected("Only the independent planning pass may identify the source row key.")
                    columns = unique(key.columns, "source key column")
                    if not columns <= self.column_by_name.keys():
                        raise PolicyRejected("Use exact frozen column names for the source row key.")
                    key.evidence_keys = evidence.decode(key.evidence_keys)
                    if any(state.evidence[k].status != "reviewed" or state.evidence[k].conflicts_with for k in key.evidence_keys):
                        raise PolicyRejected("Use reviewed, unconflicted evidence for a source row key.")
                    key_ids = {self.column_by_name[name] for name in columns}
                    if all(k.startswith("columns.") and k.split(".")[1] not in key_ids for k in key.evidence_keys):
                        raise PolicyRejected("Cite evidence about the declared source key.")
                return resolved

            payload = {**self._context(state), "role": role, "offered_scopes": self._menu_payload(state, menu)}
            if role == "skeptic":
                keys = [
                    *self.comparison_keys, *sorted(self.question_keys | self.dataset_keys),
                    *self._synthesis_keys(state), *state.required_evidence_keys,
                    *(k for k in state.evidence if k.startswith("columns.")),
                ]
                evidence = EvidenceAliases(reader.admitted([], optional=keys, limit=4096))
                payload["frozen_study_evidence"] = evidence.rows
                payload["column_names"] = {
                    cid: self.column_labels[cid] for key in evidence.keys.values() for cid in state.evidence[key].participants
                    if cid in self.columns and self.column_labels[cid] in self.column_by_name
                }
            version, proposed = self._asked(
                version, state, state.phase, WorkPlan,
                "\n\n".join([SKEPTIC_INQUIRY if role == "skeptic" else AUTHOR_INQUIRY, SCOPE_SELECTION, SYNTHESIS_GUIDANCE]
                            + ([TEMPORAL_SELECTION] if self._inspection(state) else [])),
                payload, check,
            )
            state.pending_inquiry = PendingInquiry(role=role, plan=proposed)
            version = self.store.save(self.run, version, state, "Registered required frozen inquiry scopes.")
        plan = state.pending_inquiry.plan
        version = self._collect(version, state, reader, role, plan)
        state.plans.append(plan)
        state.pending_inquiry = None
        state.phase = "author_plan" if role == "skeptic" else "proposal"
        return version, f"Recorded {role} inquiry scopes and completed their bounded reads."

    def _author_instruction(self, state: DesignCheckpoint) -> str:
        sections = [POLICY_SCIENCE, POLICY_RECORD, EVIDENCE_CITATIONS, SYNTHESIS_GUIDANCE]
        if state.phase == "reconsider":
            sections.append(POLICY_REVISION)
        return "\n\n".join(sections)

    def _proposal(
        self, version: int, state: DesignCheckpoint, reader: ScopeReader,
    ) -> tuple[int, str]:
        before = state.phase
        if state.pending_proposal is not None:
            pending = state.pending_proposal
            return self._complete_proposal(version, state, reader, pending, decision_revisions(state, pending.decisions))
        necessary = [
            key for key in state.required_evidence_keys if key in state.evidence and state.evidence[key].masked
        ]
        if necessary:
            state.disposition = DesignDisposition(
                kind="scientific_limitation", reason="A required record was withheld because it could reveal a prior finding.",
                evidence_keys=necessary,
            )
            state.active_policy_revision = None
            state.phase = "stopped"
            return version, "Stopped because a material prerequisite would expose a prior result."
        independent = state.plans[0]
        row_key = independent.source_row_key
        referenced = [
            *self.comparison_keys, *(row_key.evidence_keys if row_key else []), *sorted(self.question_keys | self.dataset_keys),
            *(objected.evidence_key for objected in state.objections), *state.required_evidence_keys,
            *self._synthesis_keys(state),
            *(state.limitation_objection.evidence_keys if state.limitation_objection else []),
        ]
        aliases = EvidenceAliases(reader.admitted(referenced))
        material_columns = {key for key, item in state.coverage.items() if item.disposition != "unused"}
        admitted_ids = material_columns | self.anchors | {
            cid for key in aliases.keys.values() for cid in state.evidence[key].participants
        }
        if state.inventory_pages == 1:
            # A single reviewed page fits the bounded inventory. Preserve its
            # columns as possible bindings even if the relevance review deprioritized them.
            admitted_ids |= self.columns
        if row_key:
            admitted_ids.update(self.column_by_name[name] for name in row_key.columns)
        previous = state.proposal.policy if state.proposal else None
        previous_bindings = {item.column_id: item.id for item in previous.data.bindings} if previous else {}
        admitted_ids.update(previous_bindings)
        source_storage = self.column_storage() if self.column_storage else {}
        offered_columns = [
            {"id": item.column_id, "binding_id": previous_bindings.get(item.column_id, f"column_{index + 1}"),
             "label": item.name[:120],
             "source_storage": source_storage.get(item.name) or "unspecified",
             "inventory_relevance": state.coverage[item.column_id].disposition}
            for index, item in enumerate(self.inputs.column_roster)
            if item.column_id in admitted_ids and self.labels[item.column_id].allowed(state)
        ]
        offered = {item["id"] for item in offered_columns}
        payload: dict[str, object] = {
            **self._context(state, aliases),
            "evidence": aliases.rows,
            "allowed_evidence_handles": list(aliases.keys),
            "prespecified_comparison_evidence": [
                alias for alias, key in aliases.keys.items() if key in self.comparison_keys
            ],
            "column_bindings": offered_columns,
            "material_inventory": {"count": len(material_columns)},
            "requested_breakdowns": [item.model_dump() for item in independent.requested_breakdowns],
            "independent_source_row_key": aliases.preview(row_key.model_dump()) if row_key else None,
            "allowed_column_ids": sorted(offered),
            "probe_observations": state.probe_notes,
            "open_decisions": state.open_decisions,
            "independent_design_requirements": independent.premise,
            "independent_assignment_grain": independent.assignment_grain,
            "independent_baseline_adjustment_needed": independent.baseline_adjustment_needed,
            "independent_assignment_group_observed": independent.assignment_group_observed,
            "independent_pre_intervention_comparison_available": independent.pre_intervention_comparison_available,
            "material_objections": aliases.preview([item.model_dump(mode="json") for item in state.objections[-8:]]),
        }
        if state.limitation_objection is not None:
            payload["review_of_proposed_limitation"] = aliases.preview(
                state.limitation_objection.model_dump(mode="json")
            )
        current = current_decisions(state)
        if before == "reconsider" and previous:
            if state.coding_reviews:
                payload["implementation_gaps"] = state.coding_reviews[0].review.model_dump(mode="json")["gaps"]
            payload["open_effect_targets"] = state.open_effect_targets
            payload["previous_policy"] = aliases.preview(previous.model_dump(mode="json"))
            payload["affected_decisions"] = aliases.preview([
                decision.model_dump(mode="json") for decision in current.values()
                if decision.id in state.open_decisions
            ])
            payload["preserve_unaffected_decisions"] = aliases.preview([
                decision.model_dump(mode="json") for decision in current.values()
                if decision.id not in state.open_decisions
            ])

        def check(draft: ScientificProposal) -> tuple[ScientificProposal, list[SavedDecision]]:
            draft.evidence_keys = aliases.decode(draft.evidence_keys)
            for decision in draft.decisions:
                decision.evidence_keys = aliases.decode(decision.evidence_keys)
            if draft.policy:
                if before == "reconsider" and previous:
                    # A revision can edit reopened claims. Restore the exact pinned claims and
                    # decisions outside that scope rather than depend on the model copying them.
                    open_ids = set(state.open_decisions)
                    pinned = {claim.id: claim for claim in previous.claims if claim.id not in open_ids}
                    draft.policy.claims = [claim for claim in draft.policy.claims if claim.id not in pinned]
                    draft.decisions = [
                        decision for decision in draft.decisions
                        if decision.id in open_ids or decision.id not in current
                    ]
                else:
                    pinned = {}
                explicit = unique((decision.id for decision in draft.decisions), "Design decision")
                for claim in draft.policy.claims:
                    claim.evidence_keys = aliases.decode(claim.evidence_keys)
                    if claim.id not in explicit:
                        draft.decisions.append(DecisionProposal(
                            id=claim.id, statement=claim.statement,
                            evidence_keys=claim.evidence_keys, depends_on=claim.depends_on,
                        ))
                draft.policy.claims.extend(claim.model_copy(deep=True) for claim in pinned.values())
            if draft.limitation:
                if not draft.limitation.strip():
                    raise PolicyRejected("Describe the scientific limitation without using a target result.")
                if not draft.evidence_keys:
                    raise PolicyRejected("A scientific limitation needs delivered frozen evidence.")
                reader.assert_material_read(set(draft.evidence_keys))
                timeline_seen = any(item.get("name") == "inspect_timeline" for item in state.temporal_observations)
                if not timeline_seen and self._record_temporal(state, TemporalRequest(name="inspect_timeline")):
                    raise PolicyRejected(
                        "Consider the recorded timeline before stopping. Explain what the frozen data supports "
                        "about observed periods and cohorts, then separately assess identification and uncertainty."
                    )
                return draft, []
            assert draft.policy is not None
            if not {item.column_id for item in draft.policy.data.bindings} <= offered:
                raise PolicyRejected("Copy column_id only from this work item's offered column_bindings.")
            incompatible = [binding.id for binding in draft.policy.data.bindings
                            if binding.value_type in {"integer", "number"}
                            and source_storage.get(self.column_labels[binding.column_id]) == "text_required"]
            if incompatible:
                raise PolicyRejected("The frozen source requires text bindings for: " + ", ".join(incompatible) + ".")
            noninteger = [
                binding.id for binding in draft.policy.data.bindings if binding.value_type == "integer"
                and source_storage.get(self.column_labels[binding.column_id]) == "number_or_text"
            ]
            if noninteger:
                raise PolicyRejected(
                    "Use number or text for these frozen bindings because they cannot be represented as signed "
                    "64-bit integers: " + ", ".join(noninteger) + "."
                )
            cited = {key for claim in draft.policy.claims for key in claim.evidence_keys}
            reader.assert_material_read(cited)
            resolve_binding_keys(draft.policy)
            if row_key and len(draft.policy.data.source_views) == 1 and not draft.policy.data.joins:
                reconcile_source_row_key(draft.policy, tuple(self.column_by_name[name] for name in row_key.columns))
                if not set(row_key.evidence_keys) <= cited:
                    raise PolicyRejected("Cite the independent source row key evidence in the policy claims.")
            bind_step_dependencies(draft.policy)
            bind_effect_results(draft.policy)
            bind_anchored_parameters(draft.policy)
            validate_policy(
                draft.policy, self.columns, {key for key, value in state.evidence.items() if not value.masked},
                require_execution_contract=True,
            )
            validate_temporal_evidence(draft.policy, state.evidence)
            validate_assignment_inference(draft.policy, independent.assignment_grain, independent.assignment_group_observed)
            validate_comparative_trajectory(draft.policy, independent.pre_intervention_comparison_available)
            validate_instrumented_fit_support(draft.policy)
            validate_serial_inference(draft.policy)
            validate_window_key_coverage(draft.policy)
            validate_rank_gate_witnesses(draft.policy)
            validate_causal_support(draft.policy, independent.baseline_adjustment_needed)
            bound = {binding.column_id for binding in draft.policy.data.bindings}
            unbound = material_columns - bound
            omitted = [item["label"] for item in offered_columns if item["id"] in unbound]
            rationale = draft.policy.data.unbound_columns_rationale
            if omitted and (not rationale or not rationale.strip()):
                raise PolicyRejected(
                    f"The policy omits {len(omitted)} relevant or unresolved inventory columns, including "
                    + ", ".join(omitted[:8])
                    + ". Bind scientifically necessary columns or explain the omissions in "
                    "data.unbound_columns_rationale, including their effect on identification and interpretation."
                )
            indices: dict[str, set[str]] = defaultdict(set)
            effects = {result_id for effect in draft.policy.effects for result_id in effect.result_ids}
            for result in draft.policy.results:
                if result.id in effects and "estimate" in (result.measures or []):
                    for dimension in result.dimensions:
                        indices[dimension.name].update(dimension.indices)
            for breakdown in independent.requested_breakdowns:
                if not any(set(breakdown.labels) <= labels for labels in indices.values()):
                    raise PolicyRejected(
                        "The Question requests separate primary estimates for "
                        + ", ".join(breakdown.labels)
                        + ". Use these exact labels in a shared ResultSpec dimension. A pooled estimate "
                        "or a label appearing only in a diagnostic does not provide these requested estimates."
                    )
            validate_method_reporting(draft.policy)
            if before == "reconsider" and previous:
                require_effect_target_scope(previous, draft.policy, state.open_effect_targets)
            return draft, decision_revisions(state, draft.decisions)

        version, (draft, revisions) = self._asked(
            version, state, before, ScientificProposal, self._author_instruction(state), payload, check,
        )
        if draft.limitation:
            state.pending_limitation = PendingLimitation(
                originating_phase="reconsider" if before == "reconsider" else "proposal",
                reason=draft.limitation, evidence_keys=draft.evidence_keys,
            )
            state.phase = "critique"
            return version, "Queued independent critique of the proposed scientific limitation."
        state.pending_proposal = draft
        version = self.store.save(self.run, version, state, "Saved the proposed policy pending bound evidence.")
        return self._complete_proposal(version, state, reader, draft, revisions)

    def _complete_proposal(
        self, version: int, state: DesignCheckpoint, reader: ScopeReader, draft: ScientificProposal,
        revisions: list[SavedDecision],
    ) -> tuple[int, str]:
        policy = draft.policy
        assert policy is not None
        bound_ids = {binding.column_id for binding in policy.data.bindings}
        newly_material = {cid for cid in bound_ids if state.coverage[cid].disposition != "relevant"}
        linked = {key for cid in newly_material for key in self.links[cid]}
        prerequisites = {
            key for key in linked if isinstance(self.entries[key], Relationship)
            and self.entries[key].status == "reviewed"
        }
        state.required_evidence_keys = sorted(set(state.required_evidence_keys) | prerequisites)
        extra = linked | {
            key for cid in newly_material for key in self.by_anchor["column", cid] if key.startswith("columns.")
        }
        version = self._read_exact(version, state, reader, extra, "author")
        for cid in newly_material:
            previous = state.coverage[cid]
            state.coverage[cid] = previous.model_copy(update={
                "disposition": "relevant", "revision": previous.revision + 1,
                "reason": "The scientific policy binds this stable column and its known linked evidence was reviewed.",
            })
        state.decisions.extend(revisions)
        state.open_decisions = []
        state.open_effect_targets = []
        state.proposal = draft
        state.pending_proposal = None
        state.phase = "critique"
        return version, "Saved the procedure for review. " + "; ".join(item.statement for item in revisions[:2])

    def _review_limitation(
        self, version: int, state: DesignCheckpoint, reader: ScopeReader, proposed: PendingLimitation,
    ) -> tuple[int, str]:
        aliases = EvidenceAliases(reader.admitted([
            *proposed.evidence_keys, *sorted(self.question_keys | self.dataset_keys),
            *state.required_evidence_keys, *self._synthesis_keys(state),
        ]))

        def check(review: LimitationReview) -> LimitationReview:
            if not review.summary.strip():
                raise PolicyRejected("State an outcome-blind reason for the limitation verdict.")
            review.evidence_keys = aliases.decode(review.evidence_keys)
            if not review.evidence_keys:
                raise PolicyRejected("Cite at least one delivered evidence record for the limitation verdict.")
            reader.assert_material_read(set(review.evidence_keys))
            return review

        version, review = self._asked(
            version, state, "limitation_review", LimitationReview, LIMITATION_REVIEW,
            {**self._context(state, aliases), "evidence": aliases.rows,
             "allowed_evidence_handles": list(aliases.keys),
             "proposed_limitation": aliases.preview(proposed.model_dump(mode="json"))},
            check,
        )
        state.pending_limitation = None
        if review.action == "reconsider":
            if state.limitation_objection is not None:
                raise DesignLimit("Design could not resolve the scientific limitation after independent challenge.")
            state.limitation_objection = review
            state.phase = proposed.originating_phase
            return version, "Returned the challenged limitation to Design for reconsideration."
        state.disposition = DesignDisposition(
            kind="scientific_limitation", reason=review.summary, evidence_keys=review.evidence_keys,
        )
        state.active_policy_revision = None
        state.phase = "stopped"
        return version, "Recorded the independently reviewed scientific limitation."

    def _review(self, version: int, state: DesignCheckpoint, reader: ScopeReader) -> tuple[int, str]:
        if state.pending_limitation is not None:
            return self._review_limitation(version, state, reader, state.pending_limitation)
        if state.pending_inquiry is not None:
            version = self._collect(version, state, reader, "followup", state.pending_inquiry.plan)
            state.pending_inquiry = None
            return version, "Completed a registered material inquiry."
        proposal = state.proposal
        assert proposal is not None and proposal.policy is not None
        frontier = decision_frontier(state)
        menu = self._scope_menu(state, for_followup=True)
        active_evidence = {key for key, item in state.evidence.items() if not item.masked}
        prior_objections = {(item.evidence_key, cid) for item in state.objections for cid in item.decision_ids}
        policy = proposal.policy
        science = policy.model_dump(mode="json")
        cited = [key for claim in policy.claims for key in claim.evidence_keys]
        aliases = EvidenceAliases(reader.admitted([
            *self.comparison_keys, *sorted(self.question_keys | self.dataset_keys),
            *(item.evidence_key for item in state.objections),
            *cited, *state.required_evidence_keys, *self._synthesis_keys(state),
        ]))
        offered_evidence = {alias: key for alias, key in aliases.keys.items() if key in active_evidence}
        policy_revision = fingerprint({"policy": science, "frontier": frontier})
        window = anchored_parameters(policy)
        execution_window = {}
        if window:
            period_parameter, _ = window
            labels = expand_anchored_labels(period_parameter)
            execution_window = {"execution_window": {
                "first_period": labels[0], "last_period": labels[-1], "period_count": len(labels),
                **({"period_labels": labels} if period_parameter.kind != "month_span" else {}),
            }}
        obligations = review_obligations(policy, len(self.columns))
        challenge_input = fingerprint({
            "obligations": obligations,
            "policy_revision": policy_revision, "evidence": sorted(offered_evidence.values()),
            "synthesis": self._synthesis_payload(state, synthesis_view(state.synthesis), aliases),
        })
        challenge = state.scientific_challenge
        needs_challenge = challenge is None or challenge.input_sha256 != challenge_input
        bound_columns = {binding.column_id for binding in policy.data.bindings}
        unbound_by_disposition: dict[str, list[str]] = {"relevant": [], "unresolved": []}
        for column in self.inputs.column_roster:
            coverage = state.coverage.get(column.column_id)
            if column.column_id not in bound_columns and coverage and coverage.disposition in unbound_by_disposition:
                label = column.name[:120] if self.labels[column.column_id].allowed(state) else "[Withheld]"
                unbound_by_disposition[coverage.disposition].append(label)

        def check(review: ScientificReview) -> tuple[ScientificReview, Investigation | None]:
            if review.followup and review.followup.source_row_key:
                raise PolicyRejected("Use a review objection to challenge a source row key.")
            plan = self._resolve(state, review.followup, menu) if review.followup is not None else None
            if plan:
                plan.probes = [probe for probe in plan.probes if self._novel_probe(state, probe.name, probe.keys)]
            new_scope = bool(plan and (
                plan.inquiries or plan.exact_keys or plan.probes
                or any(self._novel_temporal(state, item) for item in plan.temporal_checks)
            ))
            if review.action == "evidence_needed":
                if not new_scope:
                    raise PolicyRejected("Request a concrete unused scope or named probe, or state the unresolved premise.")
            elif new_scope:
                raise PolicyRejected("Only the evidence_needed action can request a new scope.")
            if (review.action == "material_objection") != bool(review.objections):
                raise PolicyRejected("The material_objection action must cite the affected decision and exact supporting evidence.")
            if review.limitation_evidence_keys:
                if review.action != "unresolved":
                    raise PolicyRejected("Only an unresolved verdict can cite evidence of a scientific limitation.")
                review.limitation_evidence_keys = aliases.decode(review.limitation_evidence_keys)
                reader.assert_material_read(set(review.limitation_evidence_keys))
            for objection in review.objections:
                objection.evidence_key = aliases.decode([objection.evidence_key])[0]
                unique(objection.effect_target_ids, "reopened effect target")
                if objection.evidence_key not in active_evidence or not set(objection.decision_ids) <= dict(frontier).keys():
                    raise PolicyRejected("Copy the obstruction's exact evidence handle and IDs from allowed_decision_ids.")
                if any((objection.evidence_key, cid) in prior_objections for cid in objection.decision_ids):
                    raise PolicyRejected("A resolved objection needs new exact evidence to reopen the same decision.")
            if needs_challenge:
                if not review.summary.strip():
                    raise PolicyRejected("Give a reason for the scientific verdict.")
                if review.action == "accept":
                    checks = review.scientific_checks
                    if checks is not None:
                        validate_resolutions(policy, obligations, checks)
                    if checks is None or any(
                        not item.strip()
                        for item in (
                            checks.identification, checks.counterfactual, checks.mean_structure,
                            checks.inference_support, checks.numerical_contract,
                        )
                    ):
                        raise PolicyRejected(
                            "Address identification, the counterfactual, the fitted mean, "
                            "inference support and the numerical contract."
                        )
            else:
                for assessment in review.assessments:
                    assessment.evidence_keys = aliases.decode(assessment.evidence_keys)
                if review.action == "accept":
                    validate_material_review(policy, review, active_evidence)
                    validate_temporal_evidence(policy, state.evidence)
            return review, plan

        review_mode = "challenge" if needs_challenge else "assessment"
        review_prompt = SCIENTIFIC_CHALLENGE if needs_challenge else INDEPENDENT_REVIEW
        version, (review, plan) = self._asked(
            version, state, "scientific_challenge" if needs_challenge else "critique", ScientificReview,
            "\n\n".join([review_prompt, EVIDENCE_CITATIONS, SYNTHESIS_GUIDANCE, SCOPE_SELECTION]
                        + ([TEMPORAL_SELECTION] if self._inspection(state) else [])), {
                **self._context(state, aliases),
                "independent_inquiry": aliases.preview(state.plans[0].model_dump(mode="json")),
                "evidence": aliases.rows,
                "allowed_evidence_handles": list(offered_evidence),
                "review_evidence_claims": aliases.preview([
                    {"claim_id": claim_id, "evidence_keys": keys}
                    for claim_id, keys in frozen_claim_evidence(policy.claims, set(offered_evidence.values())).items()
                ]),
                "review_claim_ids": [claim.id for claim in policy.claims],
                "requested_breakdowns": [item.model_dump() for item in state.plans[0].requested_breakdowns],
                **({"required_scope_resolutions": obligations} if obligations and needs_challenge else {}),
                "review_column_coverage": {
                    "reviewed": len(state.coverage),
                    "bound": len(bound_columns),
                    "unbound": {
                        disposition: {"total": len(labels), "labels": labels[:32]}
                        for disposition, labels in unbound_by_disposition.items()
                    },
                },
                "review_conditional_claim_ids": [
                    claim.id for claim in policy.claims if claim.basis == "conditional_assumption"
                ],
                "allowed_decision_ids": [identity for identity, _ in frontier],
                "prespecified_comparison_evidence": [
                    alias for alias, key in aliases.keys.items() if key in self.comparison_keys
                ],
                "policy_revision_digest": policy_revision,
                "scientific_policy": aliases.preview(science),
                **execution_window,
                "review_mode": review_mode,
                **({"completed_challenge": {
                    "summary": challenge.summary, "checks": challenge.checks.model_dump(mode="json"),
                }} if not needs_challenge and challenge else {}),
                "independent_source_row_key": (
                    aliases.preview(state.plans[0].source_row_key.model_dump()) if state.plans and state.plans[0].source_row_key else None
                ),
                "review_row_key": "Check the complete source row key independently of the analysis or inference unit, and the duplicate/missing integrity gates. Check that required placebo and receipt IDs are distinct.",
                "offered_scopes": self._menu_payload(state, menu),
                "recorded_probe_observations": state.probe_notes,
                "decisions": aliases.preview([item.model_dump(mode="json") for item in state.decisions[-40:]]),
                "required_material_subjects": (
                    [] if needs_challenge else [item.model_dump(mode="json") for item in material_subjects(policy)]
                ),
            }, check,
        )
        if review.action == "evidence_needed":
            assert plan is not None
            state.followups += 1
            state.pending_inquiry = PendingInquiry(role="followup", plan=plan)
            return version, "Registered a scoped material inquiry for independent review."
        if review.action == "unresolved":
            if review.limitation_evidence_keys:
                state.disposition = DesignDisposition(
                    kind="scientific_limitation", reason=review.summary, evidence_keys=review.limitation_evidence_keys,
                )
                state.active_policy_revision = None
                state.phase = "stopped"
                return version, "Recorded the independent review's evidenced scientific limitation."
            raise DesignLimit("The independent review found an unresolved material premise. " + review.summary)
        if review.action == "material_objection":
            state.followups += 1
            for objection in review.objections:
                reopen(state, objection, frontier)
            return version, "Reopened " + ", ".join(state.open_decisions) + ". " + review.summary
        if needs_challenge:
            assert review.scientific_checks is not None
            state.scientific_challenge = ScientificChallengeReceipt(
                input_sha256=challenge_input, summary=review.summary, checks=review.scientific_checks,
            )
            return version, "Accepted the scientific challenge and queued the material assessments."
        state.scientific_review = review
        state.review_digest = material_review_digest(policy, review, frontier)
        state.phase = "coding_review"
        return version, "Scientific review passed. " + review.summary

    def _coding_review(self, version: int, state: DesignCheckpoint) -> tuple[int, str]:
        from backend.analysis_run.coding_instructions import IMPLEMENTABILITY

        assert state.proposal and state.proposal.policy
        policy = state.proposal.policy
        frontier = decision_frontier(state)
        digest = policy_digest(policy, self.run.selection_sha256, frontier)
        decisions = current_decisions(state)
        results = {r.id for r in policy.results}
        effects = {e.id for e in policy.effects}
        prior = state.coding_reviews

        def validate(review: ImplementationReview) -> ImplementationReview:
            for gap in review.gaps:
                if not set(gap.decision_ids) <= decisions.keys() or not set(gap.result_ids) <= results or (
                    not set(gap.effect_target_ids) <= effects
                ):
                    raise PolicyRejected("Use only the exact decision, result and effect IDs in the draft.")
                if not gap.ambiguity.strip() or not gap.alternatives.strip():
                    raise PolicyRejected("Identify the missing decision and its competing implementations.")
            if not review.gaps:
                validate_selection_rules(policy, review)
            if not review.summary.strip():
                raise PolicyRejected("Summarize the implementability verdict.")
            return review

        version, verdict = self._asked(
            version, state, "coding_review", ImplementationReview, IMPLEMENTABILITY,
            {"question": self.inputs.question, "policy": policy.model_dump(mode="json"),
             "review_step_ids": [step.id for step in policy.steps],
             "allowed_decision_ids": list(decisions),
             "decisions": {key: item.statement for key, item in decisions.items()},
             "environment": self.environment.model_dump(mode="json"),
             "previous_review": prior[0].review.model_dump(mode="json") if prior else None},
            validate,
        )
        prior.append(ReviewReceipt(
            draft_sha256=digest, requirements_sha256=self.environment.requirements_sha256, review=verdict,
        ))
        if not verdict.gaps:
            state.phase = "seal"
            return version, "Coding review passed. " + verdict.summary
        if len(prior) == 2:
            state.phase = "stopped"
            state.disposition = DesignDisposition(
                kind="operational_incomplete", reason="Unresolved implementation choice. " + verdict.summary,
            )
            return version, state.disposition.reason
        reopen_decisions(state, {key for gap in verdict.gaps for key in gap.decision_ids},
                         {key for gap in verdict.gaps for key in gap.effect_target_ids})
        return version, "Coding requested clarification. " + verdict.summary

    def advance(self, version: int, state: DesignCheckpoint) -> str:
        working = deepcopy(state)
        reader = ScopeReader(self.read, working)
        try:
            if working.coverage or working.phase != "coverage":
                if not self.question.allowed(working):
                    raise DesignLimit("This unfinished run lacks a reviewed question. Start a new analysis.")
                self.column_by_name = {
                    name: cid for cid, name in self.column_labels.items() if self.labels[cid].allowed(working)
                }
            if working.phase == "coverage":
                version, summary = self._coverage(version, working, reader)
            elif working.phase in {"skeptic_plan", "author_plan"}:
                version, summary = self._approach(version, working, reader)
            elif working.phase in {"proposal", "reconsider"}:
                version, summary = self._proposal(version, working, reader)
            elif working.phase == "critique":
                version, summary = self._review(version, working, reader)
            elif working.phase == "coding_review":
                version, summary = self._coding_review(version, working)
            elif working.phase == "seal":
                if not working.coding_reviews:
                    working.phase = "coding_review"
                    self.store.save(self.run, version, working, "Queued implementability review.")
                    return working.phase
                assert working.proposal and working.proposal.policy
                if working.scientific_review is None:
                    working.phase = "critique"
                    self.store.save(self.run, version, working, "Queued the material review required before sealing.")
                    return working.phase
                Handoffs().seal(self.store, self.run, self.inputs, version, working, working.proposal.policy)
                return "accepted"
            else:
                return working.phase
            self.store.save(self.run, version, working, summary)
        except DesignYield:
            return "yielded"
        except (PolicyRejected, DesignLimit, AnalysisProviderUnavailable) as error:
            current = self.store.checkpoint(self.run.id)
            if current is not None and current[1].phase == state.phase:
                current_version, original = current
                # A provider reservation may already have committed. The accepted
                # frontier remains unchanged until a complete bounded work item saves.
                original.receipts = working.receipts
                original.phase = "stopped"
                original.disposition = DesignDisposition(
                    kind="operational_failure" if isinstance(error, AnalysisProviderUnavailable) else "operational_incomplete",
                    reason=str(error),
                    retryable=isinstance(error, AnalysisProviderUnavailable),
                )
                self.store.save(self.run, current_version, original, "Stopped before scientific policy acceptance.")
            return "stopped"
        return working.phase
