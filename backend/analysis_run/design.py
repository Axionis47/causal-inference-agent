"""Bounded Design controller over frozen reads, a model port and durable Run state."""

from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
from typing import Literal

from pydantic import BaseModel

from backend.analysis_run.contracts import AnchorKind, EvidenceQuery, canonical_bytes, fingerprint
from backend.analysis_run.design_contracts import (
    CoverageReview,
    DecisionProposal,
    DesignCheckpoint,
    DesignDisposition,
    Investigation,
    LimitationReview,
    PendingInquiry,
    PendingLimitation,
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
    ScopeReader,
    exact_reviewed_compound_key,
    is_reviewed_identity,
    outcome_safe,
)
from backend.analysis_run.design_instructions import (
    AUTHOR_INQUIRY,
    COLUMN_REVIEW,
    EVIDENCE_CITATIONS,
    FROZEN_INPUT_RULES,
    INDEPENDENT_REVIEW,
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
from backend.analysis_run.design_ports import (
    DesignModel,
    DesignProviderUnavailable,
    DesignRepository,
    MetadataProbe,
)
from backend.analysis_run.design_synthesis import SynthesisFinding, synthesis_view
from backend.analysis_run.design_temporal import TemporalInspection, TemporalRequest
from backend.analysis_run.handoffs import (
    Handoffs,
    current_decisions,
    decision_frontier,
    material_review_digest,
    material_subjects,
    reopen,
    require_effect_target_scope,
    resolved_claim_evidence,
    save_decisions,
    validate_material_review,
    validate_temporal_evidence,
)
from backend.analysis_run.policy import (
    FULL_COLUMN_RANK_RULE,
    ClaimSpec,
    PolicyRejected,
    anchored_parameters,
    bind_anchored_parameters,
    bind_effect_results,
    bind_step_dependencies,
    expand_anchored_labels,
    reconcile_source_row_key,
    require_declared_optimizer,
    require_solution_identification,
    resolve_binding_keys,
    unique,
    validate_assignment_inference,
    validate_causal_support,
    validate_comparative_trajectory,
    validate_finite_test_tail,
    validate_instrumented_fit_support,
    validate_policy,
    validate_rank_gate_witnesses,
    validate_row_identity,
    validate_serial_inference,
    validate_window_key_coverage,
)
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
RESPONSE_LIMIT_REPAIR = (
    "The provider stopped before completing the response. Keep explanations concise "
    "and include all required fields in one complete record."
)


def output_allowance(schema: type[BaseModel], payload: dict[str, object]) -> int:
    if schema is ScientificProposal:
        columns = payload.get("column_bindings")
        ordinary = min(24_576, 12_288 + 768 * (len(columns) if isinstance(columns, list) else 0))
        cutoffs = payload.get("draft_provider_cutoffs")
        if type(cutoffs) is not int:
            cutoffs = int(payload.get("last_rejection") == RESPONSE_LIMIT_REPAIR)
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
        self, store: DesignRepository, model: DesignModel, probe: MetadataProbe, run: RunRecord,
        inputs: FrozenInputs, reader: Callable[[EvidenceQuery], bytes],
        *, should_yield: Callable[[], bool] | None = None, token_ceiling: int | None = None,
        observed_tokens: Callable[[BaseModel], int] | None = None,
        column_storage: Callable[[], dict[str, CsvRepresentation]] | None = None,
        temporal_inspection: TemporalInspection | None = None,
    ) -> None:
        self.store, self.model, self.probe = store, model, probe
        self.run, self.inputs, self.read = run, inputs, reader
        self.should_yield = should_yield
        self.token_ceiling = token_ceiling
        self.observed_tokens = observed_tokens
        self.column_storage = column_storage
        self.temporal_inspection = temporal_inspection
        self.column_labels = {item.column_id: item.name for item in inputs.column_roster}
        self.columns = set(self.column_labels)
        self.entries = dict(statement_entries(inputs.content))
        self.brief = inputs.content.analysis_brief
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
        self.identities: dict[str, set[str]] = defaultdict(set)
        self.row_keys: dict[tuple[str, ...], set[str]] = defaultdict(set)
        column_names = {name: cid for cid, name in self.column_labels.items()}
        for key, statement in self.entries.items():
            if statement.status == "reviewed" and (key.startswith("dataset.") or key.startswith("columns.")):
                declared = exact_reviewed_compound_key(statement.value, column_names)
                if declared and (not key.startswith("columns.") or key.split(".")[1] in declared):
                    self.row_keys[declared].add(key)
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
                if field in {"definition", "concept", "entity", "construction"} and is_reviewed_identity(statement.value):
                    self.identities[cid].add(key)
                if field in {"definition", "collection_time", "reference_period", "derivation", "missingness"}:
                    if outcome_safe(statement.value):
                        self.descriptions[cid].append((field, statement.value, key))
        question = selected_question(self.brief) if self.brief else None
        self.anchors = set(question.outcome_columns) | {
            cid for exposure in question.exposures for cid in exposure.column_ids
        } if question else set()

    def _asked[T: BaseModel](
        self, version: int, state: DesignCheckpoint, work: str, schema: type[T],
        instruction: str, payload: dict[str, object], validate: Callable[[T], None] | None = None,
    ) -> tuple[int, T]:
        repairs = state.pending_model_repairs.setdefault(work, [])
        # A killed worker can leave a reservation without either a result or a
        # recorded repair. Allow one replacement for that interrupted attempt.
        if state.pending_model_calls.get(work, 0) - len(repairs) >= 2:
            raise DesignProviderUnavailable(f"Design could not recover the interrupted {work} call.")
        instructions = FROZEN_INPUT_RULES + "\n\n" + instruction
        response_schema = scientific_response_schema() if schema is ScientificProposal else schema.model_json_schema()
        while True:
            scoped_payload = {**payload, **({"last_rejection": repairs[-1]} if repairs else {})}
            if schema in {ScientificProposal, ScientificReview} and len(repairs) > 1:
                scoped_payload["earlier_rejections"] = repairs[-4:-1]
            if schema is ScientificProposal and RESPONSE_LIMIT_REPAIR in repairs:
                scoped_payload["draft_provider_cutoffs"] = repairs.count(RESPONSE_LIMIT_REPAIR)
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
            version = self.store.save(self.run, version, state, f"Reserved {reserved} token units for Design work {work}.")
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
                    version = self.store.save(self.run, version, state, f"Provider reported {observed} tokens for {work}.")
                if validate is not None:
                    validate(result)
            except (DesignProviderUnavailable, PolicyRejected) as error:
                if isinstance(error, DesignProviderUnavailable) and error.observed_tokens:
                    state.model_tokens_observed += error.observed_tokens
                    version = self.store.save(
                        self.run, version, state, f"Provider reported {error.observed_tokens} tokens for {work}.",
                    )
                rejection = str(error)
                limit = 2 if rejection == RESPONSE_LIMIT_REPAIR else 1
                if repairs.count(rejection) >= limit:
                    raise
                repairs.append(rejection)
                if schema is ScientificProposal and not isinstance(error, DesignProviderUnavailable):
                    state.pending_rejected_proposal = rejected_proposal
                version = self.store.save(self.run, version, state, f"Registered a distinct repair for Design work {work}.")
                if self.continue_later(version, state):
                    raise DesignYield from None
            else:
                del state.pending_model_calls[work]
                del state.pending_model_repairs[work]
                if schema is ScientificProposal:
                    state.pending_rejected_proposal = None
                return version, result

    def _context(self, state: DesignCheckpoint, aliases: EvidenceAliases | None = None) -> dict[str, object]:
        root_keys = sorted(self.dataset_keys | self.question_keys)
        return {
            "question": self.inputs.question,
            "dataset_evidence_keys": root_keys[:32],
            "dataset_scope_has_more_keys": len(root_keys) > 32,
            "study_synthesis": self._synthesis_payload(state, synthesis_view(state.synthesis), aliases),
            **({"temporal_inspection": self.temporal_inspection.menu(),
                "temporal_observations": state.temporal_observations} if self.temporal_inspection else {}),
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
        batch: list[dict[str, object]] = [
            {"id": item.id, "label": (item.label[:100] if outcome_safe(item.label) else "[Withheld]"),
             "relationship_count": len(self.links[item.id])}
            for item in page.inventory
        ]
        source_keys: dict[str, list[str]] = {}
        for row, item in zip(batch, page.inventory, strict=True):
            fields = sorted(self.descriptions[item.id], key=lambda pair: pair[0] != "definition")
            row["reviewed_meaning_timing"] = [{"field": field, "text": value[:120]} for field, value, _ in fields[:2]]
            row["relationship_pointers"] = sorted(self.links[item.id])[:2]
            if len(canonical_bytes(batch)) > 8192:
                row.pop("reviewed_meaning_timing")
                row.pop("relationship_pointers")
            else:
                source_keys[item.id] = [key for _, _, key in fields[:2]]

        visible = synthesis_view(state.synthesis)
        prior_findings = {item.id: item for item in visible}

        def check(review: CoverageReview) -> None:
            submitted = unique((cid for group in review.groups for cid in group.column_ids), "inventory disposition")
            if submitted != {item.id for item in page.inventory} or submitted & state.coverage.keys():
                raise PolicyRejected("The review must cover each requested column exactly once.")
            for update in review.synthesis_updates:
                if not unique(update.column_ids, "synthesis column") <= ids:
                    raise PolicyRejected("Synthesis updates must name columns from the current inventory page.")
                if not update.statement.strip() or not outcome_safe(update.statement):
                    raise PolicyRejected("A synthesis update must contain an outcome-blind lead or question.")
                if update.related_finding and update.related_finding not in prior_findings:
                    raise PolicyRejected("Relate a synthesis update only to a finding offered on this page.")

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
        for pages in reader.exact(keys, role):
            version = self.store.save(
                self.run, version, state, f"Completed a frozen {role} evidence scope in {pages} page(s).",
            )
            if self.continue_later(version, state):
                raise DesignYield
        return version

    def _collect(
        self, version: int, state: DesignCheckpoint, reader: ScopeReader, plan: Investigation,
        role: Literal["author", "skeptic", "followup"], *, automatic: bool = False,
    ) -> int:
        if automatic:
            relevant = {cid for cid, item in state.coverage.items() if item.disposition != "unused"} | self.anchors
            identity = {key for keys in self.identities.values() for key in keys}
            row_keys = {key for keys in self.row_keys.values() for key in keys}
            linked = {key for cid in relevant for key in self.links[cid]}
            mandatory = self.question_keys | identity | row_keys | {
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
            version = self._read_exact(version, state, reader, definitions, role)
        requested = set(plan.exact_keys) | {
            key for item in plan.inquiries for key in self.by_anchor[item.kind, item.id]
        }
        version = self._read_exact(version, state, reader, requested, role)
        for probe in plan.probes:
            if not self._novel_probe(state, probe.name, probe.keys):
                continue
            state.probe_fingerprints.append(self._probe_key(probe.name, probe.keys))
            try:
                observation = self.probe.run(probe.name, probe.keys)
            except OSError:
                observation = f"{probe.name}: unavailable for admitted metadata."
            state.probe_notes.append(observation)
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

    def _novel_temporal(self, state: DesignCheckpoint, check: TemporalRequest) -> bool:
        return (self.temporal_inspection is not None and len(state.temporal_observations) < 8
                and fingerprint(check.model_dump()) not in state.probe_fingerprints)

    def _record_temporal(self, state: DesignCheckpoint, check: TemporalRequest) -> bool:
        inspection = self.temporal_inspection
        if inspection is None or not self._novel_temporal(state, check):
            return False
        state.probe_fingerprints.append(fingerprint(check.model_dump()))
        state.temporal_observations.append(inspection.run(check))
        return True

    def _menu_payload(
        self, menu: dict[str, tuple[str, AnchorKind | None, str]],
    ) -> list[dict[str, object]]:
        result: list[dict[str, object]] = []
        for handle, (mode, kind, identity) in menu.items():
            statement = self.entries.get(identity)
            hint = ""
            if kind == "column":
                hint = self.column_labels[identity]
            elif statement is not None:
                hint = statement.value
            result.append({
                "handle": handle, "mode": mode, "kind": kind, "id": identity,
                "safe_hint": hint[:120] if hint and outcome_safe(hint) else None,
            })
        return result

    def _resolve(self, plan: WorkPlan, menu: dict[str, tuple[str, AnchorKind | None, str]]) -> Investigation:
        selected = unique(plan.scope_handles, "offered scope handle")
        if not selected <= menu.keys():
            raise PolicyRejected("Select only exact handles from the offered scope menu.")
        if plan.temporal_checks and self.temporal_inspection is None:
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
            "premise": plan.premise, "inquiries": inquiries, "exact_keys": exact,
            "probes": plan.probes, "temporal_checks": plan.temporal_checks,
            "requested_breakdowns": plan.requested_breakdowns, "assignment_grain": plan.assignment_grain,
            "baseline_adjustment_needed": plan.baseline_adjustment_needed,
            "assignment_group_observed": plan.assignment_group_observed,
            "pre_intervention_comparison_available": plan.pre_intervention_comparison_available,
        })

    def _approach(self, version: int, state: DesignCheckpoint, reader: ScopeReader) -> tuple[int, str]:
        role: Literal["author", "skeptic"] = "skeptic" if state.phase == "skeptic_plan" else "author"
        if state.pending_inquiry is None:
            version = self._collect(
                version, state, reader, Investigation(premise="Load known frozen prerequisites."),
                role, automatic=True,
            )
            menu = self._scope_menu(state)

            def check(plan: WorkPlan) -> None:
                self._resolve(plan, menu)

            payload = {**self._context(state), "role": role, "offered_scopes": self._menu_payload(menu)}
            if role == "skeptic":
                study_records: list[dict[str, object]] = []
                keys = list(dict.fromkeys([
                    *self.comparison_keys, *sorted(self.question_keys | self.dataset_keys),
                    *self._synthesis_keys(state), *state.required_evidence_keys,
                ]))
                for key in keys:
                    evidence = state.evidence.get(key)
                    if evidence is not None and not evidence.masked:
                        record = evidence.model_dump(mode="json")
                        if len(canonical_bytes([*study_records, record])) <= 4096:
                            study_records.append(record)
                payload["frozen_study_evidence"] = EvidenceAliases(study_records).rows
            version, proposed = self._asked(
                version, state, state.phase, WorkPlan,
                "\n\n".join([SKEPTIC_INQUIRY if role == "skeptic" else AUTHOR_INQUIRY, SCOPE_SELECTION, SYNTHESIS_GUIDANCE]
                            + ([TEMPORAL_SELECTION] if self.temporal_inspection else [])),
                payload, check,
            )
            state.pending_inquiry = PendingInquiry(role=role, plan=self._resolve(proposed, menu))
            version = self.store.save(self.run, version, state, "Registered required frozen inquiry scopes.")
        plan = state.pending_inquiry.plan
        version = self._collect(version, state, reader, plan, role)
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
            return self._complete_proposal(version, state, reader, state.pending_proposal)
        necessary = [
            key for key in state.required_evidence_keys if key in state.evidence and state.evidence[key].masked
        ]
        if necessary:
            state.disposition = DesignDisposition(
                kind="scientific_limitation", reason="A required frozen evidence record inseparably exposes a prior result.",
                evidence_keys=necessary,
            )
            state.active_policy_revision = None
            state.phase = "stopped"
            return version, "Stopped because a material prerequisite would expose a prior result."
        row_key_evidence = sorted({key for keys in self.row_keys.values() for key in keys})
        referenced = [
            *self.comparison_keys, *row_key_evidence, *sorted(self.question_keys | self.dataset_keys),
            *(objected.evidence_key for objected in state.objections), *state.required_evidence_keys,
            *self._synthesis_keys(state),
            *(state.limitation_objection.evidence_keys if state.limitation_objection else []),
        ]
        admitted = reader.admitted(referenced)
        aliases = EvidenceAliases(admitted)
        admitted_ids: set[str] = set()
        for item in admitted:
            participants = item.get("participants")
            if isinstance(participants, list):
                admitted_ids.update(str(cid) for cid in participants)
        admitted_ids |= {key for key, row in state.coverage.items() if row.disposition != "unused"}
        if state.inventory_pages == 1:
            # A single reviewed page fits the bounded inventory. Preserve its
            # columns as possible bindings even if the relevance review deprioritized them.
            admitted_ids |= self.columns
        admitted_ids |= self.anchors | self.identities.keys()
        admitted_ids |= {cid for key in self.row_keys for cid in key}
        if state.proposal and state.proposal.policy:
            admitted_ids |= {binding.column_id for binding in state.proposal.policy.data.bindings}
        previous_bindings = {
            binding.column_id: binding.id
            for binding in state.proposal.policy.data.bindings
        } if state.proposal and state.proposal.policy else {}
        source_storage = self.column_storage() if self.column_storage else {}
        offered_columns = [
            {"id": item.column_id, "binding_id": previous_bindings.get(item.column_id, f"column_{index + 1}"),
             "label": item.name[:120] if outcome_safe(item.name) else "[Withheld]",
             "source_storage": source_storage.get(item.name) or "unspecified",
             "inventory_relevance": state.coverage[item.column_id].disposition}
            for index, item in enumerate(self.inputs.column_roster) if item.column_id in admitted_ids
        ]
        offered = {item["id"] for item in offered_columns}
        material_columns = {key for key, item in state.coverage.items() if item.disposition != "unused"}
        requested_breakdowns = state.plans[0].requested_breakdowns if state.plans else []
        payload: dict[str, object] = {
            **self._context(state, aliases),
            "evidence": aliases.rows,
            "allowed_evidence_handles": list(aliases.keys),
            "prespecified_comparison_evidence": [
                alias for alias, key in aliases.keys.items() if key in self.comparison_keys
            ],
            "column_bindings": offered_columns,
            "material_inventory": {"count": len(material_columns)},
            "requested_breakdowns": [item.model_dump() for item in requested_breakdowns],
            "reviewed_source_row_keys": [
                {"column_ids": list(cids), "evidence_handles": [alias for alias, key in aliases.keys.items() if key in keys]}
                for cids, keys in self.row_keys.items()
            ],
            "reviewed_identity_bindings": [
                {"column_id": cid, "evidence_handles": [alias for alias, key in aliases.keys.items() if key in self.identities[cid]]}
                for cid in sorted(self.identities)
            ],
            "allowed_column_ids": sorted(offered),
            "probe_observations": state.probe_notes,
            "open_decisions": state.open_decisions,
            "independent_design_requirements": state.plans[0].premise if state.plans else None,
            "independent_assignment_grain": state.plans[0].assignment_grain if state.plans else None,
            "independent_baseline_adjustment_needed": state.plans[0].baseline_adjustment_needed if state.plans else None,
            "independent_assignment_group_observed": state.plans[0].assignment_group_observed if state.plans else None,
            "independent_pre_intervention_comparison_available": (
                state.plans[0].pre_intervention_comparison_available if state.plans else None
            ),
            "material_objections": aliases.preview([item.model_dump(mode="json") for item in state.objections[-8:]]),
        }
        if state.limitation_objection is not None:
            payload["review_of_proposed_limitation"] = aliases.preview(
                state.limitation_objection.model_dump(mode="json")
            )
        if before == "reconsider" and state.proposal:
            payload["open_effect_targets"] = state.open_effect_targets
            payload["previous_policy"] = aliases.preview(
                state.proposal.policy.model_dump(mode="json") if state.proposal.policy else None
            )
            payload["affected_decisions"] = aliases.preview([
                decision.model_dump(mode="json") for decision in current_decisions(state).values()
                if decision.id in state.open_decisions
            ])
            payload["preserve_unaffected_decisions"] = aliases.preview([
                decision.model_dump(mode="json") for decision in current_decisions(state).values()
                if decision.id not in state.open_decisions
            ])

        def check(draft: ScientificProposal) -> None:
            draft.evidence_keys = aliases.decode(draft.evidence_keys)
            for decision in draft.decisions:
                decision.evidence_keys = aliases.decode(decision.evidence_keys)
            if draft.policy:
                if before == "reconsider" and state.proposal and state.proposal.policy:
                    # A revision can edit reopened claims. Restore the exact pinned claims and
                    # decisions outside that scope rather than depend on the model copying them.
                    open_ids = set(state.open_decisions)
                    pinned = {
                        claim.id: claim for claim in state.proposal.policy.claims if claim.id not in open_ids
                    }
                    draft.policy.claims = [claim for claim in draft.policy.claims if claim.id not in pinned]
                    draft.decisions = [
                        decision for decision in draft.decisions
                        if decision.id in open_ids or decision.id not in current_decisions(state)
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
                if not draft.limitation or not outcome_safe(draft.limitation):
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
                return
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
            reader.assert_material_read({key for claim in draft.policy.claims for key in claim.evidence_keys})
            resolve_binding_keys(draft.policy)
            if len(self.row_keys) == 1 and len(draft.policy.data.source_views) == 1 and not draft.policy.data.joins:
                key_columns, witness = next(iter(self.row_keys.items()))
                reconcile_source_row_key(draft.policy, key_columns)
                name = "frozen_source_row_key"
                if name not in {claim.id for claim in draft.policy.claims}:
                    if len(draft.policy.claims) >= 64:
                        raise PolicyRejected("Reserve one claim for the exact reviewed source row key.")
                    labels = {column.column_id: column.name for column in self.inputs.column_roster}
                    statement = "The frozen source observation key includes " + " and ".join(labels[cid] for cid in key_columns) + "."
                    keys = sorted(witness)
                    draft.policy.claims.append(ClaimSpec(id=name, statement=statement, basis="supplied_fact", evidence_keys=keys))
                    draft.decisions.append(DecisionProposal(id=name, statement=statement, evidence_keys=keys))
            validate_row_identity(draft.policy, set(self.identities))
            bind_step_dependencies(draft.policy)
            bind_effect_results(draft.policy)
            bind_anchored_parameters(draft.policy)
            validate_policy(
                draft.policy, self.columns, {key for key, value in state.evidence.items() if not value.masked},
                require_execution_contract=True,
            )
            validate_temporal_evidence(draft.policy, state.evidence)
            validate_assignment_inference(
                draft.policy,
                state.plans[0].assignment_grain if state.plans else None,
                state.plans[0].assignment_group_observed if state.plans else None,
            )
            validate_comparative_trajectory(
                draft.policy, state.plans[0].pre_intervention_comparison_available if state.plans else None,
            )
            validate_instrumented_fit_support(draft.policy)
            validate_serial_inference(draft.policy)
            validate_window_key_coverage(draft.policy)
            validate_rank_gate_witnesses(draft.policy)
            validate_causal_support(draft.policy, state.plans[0].baseline_adjustment_needed if state.plans else None)
            bound = {binding.column_id for binding in draft.policy.data.bindings}
            unbound = material_columns - bound
            omitted = [item["label"] for item in offered_columns if item["id"] in unbound]
            rationale = draft.policy.data.unbound_columns_rationale
            if omitted and (not rationale or not rationale.strip() or not outcome_safe(rationale)):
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
            for breakdown in requested_breakdowns:
                if not any(set(breakdown.labels) <= labels for labels in indices.values()):
                    raise PolicyRejected(
                        "The Question requests separate primary estimates for "
                        + ", ".join(breakdown.labels)
                        + ". Use these exact labels in a shared ResultSpec dimension. A pooled estimate "
                        "or a label appearing only in a diagnostic does not provide these requested estimates."
                    )
            for step in draft.policy.steps:
                require_declared_optimizer(step)
                optimization = step.method.optimization
                if optimization is None:
                    continue
                solver = optimization.solver
                if solver is None:
                    raise PolicyRejected(
                        f"Step {step.id} declares numerical optimization. Seal one exact callable, "
                        "algorithm, objective gradient and scalar controls in method.optimization.solver."
                    )
                require_solution_identification(step.method)
                if optimization.scaling is None:
                    raise PolicyRejected(
                        f"Step {step.id} must declare method.optimization.scaling and the units of its solver tolerance. "
                        "Use initial objective magnitude or one exact positive fixed divisor."
                    )
                if solver.callable == "scipy.optimize.minimize":
                    if optimization.scaling.method != "initial_objective_magnitude":
                        raise PolicyRejected(
                            f"Step {step.id} must condition the direct minimizer in every original and reference fit. "
                            "Set optimization.scaling.method to initial_objective_magnitude and state the solver tolerance "
                            "on that normalized scale. Scale the full objective and its derivatives by the same factor."
                        )
                    misnamed = [control.name for control in solver.controls
                                if control.name != "tol" and not control.name.startswith("options.")]
                    if misnamed:
                        raise PolicyRejected(
                            f"Step {step.id} uses scipy.optimize.minimize. Put "
                            + ", ".join(misnamed)
                            + " in its options dictionary. Encode each as options.<name> in solver.controls. "
                            "The generic top-level tolerance tol is distinct from options.ftol or options.gtol."
                        )
            for diagnostic in draft.policy.checks:
                if (diagnostic.requirement == "full_rank_design_matrix"
                        and diagnostic.decision_rule != FULL_COLUMN_RANK_RULE):
                    raise PolicyRejected(
                        f"Check {diagnostic.id} must determine full column rank from the fitted design matrix. "
                        f"Set its decision_rule to: {FULL_COLUMN_RANK_RULE} "
                        "Declare pass and adverse outcome labels, and specify the terms and coding of the "
                        "actual matrix in the owning method."
                    )
                if (
                    diagnostic.kind in {"diagnostic", "sensitivity"}
                    and len(diagnostic.valid_outcomes) > 1
                    and not diagnostic.decision_rule
                ):
                    raise PolicyRejected(
                        f"Check {diagnostic.id} has multiple scientific outcomes. Set its decision_rule to the "
                        "exact predicate for each outcome, including threshold and sample. "
                        "Use a numeric diagnostic result if no categorical threshold is justified."
                    )
            for result in draft.policy.results:
                validate_finite_test_tail(result)
                measures = result.measures or []
                wald = result.inference.wald if result.inference else None
                if wald is not None and wald.reporting_transform is None:
                    raise PolicyRejected(
                        f"Result {result.id} must declare how Wald inference moves from the fitted scale "
                        "to reporting units. Set inference.wald.reporting_transform to identity or exponential."
                    )
                if "count" in measures and not result.count_rule:
                    raise PolicyRejected(
                        f"Result {result.id} must state the exact population and arithmetic for count in result.count_rule."
                    )
                if "standard_error" in measures and (
                    result.inference is None or not result.inference.standard_error_rule
                ):
                    raise PolicyRejected(
                        f"Result {result.id} must seal the exact standard-error formula and divisor "
                        "or degrees-of-freedom correction in inference.standard_error_rule."
                    )
                if "degrees_of_freedom" in (result.measures or []) and (
                    result.inference is None or not result.inference.degrees_of_freedom_rule
                ):
                    raise PolicyRejected(
                        f"Result {result.id} reports degrees_of_freedom. Seal its exact calculation "
                        "in inference.degrees_of_freedom_rule."
                    )
                if (
                    "p_value" in (result.measures or []) and result.inference is not None
                    and result.inference.wald is None and result.inference.test_calibration is None
                ):
                    raise PolicyRejected(
                        f"Result {result.id} reports a p-value outside the direct Wald contract. Give the exact "
                        "statistic, null reference construction and tail formula in inference.test_calibration."
                    )
            if before == "reconsider" and state.proposal and state.proposal.policy:
                require_effect_target_scope(state.proposal.policy, draft.policy, state.open_effect_targets)
            save_decisions(state.model_copy(deep=True), draft.decisions)

        version, draft = self._asked(version, state, before, ScientificProposal, self._author_instruction(state), payload, check)
        if draft.limitation:
            if not draft.evidence_keys or not set(draft.evidence_keys) <= state.evidence.keys():
                raise PolicyRejected("A scientific limitation requires delivered frozen evidence.")
            state.pending_limitation = PendingLimitation(
                originating_phase="reconsider" if before == "reconsider" else "proposal",
                reason=draft.limitation, evidence_keys=draft.evidence_keys,
            )
            state.phase = "critique"
            return version, "Queued independent critique of the proposed scientific limitation."
        state.pending_proposal = draft
        version = self.store.save(self.run, version, state, "Saved the proposed policy pending bound evidence.")
        return self._complete_proposal(version, state, reader, draft)

    def _complete_proposal(
        self, version: int, state: DesignCheckpoint, reader: ScopeReader, draft: ScientificProposal,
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
        save_decisions(state, draft.decisions)
        state.proposal = draft
        state.pending_proposal = None
        state.phase = "critique"
        return version, "Recorded the proposed scientific policy and its decision revisions."

    def _review_limitation(
        self, version: int, state: DesignCheckpoint, reader: ScopeReader, proposed: PendingLimitation,
    ) -> tuple[int, str]:
        aliases = EvidenceAliases(reader.admitted([
            *proposed.evidence_keys, *sorted(self.question_keys | self.dataset_keys),
            *state.required_evidence_keys, *self._synthesis_keys(state),
        ]))

        def check(review: LimitationReview) -> None:
            if not review.summary.strip() or not outcome_safe(review.summary):
                raise PolicyRejected("State an outcome-blind reason for the limitation verdict.")
            review.evidence_keys = aliases.decode(review.evidence_keys)
            if not review.evidence_keys:
                raise PolicyRejected("Cite at least one delivered evidence record for the limitation verdict.")
            reader.assert_material_read(set(review.evidence_keys))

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
            version = self._collect(version, state, reader, state.pending_inquiry.plan, "followup")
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
        challenge_input = fingerprint({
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
                label = column.name[:120] if outcome_safe(column.name) else "[Withheld]"
                unbound_by_disposition[coverage.disposition].append(label)

        def check(review: ScientificReview) -> None:
            plan = self._resolve(review.followup, menu) if review.followup is not None else None
            new_probe = plan is not None and any(
                self._novel_probe(state, probe.name, probe.keys) for probe in plan.probes
            )
            new_temporal = plan is not None and any(self._novel_temporal(state, item) for item in plan.temporal_checks)
            new_scope = bool(plan and (plan.inquiries or plan.exact_keys or new_probe or new_temporal))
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
                if not review.summary.strip() or not outcome_safe(review.summary):
                    raise PolicyRejected("Give an outcome-blind scientific reason for the critique verdict.")
                if review.action == "accept":
                    checks = review.scientific_checks
                    if checks is None or any(
                        not item.strip() or not outcome_safe(item)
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

        review_mode = "challenge" if needs_challenge else "assessment"
        review_prompt = SCIENTIFIC_CHALLENGE if needs_challenge else INDEPENDENT_REVIEW
        version, review = self._asked(
            version, state, "scientific_challenge" if needs_challenge else "critique", ScientificReview,
            "\n\n".join([review_prompt, EVIDENCE_CITATIONS, SYNTHESIS_GUIDANCE, SCOPE_SELECTION]
                        + ([TEMPORAL_SELECTION] if self.temporal_inspection else [])), {
                **self._context(state, aliases),
                "independent_inquiry": aliases.preview(state.plans[0].model_dump(mode="json")),
                "evidence": aliases.rows,
                "allowed_evidence_handles": list(offered_evidence),
                "review_evidence_claims": aliases.preview([
                    {"claim_id": claim_id, "evidence_keys": keys}
                    for claim_id, keys in resolved_claim_evidence(policy, set(offered_evidence.values())).items()
                ]),
                "review_claim_ids": [claim.id for claim in policy.claims],
                "requested_breakdowns": [item.model_dump() for item in state.plans[0].requested_breakdowns],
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
                "reviewed_identity_bindings": [
                    {"column_id": cid, "evidence_handles": [alias for alias, key in aliases.keys.items() if key in self.identities[cid]]}
                    for cid in sorted(self.identities)
                ],
                "reviewed_source_row_keys": [
                    {"column_ids": list(cids), "evidence_handles": [alias for alias, key in aliases.keys.items() if key in keys]}
                    for cids, keys in self.row_keys.items()
                ],
                "review_row_key": "Check the complete source row key independently of the analysis or inference unit, and the duplicate/missing integrity gates. Check that required placebo and receipt IDs are distinct.",
                "offered_scopes": self._menu_payload(menu),
                "recorded_probe_observations": state.probe_notes,
                "decisions": aliases.preview([item.model_dump(mode="json") for item in state.decisions[-40:]]),
                "required_material_subjects": (
                    [] if needs_challenge else [item.model_dump(mode="json") for item in material_subjects(policy)]
                ),
            }, check,
        )
        if review.action == "evidence_needed":
            assert review.followup is not None
            state.followups += 1
            plan = self._resolve(review.followup, menu)
            plan.probes = [
                probe for probe in plan.probes if self._novel_probe(state, probe.name, probe.keys)
            ]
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
            return version, "Reopened the affected scientific decisions for review."
        if needs_challenge:
            assert review.scientific_checks is not None
            state.scientific_challenge = ScientificChallengeReceipt(
                input_sha256=challenge_input, summary=review.summary, checks=review.scientific_checks,
            )
            return version, "Accepted the scientific challenge and queued the material assessments."
        state.scientific_review = review
        state.review_digest = material_review_digest(policy, review, frontier)
        state.phase = "seal"
        return version, "Accepted the independent review of the exact scientific frontier."

    def advance(self, version: int, state: DesignCheckpoint) -> str:
        working = deepcopy(state)
        reader = ScopeReader(self.read, working)
        if not outcome_safe(self.inputs.question):
            working.phase = "stopped"
            working.disposition = DesignDisposition(
                kind="scientific_limitation", reason="The frozen Question includes prior target-result information.",
            )
            self.store.save(self.run, version, working, "Stopped because the Question exposes a prior result.")
            return working.phase
        try:
            if working.phase == "coverage":
                version, summary = self._coverage(version, working, reader)
            elif working.phase in {"skeptic_plan", "author_plan"}:
                version, summary = self._approach(version, working, reader)
            elif working.phase in {"proposal", "reconsider"}:
                version, summary = self._proposal(version, working, reader)
            elif working.phase == "critique":
                version, summary = self._review(version, working, reader)
            elif working.phase == "seal":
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
        except (PolicyRejected, DesignLimit, DesignProviderUnavailable) as error:
            current = self.store.checkpoint(self.run.id)
            if current is not None and current[1].phase == state.phase:
                current_version, original = current
                # A provider reservation may already have committed. The accepted
                # frontier remains unchanged until a complete bounded work item saves.
                original.receipts = working.receipts
                original.phase = "stopped"
                original.disposition = DesignDisposition(
                    kind="operational_failure" if isinstance(error, DesignProviderUnavailable) else "operational_incomplete",
                    reason=str(error),
                    retryable=isinstance(error, DesignProviderUnavailable),
                )
                self.store.save(self.run, current_version, original, "Stopped before scientific policy acceptance.")
            return "stopped"
        return working.phase
