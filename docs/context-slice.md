# Context contract

## Ownership and purpose

The Context component owns source material and keyed context revisions.
It records supplied statements, interpretations, review actions, and qualifications separately.
Preparation creates proposals for review.
It does not create an analysis authorization or prove causal claims.

Sources are the [contracts](../backend/context/contracts.py), [domain operations](../backend/context/domain.py), and [application](../backend/context/application.py).
User procedures are in the [user guide](user-guide.md#prepare-and-review-context).
The [connection map](component-contracts.md#context-connections) describes how Chat and Analysis use the saved revisions.

## Input limits

| Input | Default limit |
| --- | --- |
| Source format | UTF-8 `.txt`, `.md`, or a pasted note |
| One source | 1 MiB |
| Sources per dataset version | 10 |
| Combined preparation text | 100,000 decoded characters |
| Statements in one snapshot | 2,000 |
| Preparation model calls | Four, including failed or interrupted attempts |

Preparation rejects excess text instead of silently truncating the context pack.
Original source bytes, names, checksums, and decoded text remain available.
PDF and Word conversion remain deferred.

## Keyed vocabulary

| Namespace | Fields |
| --- | --- |
| `dataset` | `observations`, `population`, `organization`, `study_process`, `measurement`, `question`, `qualifications` |
| `columns.<column_id>` | `definition`, `concept`, `entity`, `units`, `codes`, `valid_ranges`, `missing_codes`, `method`, `measurement_source`, `determined_by`, `collection_time`, `reference_period`, `construction`, `derivation`, `missingness`, `qualifications` |
| `concepts.<concept_id>` | One described concept or event |
| `relationships.<relationship_id>` | One relationship with exact participants and qualifications |
| `sources.<source_id>` | Original source identity and retrieval metadata |

Dataset and column fields contain statement maps.
Several statements can describe the same field.
Qualified or conflicting accounts remain separate.
Empty fields record no supplied statement.
They do not establish that a relationship or property is absent.

The column UI groups the fields into six sections:
Meaning, Values, Measurement, Construction, Missingness, and Qualifications.
These display groups do not replace the stored keys.

## Statements and provenance

Each statement retains its value, basis, citations, qualifications, status, source, and review provenance.
Corrections can also retain `replaces`, `reason`, and explicit `conflicts_with` references.

| Dimension | Values or meaning |
| --- | --- |
| Basis | `source_statement` or `interpretation` |
| Review status | `proposed`, `reviewed`, `unresolved`, `withdrawn` |
| Authorship | Extraction, review, or message provenance |
| Qualification | Scope or condition attached to the statement |
| Conflict | An explicitly declared incompatible statement reference |

Authorship, review status, and factual basis are separate.
Reviewing an interpretation does not turn it into a supplied fact.
The backend does not infer every prose contradiction from `conflicts_with`.

Citations bind source UUID, one-based line, exact quote, and Unicode code-point offsets.
The end offset is exclusive.
The frontend highlights code points rather than UTF-16 positions.
Original CRLF and multibyte source content remain intact.

## Relationships

Participants reference columns, concepts, or events.
Participant roles can identify origin, destination, condition, or intermediate participation.
A multi-party relationship remains one record.

Optional kinds include measurement, derivation, temporal order, membership, assignment, selection, association, and causal influence.
The complete description remains authoritative context text.
A kind label does not replace the description or qualifications.

Directness can be direct, indirect, or unspecified.
An absence claim distinguishes a direct effect from any pathway.
A missing relationship does not establish either form of absence.

The `related_to` view indexes shared participation.
It is derived at retrieval time and omits withdrawn relationships.
It does not create causal arrows.

## Applied question

Initial preparation saves a draft with source-linked proposals. Review the relevant facts and save a curated revision. [Chat](chat-slice.md) owns questions. A proposed question can link exact outcome columns, exposures, events and evidence for scope and timing. The original `analysis_brief` remains available on historical records and imports. Direct Chat edits create no new pack.

## Reviewed timing

Under **Dataset**, first save a reviewed study-process statement. Open **Study timing**, choose that statement, then choose the period, outcome and any unit column from this dataset. Select year or month and give a common first treated period, or select an adoption column and a never-treated code for staggered starts. Save the reviewed revision.

The declaration is optional. Column roles must be distinct. A conflicting, withdrawn or replaced source requires a new declaration or removal. Design can inspect time structure and bounded pre-treatment summaries only when the frozen declaration is valid. A sentence in the notes cannot grant this access. Removing the declaration affects later revisions only.

## Exact retrieval

The shared operation is `read_context(db, version_id, revision_id, keys)`.
It requires an exact revision.
It does not call a model, change state, or select a newer revision.

Example keys:

```text
dataset.study_process
columns.<column_id>.definition
columns.<column_id>.collection_time.<statement_id>
relationships.<relationship_id>
sources.<source_id>
```

A whole-column read includes applicable dataset statements, direct relationships, and participant definitions.
A relationship read includes participant definitions.
Replacement reads retain predecessor references.
Expansion does not recursively traverse the complete relationship graph.

`requested_keys` records the request.
`included_keys` records dependency additions.
Empty slots outside those keys are projection placeholders.
Use the complete revision endpoint to inspect the full saved pack.

## Reviewing concurrent changes

The workspace polls `context/status` for the current revision ID, source count and latest preparation summary. A changed head or source count refreshes the workspace. A clean editor follows the latest revision unless its URL selects a specific revision. Opening an editor or staging a change pins its original revision. If another reviewer saves first, the draft stays visible until the user discards it or leaves. Refresh failures keep the editor mounted and provide a retry. Concurrent changes are never merged automatically.

## Writes and recovery

Source, preparation, and revision submissions use submission UUIDs.
Preparation and revision writes require the expected parent.
Matching replays return the same saved identity.
Changed submissions and stale parents return conflicts.

A semantic correction creates a new statement identity and withdraws its predecessor in the new revision.
Older revisions remain unchanged.
Reviewing a column does not review its relationships.
An unchanged content and review state does not create another revision.

The worker reserves calls before contacting the provider.
It allows one extraction correction and reassessment cycle within four calls.
Completed steps remain available for recovery.
A stale preparation cannot overwrite a newer pack head.

See [H04 and H05](component-contracts.md#h04-preparation-to-context-publication) for publication handoffs.
See [API reference](api-reference.md) for routes.

## Reference lineage

The original project's keyed vocabulary, citations, and bounded preparation informed this component.
Version-owned PostgreSQL records replace mutable session context.
Preparation does not require a scientific question or profiling workflow.
Old-project files and stored data are not modified or silently imported.
