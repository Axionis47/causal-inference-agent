# Data model and lifecycle

## Authority

[SQLAlchemy models](../backend/models.py) define relational records.
[Alembic migrations](../migrations/versions/) define database changes and enforcement triggers.
Pydantic contracts define validated inputs and public views.
Generated frontend types are not a separate source of truth.

The database stores domain authority, job delivery, and workflow position in separate tables.
Private file storage contains source bytes and generated files.
A complete backup requires the database and referenced files together.

## Record ownership

| Table | Domain owner | Identity and lifecycle |
| --- | --- | --- |
| `users` | Account | Stable UUID and normalized email; password updates retain ownership |
| `auth_sessions` | Account | Hash of a random token; expires or is deleted on logout |
| `datasets` | Dataset | Stable owner-scoped identity; unique owner/submission pair |
| `dataset_versions` | Dataset | Immutable source metadata; unique dataset/version number |
| `source_materials` | Context | Immutable text or note bytes and metadata; version-owned |
| `context_packs` | Context | One pack per dataset version; mutable current-revision pointer |
| `context_revisions` | Context | Immutable content, parent, source membership, review state, and author |
| `context_revision_sources` | Context | Immutable revision/source membership with matching version |
| `context_preparations` | Context workflow | Frozen inputs; bounded calls; append-only processing evidence |
| `conversations` | Chat | Immutable initial dataset/context binding and title |
| `chat_turns` | Chat workflow | Ordered immutable request; processing state; immutable completed reply |
| `chat_artifacts` | Chat | Immutable output manifest published with a completed reply |
| `chat_context_selections` | Chat | Append-only selection created by an applied context proposal |
| `experiment_runs` | Analysis Run | Immutable launch binding; unique owner, conversation, and submission |
| `experiment_events` | Analysis Run | Immutable ordered event within a Run; the launch event commits with the Run |
| `experiment_design_states` | Analysis Run | One versioned Design checkpoint per Run with reviewed scopes and decision state |
| `experiment_policies` | Analysis Run | Immutable accepted scientific policy by Run and revision |
| `experiment_readiness` | Analysis Run | Historical qualification assessments retained from the earlier handoff |
| `experiment_coding` | Analysis Run | One synthetic Coding state per accepted policy revision, with the durable delivery identity |
| `experiment_candidates` | Analysis Run | Immutable implementation attempts ordered within a Coding revision. Generated candidates bind private Python source, typed plan, driver, and library lock digests |
| `experiment_verifications` | Analysis Run | One immutable independent synthetic receipt per verified candidate |
| `experiment_live_intents` | Analysis Run | Durable execution attempt with an immutable grant and dispatch binding per verified candidate |
| `experiment_live_revocations` | Analysis Run | Immutable Run-level revocation recorded before publication |
| `experiment_live_completions` | Analysis Run | Immutable trusted completion per execution intent |
| `experiment_artifacts` | Analysis Run | One published, immutable exact-version manifest per Run and live completion |
## Main relationships

A dataset version owns context packs and conversations. A conversation can have many launches. Each launch fixes one version, context revision and question. Its policies have independent revision numbers. A candidate belongs to one policy revision, and its verification receipt identifies that exact candidate. Only a completed, authorized intent may publish a result to the originating conversation.

## Identity and immutable inputs

All timestamps use timezone-aware UTC.
Public responses exclude password hashes, session hashes, and internal storage keys.
Ownership normally derives through the dataset and its version.
A client cannot select another owner by changing an input field.

A column identity derives from dataset-version identity and position.
The original header remains display and source metadata.
Renamed or reordered datasets require explicit semantic mappings for cross-dataset comparison.
Their raw database identities are not expected to match.

A context revision stores all keyed statements once.
The [Context PostgreSQL adapter](../backend/context/postgres.py) owns table access and stages the revision, source membership, and pack pointer together.
Only Context resolves the private source keys. Consumers receive detached values scoped to an exact dataset version and revision.
It also stores the applied question and exact evidence references when the user applies a question.
The `analysis_brief` JSON key supports the current selection and the historical read format. The current format captures the selection's provenance on the exact revision. Existing revision content and hashes remain immutable.
The current pack pointer can advance without changing previous revisions.
A conversation's applied context selection does not overwrite its initial binding.
Each turn freezes the selected revision at submission.

[PostgresChat](../backend/chat/postgres.py) owns conversation, turn, selection, and artifact ORM access.
Conversation creation takes the dataset-version lock. Send, retry, and Apply take the conversation lock.
For Apply, Context writes the successor revision and moves the pack pointer. Chat appends the selection before both changes commit.
Analysis launch reads the detached Chat scope under the same lock and writes its own frozen inputs in that transaction.
The worker journal owns delivery state, spent calls, receipts, and atomic publication of the reply and immutable manifest.
Private execution and storage metadata stays with those persisted receipts and manifests. Consumers receive detached records and checked bytes.
The Chat repository and worker split uses the existing schema and preserves the checkpoint and receipt formats.

The [Analysis Run launch](analysis-run-evidence.md) pins the applied Context revision and dataset version, plus fingerprints for the Question, Context Pack, and column roster.
It resolves the Question and evidence through the saved Context reference. The launch event and Run are written in one transaction.

For a Design-authorized launch, that transaction also writes the initial Design checkpoint and durable queue entry. The checkpoint records scoped evidence, accepted decisions and the current policy pointer. The [Experiment Policy handoff](experiment-design-handoff.md) saves an immutable scientific policy revision. Policy acceptance updates the checkpoint, policy, and ordered event together. That exact current revision is available to Coding immediately. Earlier readiness rows remain stored as historical assessments.

The policy JSON can store ordered typed parameters, anchored periods, exact inference, and the independent assessment of material choices. The verification receipt JSON binds the current verification profile and gate fingerprint. These fields require no schema migration. Readers preserve historical records and their stored fingerprints.

## Operation states

| Record | States | Transition rule |
| --- | --- | --- |
| Context statement | `proposed`, `reviewed`, `unresolved`, `withdrawn` | A change produces a new revision |
| Context revision | `draft`, `reviewed` | Saved state is immutable |
| Preparation or chat turn | `queued`, `running`, `succeeded`, `failed` | Retry reuses frozen inputs and spent budget |
| Analysis Run | Immutable binding | Journal entries and Design checkpoints record progress |
| Coding | Queued, coding, verifying, verified or blocked | A synthetic receipt binds the candidate to its runtime and policy |
| Live application | Intent, completion, publication | A revocation before publication prevents release of a result |

## Transactions and replay

Submitting the same operation with the same identity and inputs reopens saved work. Changes to the selected inputs require a new submission. Design and Coding keep their delivery identities. Admission, execution and publication recheck the current policy and grant. [Execution](experiment-live-results.md) describes how revocation and interrupted work affect those checks.

## Storage and derived views

Original CSVs and context sources use server-generated private storage keys.
Reads verify content checksums.
Exploratory and analysis files use immutable manifests.
The sandbox spool is temporary transport, not the artifact repository.

The following are derived views:

- Dataset previews and row pagination.
- Context dependency projections and participant indexes.
- Frontend caches and form state.
- Inspector views of policy decisions and progress.
- Turn-bound artifact catalogues.

Derived views must preserve their input identity.
They cannot become independent scientific records.

## Migration ledger

The schema head is `ef0120261212`. Upgrading permanently deletes registered analysis runs, events, tasks, attempts and their private trigger functions. It removes their Procrastinate jobs and LangGraph threads with the `analysis:` prefix. The intermediate archive schema is dropped. Downgrade across this revision is unavailable.

Dataset versions, context revisions, Chat selections, saved replies and newer Analysis Runs remain intact. Citations in older replies can refer to deleted analyses. See the [upgrade instructions](operations.md#release-and-rollback) for files stored outside PostgreSQL.

| Revision | Added responsibility |
| --- | --- |
| `e710795a3a76` | Users, sessions, datasets, versions |
| `2b6e6c001001` | Immutable dataset-version protection |
| `c1791d5c399b` | Context sources, packs, revisions, and preparations |
| `5c0fb6c5cb1e` | Conversations, turns, and exploratory artifacts |
| `c410678d5e00` | Analysis runs, events, and applied chat context selections |
| `d83190ab4100` | Scientific checkpoint and approval protections |
| `f914c0a82000` | Durable tasks, attempt records, and shared budget counter |
| `ab2840d19000` | Bounded agent sessions, native tool receipts, immutable handoffs, and cumulative allowances |
| `7cf2b0193200` | New Analysis Run launch bindings and immutable Run events |
| `e4db79016200` | Design checkpoints, immutable policy revisions, and separate readiness revisions |
| `b3a1ef590200` | Durable synthetic Coding state, immutable candidates, and immutable verification receipts |
| `c4d2ae590400` | Private execution grants, Run revocations, trusted completions, and published result manifests |
| `6bf5c4a36920` | Ordered immutable implementation attempts for each accepted policy. Existing candidates enter as attempt one |
| `defc20261212` | Isolate historical analysis records and trigger functions in a separate schema |
| `ef0120261212` | Permanently delete registered analyses, their worker state and the intermediate schema |

The [Alembic revisions](../migrations/versions) define schema changes and their dependencies.
Do not reinterpret a saved snapshot as a different contract.
The runtime rejects incompatible contracts instead of silently resuming them.

Run migrations explicitly before compatible application code starts.
A destructive downgrade is not a routine rollback.
See [operations](operations.md#release-and-rollback) for the release procedure.
