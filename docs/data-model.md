# Data model and migration ledger

[SQLAlchemy models](../backend/models.py) define the application tables. PostgreSQL also holds Procrastinate jobs and LangGraph checkpoints in separate, library-managed tables. Private storage holds source files, generated code, receipts and artifacts. The sandbox queue is temporary.

## What stays fixed

- **Dataset.** A version identifies the original CSV. Column IDs use the version and position. Headers remain display metadata. Access follows the dataset owner.
- **Context.** Saving a pack creates an immutable revision. Context writes the revision, source membership and current pointer together. Earlier citations still resolve against their original sources.
- **Chat.** Applying a question writes a question revision. Factual changes create a new context revision and a matching selection in the same transaction. Each turn keeps the selection and explicit attachments from submission.
- **Analysis.** Launch and edits share a conversation lock. Launch binds the dataset version, applied context, question and column inventory. Older runs without a question ID read their original embedded brief. A retry reuses the saved inputs and spent budget.
- **Results.** Verification binds an implementation to its policy and runtime. The worker rechecks authority before publication. A revoked run cannot publish. Chat reads the saved manifest and verifies checksums.

## Record ownership

| Table | Domain owner | Identity and lifecycle |
| --- | --- | --- |
| `users` | Account | Stable UUID and normalized email. Password updates retain ownership |
| `auth_sessions` | Account | Hash of a random token. Expires or is deleted on logout |
| `datasets` | Dataset | Stable owner-scoped identity. Unique owner/submission pair |
| `dataset_versions` | Dataset | Immutable source metadata. Unique dataset/version number |
| `source_materials` | Context | Immutable text or note bytes and metadata. Version-owned |
| `context_packs` | Context | One pack per dataset version. Mutable current-revision pointer |
| `context_revisions` | Context | Immutable content, parent, source membership, review state, and author |
| `context_revision_sources` | Context | Immutable revision/source membership with matching version |
| `context_preparations` | Context workflow | Frozen inputs. Bounded calls. Append-only processing evidence |
| `conversations` | Chat | Immutable initial dataset/context binding and title |
| `chat_turns` | Chat workflow | Ordered immutable request. Processing state. Immutable completed reply |
| `chat_artifacts` | Chat | Immutable output manifest published with a completed reply |
| `chat_context_selections` | Chat | Append-only selection created by an applied context proposal |
| `chat_questions` | Chat | Immutable UUID, unique conversation and revision number, pack revision, selected question and request hash. Chat serializes writes under the conversation lock |
| `experiment_runs` | Analysis Run | Immutable launch binding. Unique owner, conversation, and submission |
| `experiment_events` | Analysis Run | Immutable ordered event within a Run. The launch event commits with the Run |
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

## Migration ledger

The [Alembic revisions](../migrations/versions/) are authoritative. Run `uv run alembic heads` to check the current head. Apply migrations explicitly with the API, worker and sandbox stopped. Back up PostgreSQL and the private file store together first.

**Existing installations only.** Revision `ef0120261212` permanently removes the retired registered analyses, their jobs and checkpoints. It preserves datasets, context revisions, saved replies and the newer Analysis Runs. Older citations can point to removed analyses. Downgrade cannot recover them. Alembic leaves files under `analyses/<run-id>/` untouched. Keep shared uploads, context sources, Chat artifacts and the current program store separate from any cleanup.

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
| `fa1320261213` | Add immutable Chat questions and a nullable Run reference. Downgrade refuses to discard saved questions |
