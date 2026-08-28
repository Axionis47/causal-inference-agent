# Architecture and component ownership

## Scope

This document describes the current implementation.
It separates runtime components, domain ownership, and code dependencies.
The [engineering decisions](engineering-decisions.md) explain the rationale with a column example and the chat loop.
The [component contracts](component-contracts.md) define handoffs between components.
The [data model](data-model.md) defines durable records.

## Analysis Runs

The [launch control in Chat](../web/src/features/chat/analysis.tsx) reads the applied selection from `/api/analysis-runs`. The **Analysis** tab lists saved runs and opens their inspectors.
Both views share [run queries and identity checks](../web/src/features/analysis-run/runs.ts). They verify the dataset, version and any selected conversation before displaying a run. Starting a run or applying a revision refreshes the run list for that conversation.

Chat versions the question independently of the Context Pack. Start Analysis binds both revisions and the dataset version to the Run. Before the freeze, Coding reviews the scientific draft for missing implementation choices. Design can address one consolidated set of gaps and repeat scientific review. Coding then reopens the sealed policy by digest and generates Python
against the pinned libraries. Independent synthetic checks run in the enforcing
sandbox before an authorized Run can apply the verified program to its approved
projection. Required failures withhold the full answer unless the frozen policy explicitly isolates the affected results. Chat reopens the released measurements and any withholding reasons by Run and artifact identity.

The Experiment Analysis domain lives in `backend/analysis_run`. Integration
connects it to Dataset and Context read ports, durable Design and Coding
deliveries, and the sandbox. Chat resolves published artifacts by exact run, artifact and version.

[Policy and Coding contracts](experiment-design-handoff.md) · [Trusted execution](experiment-live-results.md)

## Runtime structure

```mermaid
flowchart LR
    Browser[React frontend] --> Web[Caddy]
    Web --> API[FastAPI]
    API --> Domain[(PostgreSQL domain records)]
    API --> Files[Private file store]
    API --> Jobs[(Procrastinate queue)]
    Jobs --> Worker[Python worker]
    Worker --> Domain
    Worker --> Position[(LangGraph checkpoints)]
    Worker --> Files
    Worker --> Model[Vertex AI]
    Worker --> Trace[LangSmith]
    Worker --> Spool[Private execution spool]
    Spool --> Runner[Sandbox runner]
```

The arrows show runtime interaction.
They do not represent Python import direction.

The API accepts requests and reads saved state.
Long model workflows run in the worker.
Browser disconnection does not cancel a queued job.
Context preparation uses a bounded worker loop without LangGraph.
Chat uses LangGraph with PostgreSQL checkpoints. Design persists progress in its own versioned record.

## Component ownership

The [HTTP assembly](../backend/integration/http.py) supplies adapters to feature routers. [FastAPI](../backend/main.py) maps domain errors to HTTP responses. Authentication and ownership checks run on the server.

[Worker registrations](../backend/integration/worker.py) bind queue names to application operations. [Job delivery](../backend/jobs.py) uses the caller's database transaction so a rollback removes both the job and its pending work. Chat and Context workers hold an [advisory lock](../backend/db.py) across checkpoint commits to prevent concurrent deliveries of the same operation.

## Dataset ports and adapters

FastAPI translates the browser's dataset requests into use cases in `backend/datasets/application.py`.
Those use cases coordinate CSV inspection, identity, immutable source publication, and persistence through
repository and source store ports. Integration supplies the PostgreSQL adapter and private file store.

Intake and preview share the strict UTF-8 CSV reader. Intake validates the complete file and stores its
original bytes. Preview and download resolve the initial version and its private source key in one
owner-scoped lookup, then verify the original bytes against the saved checksum.
The header links to the Dataset library and shows the selected dataset across workspace tabs.
The library, breadcrumb and page headings derive the same display name from the saved title,
falling back to the filename or save time for opaque names. Routing still uses dataset and version IDs.
The library owns search and paging through the URL and enables Next from the API's next-page flag.
Preview renders a native table and
shares paging buttons with the library.

Context, Chat, and Analysis consume the typed dataset port. Integration binds it to the request or worker
session. The callers receive version values and verified bytes. The PostgreSQL adapter owns queries against
dataset records, including locks taken on behalf of a caller's transaction.
See [dataset intake and read connections](component-contracts.md#h02-intake-to-storage-and-database)
for the API, worker, and downstream entry points.

## Context ports and adapters

The [Context application](../backend/context/application.py) stages source, review, and preparation writes on the caller's transaction.
[PostgresContext](../backend/context/postgres.py) owns the Context tables and version locks.
The file store verifies original bytes and the queue adapter defers preparation on the same connection as the database write.
The [preparation worker](../backend/context/preparation.py) saves model reservations and completed steps before continuing.
[Integration](../backend/integration/context.py) binds the adapters to each request or worker session.

Chat consumes `ChatContext` for exact revision reads, proposal validation, and staging an applied revision.
It commits the result with its own conversation selection.
Analysis opens the exact saved revision through the [launch transaction](../backend/integration/analysis_run.py). The evidence reader stays bound to that revision.
See [Context connections](component-contracts.md#context-connections) for the callers and entry points.

## Chat ports and adapters

[ChatApplication](../backend/chat/application.py) owns the authenticated conversation operations.
[PostgresChat](../backend/chat/postgres.py) implements the repository and worker journal. It owns record mapping, conversation locks, and the worker's per-turn advisory lock.
[Chat integration](../backend/integration/chat.py) binds the repository, Datasets and Context ports, the Analysis discussion reader, and delivery and artifact adapters to the caller's session.
Apply stages a Context revision and a Chat selection in one transaction.
[ConversationAccess](../backend/chat/application.py) shares Chat's ownership check with Analysis through [ConversationScopeReader](../backend/chat/ports.py). It returns the conversation, dataset version and selected revision together.
Start takes the conversation lock before looking up the submission. A new submission checks the preview fingerprint under that lock. A retry can wait for an active Apply, then reopens its original binding even if the selection changed.

[ChatTurnProcessor](../backend/chat/worker.py) owns trace and checkpoint setup.
The three [graph nodes](../backend/chat/graph.py) call the [Chat workflow](../backend/chat/workflow.py) with detached turn state and model, runner, and verified file interfaces.
The journal persists consumed calls and receipts. The existing LangGraph thread stores node progress separately.
See [Chat connections](component-contracts.md#chat-connections) for callers and transaction ownership.

## Analysis module boundaries

| Owner | Responsibility |
| --- | --- |
| [Launch application](../backend/analysis_run/application.py) | Verify the selection under lock, bind inputs and recover an identical submission |
| [Evidence](../backend/analysis_run/evidence.py) | Page frozen records from the snapshot verified for this Design delivery and check source hashes |
| [Design](../backend/analysis_run/design.py) | Record decisions, assess objections and submit a policy for validation |
| [Policy](../backend/analysis_run/policy.py) | Define the scientific contract, field formats and canonical digest |
| [Handoffs](../backend/analysis_run/handoffs.py) | Reopen the precise policy revision and check supporting evidence |
| [Coding](../backend/integration/experiment_coding.py) | Coordinate implementation, independent verification and repairs |
| [Candidate verification](../backend/integration/experiment_program_candidate.py) | Bind source and driver to a plan and compare the implementation with an independent calculation on synthetic inputs |
| [Live execution](../backend/integration/experiment_live.py) | Authorize the exact candidate, check revocation, record completion and publish one versioned artifact |
| [Discussion](../backend/integration/experiment_discussion.py) | Supply the verified results bound to a conversation at message submission |

[Binding checks](../backend/analysis_run/policy_bindings.py) resolve references to frozen records, row identities and time windows. [Structural validation](../backend/analysis_run/policy_validation.py) checks how steps, inputs and outputs fit together. [Scientific checks](../backend/analysis_run/policy_support.py) cover causal support, estimation and reporting.

Design and Coding share a [typed model interface](../backend/analysis_run/model.py). The [worker](../backend/integration/worker.py) supplies the provider when it starts a Coding job. [Coding](../backend/analysis_run/coding_author.py) combines [instructions](../backend/analysis_run/coding_instructions.py) with [inputs built from the handoff](../backend/analysis_run/coding_inputs.py). Neither the implementation request nor the independent reference request contains study rows. The [verification runtime](../backend/integration/experiment_program_runtime.py) runs synthetic checks. Access to study rows requires [separate execution authority](experiment-live-results.md#execution-authority).

## Frontend boundaries

[The router](../web/src/app/router.tsx) loads Chat and Analysis Runs independently. [Workspace navigation](../web/src/app/workspace-navigation.tsx) carries the selected conversation. TanStack Query owns server views. URLs identify saved runs, inspector sections and exact result versions. Forms own pending edits.

The [Chat workspace](../web/src/features/chat/workspace.tsx) shows the [conversation list and creation form](../web/src/features/chat/conversations.tsx) when the URL has no conversation. A saved conversation mounts the [transcript](../web/src/features/chat/transcript.tsx) and [composer](../web/src/features/chat/composer.tsx) together. The side panels can change without remounting either one. The transcript matches each exploratory artifact to its originating turn.

The [artifact library](../web/src/features/chat/artifact-library.tsx) searches explorations in the bounded transcript and requests matching verified results by saved question. The composer owns the attachment selection. The worker reads conversation text separately from the selected evidence, so ordinary messages do not open any artifacts.

The [side panel](../web/src/components/inspection-layout.tsx) defers the [Context Pack inspector](../web/src/features/context/pack-inspector.tsx) read until the panel opens in Chat. It keeps run progress mounted while the user inspects context. Chat reads the conversation's applied revision. [Analysis](../web/src/features/analysis-run/workspace.tsx) reads the selected run's frozen revision. The [verified results view](../web/src/features/chat/verified-results.tsx) retrieves the exact published artifact within Chat.

Saving Context or applying a Chat proposal refreshes the [current workspace for that dataset version](../web/src/lib/api/client.ts). Frozen revisions keep their own cache entries. When a run publishes a result, the browser refreshes [all cached result pages for that conversation](../web/src/features/analysis-run/runs.ts) and leaves other conversations alone.

The [browser subscription](../web/src/lib/api/progress.ts) listens for [committed progress](api-reference.md#progress-subscriptions). [Run progress](../web/src/features/analysis-run/progress.tsx) groups saved transitions into Design, Coding and execution timelines and refreshes inspector documents at stage transitions. The [server stream](../backend/progress.py) checks ownership on each read and releases its database session between reads. The worker keeps running independently.

Run [dependency checks](../scripts/check_dependencies.py) and [frontend checks](../web/scripts/check-boundaries.mjs) when changing ownership. Update the [API reference](api-reference.md) and generated types when changing public contracts.
