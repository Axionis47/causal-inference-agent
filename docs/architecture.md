# Architecture and component ownership

## Scope

This document describes the current implementation.
It separates runtime components, domain ownership, and code dependencies.
The [engineering decisions](engineering-decisions.md) explain the rationale with a column example and the chat loop.
The [component contracts](component-contracts.md) define handoffs between components.
The [data model](data-model.md) defines durable records.

## Analysis Runs

The **Analysis** tab reads the run list from `/api/analysis-runs`. Start Analysis binds the
applied question, dataset version, and Context Pack to the Run. Design seals a
reviewed scientific policy. Coding reopens its exact digest and generates Python
against the pinned libraries. Independent synthetic checks run in the enforcing
sandbox before an authorized Run can apply the verified program to its approved
projection. The published result remains available to Chat by Run and artifact
identity.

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

The [HTTP assembly](../backend/integration/http.py) supplies adapters to feature routers. [Worker registrations](../backend/integration/worker.py) bind queue names to application operations. Authentication and ownership checks remain server-side.

## Dataset ports and adapters

FastAPI translates the browser's dataset requests into use cases in `backend/datasets/application.py`.
Those use cases coordinate CSV inspection, identity, immutable source publication, and persistence through
repository and source store ports. Integration supplies the PostgreSQL adapter and private file store.

Intake and preview share the strict UTF-8 CSV reader. Intake validates the complete file and stores its
original bytes. Preview and download resolve the initial version and its private source key in one
owner-scoped lookup, then verify the original bytes against the saved checksum.
The permanent header link opens the Dataset library on desktop and mobile. The library owns search and
paging through the URL and enables Next from the API's next-page flag. Preview renders a native table and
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
Apply stages a Context revision and a Chat selection in one transaction. Analysis launch reads through [ConversationScopeReader](../backend/chat/ports.py) under the same conversation lock until its run and delivery are committed.

[ChatTurnProcessor](../backend/chat/worker.py) owns trace and checkpoint setup.
The three [graph nodes](../backend/chat/graph.py) call the [Chat workflow](../backend/chat/workflow.py) with detached turn state and model, runner, and verified file interfaces.
The journal persists consumed calls and receipts. The existing LangGraph thread stores node progress separately.
See [Chat connections](component-contracts.md#chat-connections) for callers and transaction ownership.

## Analysis module boundaries

| Owner | Responsibility |
| --- | --- |
| [Launch application](../backend/analysis_run/application.py) | Verify the selection under lock, bind inputs and recover an identical submission |
| [Evidence](../backend/analysis_run/evidence.py) | Page exact frozen records and preserve content hashes |
| [Design](../backend/analysis_run/design.py) and [policy](../backend/analysis_run/policy.py) | Record design decisions, assess objections and validate the scientific contract |
| [Handoffs](../backend/analysis_run/handoffs.py) | Reopen the precise policy revision and check supporting evidence |
| [Coding](../backend/integration/experiment_coding.py) | Author and independently verify a candidate against synthetic inputs |
| [Live execution](../backend/integration/experiment_live.py) | Authorize the exact candidate, check revocation, record completion and publish one versioned artifact |
| [Discussion](../backend/integration/experiment_discussion.py) | Supply the verified results bound to a conversation at message submission |

## Frontend boundaries

[The router](../web/src/app/router.tsx) loads Chat and Analysis Runs independently. [Workspace navigation](../web/src/app/workspace-navigation.tsx) carries the selected conversation. TanStack Query owns server views. URLs identify saved runs, inspector sections and exact result versions. Forms own pending edits.

The [Analysis workspace](../web/src/features/analysis-run/workspace.tsx) displays the current selection above the saved run. Each inspector read uses the saved run ID. A Chat citation opens that inspector. The [verified results view](../web/src/features/chat/verified-results.tsx) retrieves the exact published artifact within Chat.

Run [dependency checks](../scripts/check_dependencies.py) and [frontend checks](../web/scripts/check-boundaries.mjs) when changing ownership. Update the [API reference](api-reference.md) and generated types when changing public contracts.
