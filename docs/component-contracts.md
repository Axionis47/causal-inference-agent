# Component handoff contracts

Each boundary has a single owner for the durable write. See [the data model](data-model.md) for identities and [the API](api-reference.md) for public representations.

## H01: Frontend to API

**Sender:** React feature components through `web/src/lib/api/client.ts`.
**Receiver:** Authenticated FastAPI routes.

The request uses generated OpenAPI types.
Mutations require `X-Causal-Client: web` and an acceptable Origin when Origin is present.
The API resolves the session and owner.
Client-supplied record identities do not establish ownership.

The owning backend service validates the operation.
The response returns a saved view, an accepted background-operation identity, or an explicit error.
The frontend refreshes its derived state from the API.
It cannot set execution scope, scientific acceptance or verification hashes on the server.

Source: [HTTP boundary](../backend/main.py), [API client](../web/src/lib/api/client.ts).
See [API conventions](api-reference.md#request-conventions).

## H02: Intake to storage and database

**Sender:** Dataset upload use case.
**Receiver:** CSV validator, private file store, and PostgreSQL.

The input contains title, filename, bytes, owner, and submission ID.
The validator checks encoding, headers, row shape, and configured limits.
Storage publishes original bytes under a server-generated key.
PostgreSQL returns the saved metadata as part of the insert. The use case commits the dataset and
initial version together before returning that metadata.

For a request within the byte limit, a matching repeated submission returns the saved identity
without reapplying current CSV row or column rules.
A changed payload under the same submission ID conflicts.
A crash before metadata commit can leave an unreferenced file.
The same submission can reuse that immutable file.
Automatic orphan deletion is not implemented.

Sources are the [dataset use cases](../backend/datasets/application.py),
[PostgreSQL adapter](../backend/datasets/postgres.py), and [private file store](../backend/storage.py).

### Dataset read connections

The [dataset port](../backend/datasets/ports.py) returns detached version metadata.
Use `find_owned_version` for a user request. Use `find_bound_version` for a version
already obtained through authorization or a saved operation. `read_bound_csv` checks the exact version
and expected checksum before returning verified original bytes. Keep storage keys within Datasets.
A lock requested through the owned lookup belongs to the caller's transaction.

The catalog reads one extra matching row to set `has_next` in the same database query as the page.
An empty page past the end returns `has_next: false`.
Each preview checks ownership. The first preview verifies the source checksum and indexes CSV record boundaries, including quoted newlines. The API process retains at most four indexes and their decoded source text. Later pages read only the requested records. A file identity, size or timestamp change forces a fresh checksum and index. Downloads and workflow reads still verify the original bytes directly.

| Caller | Connection | Where to extend |
| --- | --- | --- |
| Dataset library | FastAPI routes invoke upload, list, open, preview, and download | [Routes](../backend/datasets/routes.py), [browser feature](../web/src/features/datasets) |
| Context | Resolve an owned version at entry and pass its metadata to the Context application | [Routes](../backend/context/routes.py), [application](../backend/context/application.py) |
| Chat | Verify ownership through the conversation's version. Conversation creation takes the version lock. Exploration reads the saved version's CSV | [Application](../backend/chat/application.py), [workflow](../backend/chat/workflow.py) |
| Analysis | Resolve the saved version and checksum. Project only policy-bound fields for execution. | [Launch](../backend/integration/analysis_run.py), [projection](../backend/analysis_run/program_inputs.py) |
| Integration | Bind the dataset adapter to the active session for HTTP, workers, and analysis event replay | [Dataset wiring](../backend/integration/datasets.py), [HTTP assembly](../backend/integration/http.py), [worker assembly](../backend/integration/worker.py) |

## H03: API to queue and worker

**Sender:** Context, chat, or analysis service.
**Receiver:** Procrastinate and the capability's job handler.

The service stores frozen inputs and enqueues the operation in one database transaction.
The HTTP response does not wait for model completion.
The worker claims the saved operation and validates its compatibility.
It reserves attempts before external calls.

Duplicate delivery reuses saved work under the capability's ownership controls.
Interrupted or uncertain calls remain charged.
LangGraph stores Chat progress separately from domain records. Design uses a versioned checkpoint in PostgreSQL.
Context preparation uses its own bounded persisted steps.

Sources are the [queue setup](../backend/jobs.py), [worker entry point](../backend/worker.py), [worker registrations](../backend/integration/worker.py), and [Context delivery adapter](../backend/context/delivery.py).

## H04: Preparation to context publication

**Sender:** Context preparation worker.
**Receiver:** Context revision store.

The proposal binds selected source bytes and the expected parent revision.
Validation checks statement structure, references, source quotes, and participants.
The worker can publish a draft only if the parent remains current.

A stale result cannot overwrite newer user edits.
The proposal and failure remain processing evidence.
A published draft does not become reviewed context automatically.

The worker persists each call reservation before dispatch and commits publication with preparation success.
Retry resumes completed steps within the same budget.
A failed delivery changes the operation only if its job ID still matches.

Sources are the [preparation workflow](../backend/context/preparation.py) and [PostgreSQL adapter](../backend/context/postgres.py).

## H05: Chat proposal to applied context

**Sender:** The user's Apply changes action on a completed context-mode turn.
**Receiver:** `ChatApplication.apply` calls `ChatContext.stage_chat_application`.

The input identifies the conversation and proposal turn.
Chat locks the conversation and checks turn ownership, successful completion, context mode, and the bound base revision.
It rejects a stale proposal or an active competing turn.

The operation resolves proposal-local edit references.
A question alone reuses the selected pack. Factual edits, the resolved question and the Chat selection commit in one transaction. Direct question edits use the same conversation lock and compare the expected pack and previous question ID.
A repeated Apply returns the same selected revision.
Earlier turns and analysis inputs remain unchanged.

Source: [Chat application](../backend/chat/application.py), [Chat PostgreSQL adapter](../backend/chat/postgres.py).

## Analysis launch

### Context connections

The [launch transaction](../backend/integration/analysis_run.py) resolves the exact context revision and dataset through their owning modules. The [application](../backend/analysis_run/application.py) verifies the submitted selection fingerprint under the conversation lock. A changed selection returns a conflict. An identical submission returns the existing binding.

### Chat connections

The conversation supplies the version, applied revision and exact question under the same lock used by Apply. The browser receives a saved run identity. The worker reads the pinned records even if the conversation later changes.

## Design, Coding and execution

[Design](experiment-design-handoff.md) writes a reviewed policy revision and digest. Coding reopens that revision, generates a candidate and checks it against independent synthetic cases. The [execution grant](experiment-live-results.md) requires the matching policy, candidate, verification receipt, runtime and live launch scope. The sandbox acknowledges a gated request before the worker releases it. A completion and a published result are separate records.

## Saved analysis to Chat

[The discussion reader](../backend/integration/experiment_discussion.py) captures only the published results the user attached from this conversation. The policy digest and result checksum must still match when a worker reopens a result. Chat validates cited references against that selection and checks publication authority again before saving the reply.
