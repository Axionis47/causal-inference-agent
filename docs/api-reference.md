# HTTP API reference

## Authority and access

FastAPI generates the public contract from Python types.
The saved schema is [web/openapi.json](../web/openapi.json).
Frontend types are generated in [schema.d.ts](../web/src/lib/api/schema.d.ts).
Do not edit either generated file to change backend behavior.

The inventory lists operation names and payload types.
Use OpenAPI for required properties, constraints, and response schemas.
The host development API also exposes `/docs` and `/openapi.json` on port 8008.
The container Caddy configuration proxies `/api`, not those documentation paths.

## Request conventions

All domain routes require a valid `causal_session` cookie.
Login, logout, and the database health check have their own access behavior.
The session cookie is HttpOnly and SameSite Strict.
The API resolves owner access for each domain record.
Another owner's record is not made available by knowing its UUID.

Mutations require `X-Causal-Client: web`.
If Origin is present, it must match a configured allowed origin.
Mutations also require a valid Content-Length.
Use the typed client or a conventional HTTP client that computes that header.

JSON requests use `application/json`.
Dataset and source uploads use `multipart/form-data`.
File downloads return bytes with a filename disposition.
The Analysis Run journal returns JSON. Progress subscriptions use `text/event-stream`.

| Rule | Contract |
| --- | --- |
| Submission replay | Reuse the same submission UUID for the same operation payload |
| Conflicting replay | A changed payload under the same identity conflicts |
| Context writes | Supply the expected parent revision |
| Chat sends | Supply the expected turn number |
| Start Analysis | Supply the server-issued applied-selection fingerprint and a submission UUID |
| Background response | HTTP 202 confirms submission, not scientific acceptance |

## Operations

Request type `none` means no request body.
Path and query parameters can still be required.
Multipart types are labeled explicitly.
Successful status codes do not replace the operation's returned lifecycle status.

<!-- api-inventory:start -->
| Method | Path | Request body | Success |
| --- | --- | --- | --- |
| `GET` | `/api/health` | `none` | 200 |
| `POST` | `/api/auth/login` | `LoginInput` | 200 |
| `GET` | `/api/auth/me` | `none` | 200 |
| `POST` | `/api/auth/logout` | `none` | 204 |
| `GET` | `/api/datasets` | `none` | 200 |
| `POST` | `/api/datasets` | `multipart form` | 201 |
| `GET` | `/api/datasets/{dataset_id}` | `none` | 200 |
| `GET` | `/api/datasets/{dataset_id}/preview` | `none` | 200 |
| `GET` | `/api/datasets/{dataset_id}/file` | `none` | 200 |
| `GET` | `/api/versions/{version_id}/context` | `none` | 200 |
| `GET` | `/api/versions/{version_id}/context/status` | `none` | 200 |
| `POST` | `/api/versions/{version_id}/context/sources` | `multipart form` | 201 |
| `GET` | `/api/versions/{version_id}/context/sources/{source_id}` | `none` | 200 |
| `GET` | `/api/versions/{version_id}/context/sources/{source_id}/file` | `none` | 200 |
| `POST` | `/api/versions/{version_id}/context/preparations` | `PrepareInput` | 202 |
| `GET` | `/api/versions/{version_id}/context/preparations/{preparation_id}` | `none` | 200 |
| `POST` | `/api/versions/{version_id}/context/preparations/{preparation_id}/retry` | `none` | 202 |
| `GET` | `/api/versions/{version_id}/context/revisions/{revision_id}` | `none` | 200 |
| `POST` | `/api/versions/{version_id}/context/revisions` | `SaveInput` | 201 |
| `GET` | `/api/versions/{version_id}/context/revisions/{revision_id}/read` | `none` | 200 |
| `GET` | `/api/versions/{version_id}/conversations` | `none` | 200 |
| `POST` | `/api/versions/{version_id}/conversations` | `CreateConversation` | 201 |
| `GET` | `/api/conversations/{conversation_id}` | `none` | 200 |
| `POST` | `/api/conversations/{conversation_id}/questions` | `SaveQuestion` | 200 |
| `POST` | `/api/conversations/{conversation_id}/turns` | `SendTurn` | 202 |
| `GET` | `/api/conversations/{conversation_id}/turns/{turn_id}/progress` | `none` | 200 |
| `POST` | `/api/conversations/{conversation_id}/turns/{turn_id}/retry` | `none` | 202 |
| `POST` | `/api/conversations/{conversation_id}/turns/{turn_id}/apply-context` | `none` | 200 |
| `GET` | `/api/conversations/{conversation_id}/artifacts/{artifact_id}/files/{filename}` | `none` | 200 |
| `GET` | `/api/analysis-runs` | `none` | 200 |
| `POST` | `/api/analysis-runs` | `StartInput` | 201 |
| `GET` | `/api/analysis-runs/{run_id}` | `none` | 200 |
| `GET` | `/api/analysis-runs/{run_id}/progress` | `none` | 200 |
| `GET` | `/api/analysis-runs/{run_id}/events` | `none` | 200 |
| `GET` | `/api/analysis-runs/{run_id}/evidence` | `none` | 200 |
| `GET` | `/api/analysis-runs/{run_id}/design` | `none` | 200 |
| `GET` | `/api/analysis-runs/{run_id}/design/policies/{revision}` | `none` | 200 |
| `GET` | `/api/analysis-runs/{run_id}/coding` | `none` | 200 |
| `GET` | `/api/analysis-runs/{run_id}/execution` | `none` | 200 |
| `POST` | `/api/analysis-runs/{run_id}/execution/revoke` | `none` | 200 |
| `GET` | `/api/conversations/{conversation_id}/analysis-results` | `none` | 200 |
| `GET` | `/api/conversations/{conversation_id}/analysis-runs/{run_id}/artifacts/{artifact_id}/{version}` | `none` | 200 |

<!-- api-inventory:end -->

## Important payloads

| Type | Required purpose |
| --- | --- |
| `CreateConversation` | Submission identity, title, optional exact context revision |
| `SendTurn` | Submission identity, expected turn, text, mode, `artifact_ids` for explorations and `analysis_ids` for published runs. Four distinct attachments total, empty by default. |
| `PrepareInput` | Selected context sources and expected base revision |
| `SaveInput` | Submission identity, expected revision, edits, optional brief |
| `StartInput` | Conversation identity, submission identity, and expected applied-selection fingerprint |

SaveQuestion accepts `submission_id`, `expected_context_revision_id`, `expected_question_id` (null before the first separate question) and `question`. It returns the conversation with its new `question_id`. Replaying the same submission has no additional effect. Conflicting selections or changed submission bodies return 409. Start Analysis takes only the saved selection fingerprint and request identities.

## Query and read behavior

`GET /api/analysis-runs?conversation_id=…` returns a nullable `selection` for the next run. Its `context_revision_id` identifies the applied Context Pack. When `live_execution` is true, starting the run authorizes execution on the selected data after verification. The fingerprint covers the question ID, question selection, dataset, context revision and execution scope. A change to any of these requires a fresh preview before a new launch.

[Start Analysis and frozen evidence](analysis-run-evidence.md) describes the Run-scoped inventory, exact evidence, and journal available under `/api/analysis-runs`.

[Experiment Policy handoff](experiment-design-handoff.md) describes the Design status, exact saved policy revision, and historical reads under the same owner-scoped Run. The internal Coding read supplies the current accepted policy and fixed library pins. The public Coding view returns the current progress state, policy identity when sealed, and any saved typed candidate, independent synthetic receipt, or blocker for that revision.

[Trusted execution and verified Chat results](experiment-live-results.md) describes the opted-in execution view and exact-version read. Chat's `analysis-results` list applies a literal, case-insensitive `search` of up to 200 characters against saved questions before applying `offset`. It returns up to 20 locators with publication times, newest first. An exact artifact read requires `kind=verified-experiment-result` and the published Run, artifact, and version within their original owned conversation.

Dataset listing supports search and pagination.
Page numbers start at one.
Page size is at most 100.
The default list size is 20; the default preview size is 25.

Context keyed reads accept repeated `key` query parameters.
They bind the exact version and revision in the path.
An omitted key list reads the full context projection.
Dependency expansion is defined by the [Context contract](context-slice.md#exact-retrieval).

## Progress subscriptions

Open either progress URL with a same-origin `EventSource`. The first message contains the latest committed snapshot. Each subsequent message contains a changed snapshot. The server checks once per second with a fresh database session and revalidates access. A reconnect begins at the current state. Brief intermediate steps can fall between checks.

- `TurnProgress` reports the active turn's status and stage. Read the saved conversation for a completed reply or failure.
- `RunProgress` reports the Design phase, column coverage, Coding attempt, execution state and blockers. Its `trajectory` lists saved stage changes in ascending sequence order, including on reconnect. Each entry holds the first `sequence`, `stage` and `created_at` of a consecutive group. Returning to a stage after a different one creates another entry. The separate `events` list contains up to three recent events, newest first. Use the journal for complete event history.

On `terminal: true`, close the browser subscription. Closing a tab or losing a connection leaves worker delivery intact. The stream carries public workflow status only. Model reasoning and partial answers are excluded.

## Journal and artifact access

The events endpoint returns up to 32 ordered records after the supplied sequence. Use the last displayed sequence as `after` for the next page. The run detail provides the original selection, while Design, Coding and execution return current stage information. Chat loads published results by exact version in the original conversation. See [publication and reopen](experiment-live-results.md#publication-and-reopen).

## Errors

Errors normally return a JSON object with a `detail` field.
Validation errors use a concise application message.
Do not parse message prose as a stable error-code enum.

| HTTP status | Meaning |
| --- | --- |
| 400 | Invalid request detail, including an invalid event cursor |
| 401 | Missing, expired, or invalid authentication |
| 403 | Disallowed mutation header or Origin |
| 404 | Missing record or record outside the owner's scope |
| 409 | Stale state, incompatible contract, conflicting replay, or forbidden lifecycle action |
| 411 | Missing or invalid Content-Length for a mutation |
| 413 | Request exceeds its operation limit |
| 422 | Invalid submitted values, schema, or domain input |
| 503 | Database or file persistence is unavailable |

An HTTP error and a saved background-operation failure are different records.
Inspect the returned operation status after an accepted background request.
A provider failure can occur after the API returns a saved launch identity.

## Contract changes

1. Change the owning Python contract and operation together.
2. Add or update relevant contract checks.
3. Regenerate the saved OpenAPI schema.
4. Regenerate frontend types.
5. Update consumers and this operation inventory.

```sh
uv run python -m backend.cli openapi
pnpm --dir web api:types
```

The [verification guide](verification.md) owns commands for broader validation.
