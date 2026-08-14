# Chat and exploration contract

## Ownership

Chat owns conversations, ordered turns, replies, context proposals, and exploratory artifact manifests.
It reads applied context through the Context component.
It reads saved analyses through the Analysis artifact boundary.
It cannot alter the frozen scientific records of an existing run.

The [application](../backend/chat/application.py) implements the seven HTTP operations through its repository and verified file adapter.
The [PostgreSQL adapter](../backend/chat/postgres.py) owns the four Chat tables, conversation locks, and the per-turn advisory lock.
Analysis listing and launch receive authorized dataset and Context bindings through [ConversationScopeReader](../backend/chat/ports.py).
Integration binds the reader to the Analysis request transaction.
See the [public API contracts](../backend/chat/contracts.py) and [Chat connections](component-contracts.md#chat-connections).
User procedures are in the [user guide](user-guide.md#discuss-and-explore).

## Turn inputs

A conversation binds an exact dataset version and an optional initial context revision.
Creation and list responses show the initial revision. Reopening a conversation shows the applied selection.
An applied context selection can change the revision used by future turns. Existing turns retain their original inputs.
Historical turns without a saved mode open as `chat`. A missing Context binding uses the initial conversation revision for reopening and worker execution. An explicitly null binding stays null.

Each send request includes a submission ID, expected turn number, text, mode, and selected artifact IDs.
A matching submission is checked before the expected turn number and returns the original turn.
New submissions check turn order, the one-active-turn rule, the transcript cap, and artifact ownership under the conversation lock.
The frozen inputs and queue delivery are committed together.

| Mode | Permitted behavior | Saved context change |
| --- | --- | --- |
| `chat` | Discussion and explicitly requested exploration | None |
| `context` | Discussion and proposed keyed edits or an applied question | Only through Apply changes |

A successful reply is not permission to apply its proposal automatically.
Apply checks the turn's saved base and the current Context head before it commits a revision and selection together. Repeated Apply returns the saved selection. An applied question refers to reviewed facts in that exact revision.
See [H05](component-contracts.md#h05-chat-proposal-to-applied-context).

## Workflow and recovery

Procrastinate delivers `chat.respond` on the `chat` queue with the turn ID and its delivery lock.
[The worker](../backend/chat/worker.py) opens the LangGraph thread `chat:{turn_id}` and the turn's saved trace ID.
PostgreSQL stores node progress and the journal separately. The [workflow](../backend/chat/workflow.py) runs `interpret`, `visualize`, and `respond` against detached records.

The graph interprets the current request from a compact saved-analysis catalogue.
It selects exact published run identities, then supplies only those frozen records to reply generation.
Selected analyses and exploratory artifacts have separate identity namespaces.
It starts exploration only for an explicit computational request.
It then composes, validates, and publishes the reply.
Model calls are reserved before dispatch. The journal reuses saved model and tool receipts after interruption.
If the runner saved an output before Chat recorded it, retry recovers that output using the original execution ID.
The Chat file adapter verifies checksums for workflow input and downloads. Private storage keys stay inside the adapters.

Retry requires the latest turn, remaining calls, and a retryable failure.
The retry delivery and its job ID commit together. Recovery marks a delivery failed only if its job ID still matches.
A completed reply and its exploratory artifact manifest publish atomically. A rolled-back publication preserves earlier receipts and spent calls.

## Exploration boundary

Exploration is an open-ended Python workflow for descriptive analysis and visualization.
Its inputs include the dataset, pinned context, and authorized selected artifacts.
It does not authorize a causal estimate or change source bytes.

The model can inspect inputs, submit code, inspect outputs, and submit a final product.
Python runs only through the separate sandbox runner.
The model must inspect generated figure pixels before it publishes that figure.
A prose correction can reuse a successful figure.

The runner cannot access application credentials, private source storage, or Docker controls.
Its restrictions are described in [security](security.md#generated-code-boundary).

## Limits

| Scope | Limit |
| --- | --- |
| Conversation | 60 turns |
| Conversation transcript | 240,000 characters |
| User message | 8,000 characters |
| Explicitly selected prior exploratory artifacts | Four per turn |
| Selected analysis results | Four per interpretation |
| Model calls | 24 per turn |
| Script executions | Eight per exploration |
| Input/output inspections | 16 per exploration |
| Final exploration submissions | Three |
| Script execution time | 60 seconds |
| Reply correction | One shared correction for schema, citation, and numerical failures |

A failed script consumes its allowance.
An interrupted model call does not restore budget.
The conversation limit causes an explicit stop, not silent transcript truncation.

## Evidence and replies

Context citations must resolve against the turn's pinned revision.
Analysis references must belong to the turn's authorized catalogue.
Every digit-written numerical claim needs a source key and value.
Each short numerical handle names one source value, including literals in a prespecified question.
The renderer resolves supported numeric placeholders, then validation checks the exact source and permitted rounding.
Worded quantities do not create numerical handles. A source containing several literals yields separate handles.

Computed facts, supplied context, and user statements retain separate basis metadata.
A number parsed from code can explain a code constant.
It cannot establish an observed numerical result.
A failed narrative gate does not erase an already validated computation.

A second invalid reply remains unpublished.
These checks do not verify every nonnumeric statement or prove scientific validity.

## Saved analysis artifacts

At submission the [discussion reader](../backend/integration/experiment_discussion.py) binds published results to this conversation. It rechecks the policy digest, artifact identity and checksum when assembling evidence. A later result cannot enter an earlier turn. A run without a published result supplies no estimate.

The reply selects references from the supplied result catalogue. A supporting link opens the saved Run Inspector. Analysis files cannot be selected as exploration inputs. Chat's own saved files remain available for descriptive follow-up work.

See [the discussion contract](component-contracts.md#saved-analysis-to-chat).

## Frontend behavior

The frontend polls persisted turn status and displays complete replies.
Token streaming is deferred.
The URL owns the selected conversation.
The composer owns unsent text and mode.
Local state owns selected follow-up artifacts.

Enter sends a message.
Shift+Enter inserts a newline.
Input-method composition does not submit.
Failed saves retain the relevant form state where supported.
Saved conversations and artifacts reopen from the backend.

## Scope

Chat uses durable turns, immutable artifact manifests, explicit input bindings, and isolated computation.
Conversation deletion, cancellation, arbitrary external inputs, and dataset transformations are outside the current chat contract.
See [verification](verification.md#real-model-and-browser-acceptance) for connected acceptance procedures.
