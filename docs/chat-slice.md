# Chat and exploration contract

## Ownership

Chat owns conversations, ordered turns, replies, context proposals, and exploratory artifact manifests.
It reads applied context through the Context component.
It reads saved analyses through the Analysis artifact boundary.
It cannot alter the frozen scientific records of an existing run.

The [application](../backend/chat/application.py) implements the conversation operations through its repository and verified file adapter.
The [PostgreSQL adapter](../backend/chat/postgres.py) owns the five Chat tables, conversation locks, and the per-turn advisory lock.
Analysis listing and launch receive authorized dataset and Context bindings through [ConversationScopeReader](../backend/chat/ports.py).
Integration binds the reader to the Analysis request transaction.
See the [public API contracts](../backend/chat/contracts.py) and [Chat connections](component-contracts.md#chat-connections).
User procedures are in the [user guide](user-guide.md#discuss-and-explore).

## Turn inputs

A conversation binds an exact dataset version and an optional initial context revision.
Creation and list responses show the initial revision. Reopening a conversation shows the applied selection.
An applied context selection can change the revision used by future turns. Existing turns retain their original inputs.
Historical turns without a saved mode open as `chat`. A missing Context binding uses the initial conversation revision for reopening and worker execution. An explicitly null binding stays null.

Each send request includes a submission ID, expected turn number, text, mode, and the user's attachments. The **Artifact library** searches this conversation's explorations and published results. Searching or opening an item leaves the draft selection unchanged.
A matching submission is checked before the expected turn number and returns the original turn.
New submissions check turn order, the one-active-turn rule, the transcript cap, and artifact ownership under the conversation lock.
The frozen inputs and queue delivery are committed together.

| Mode | Permitted behavior | Saved context change |
| --- | --- | --- |
| `chat` | Discussion and explicitly requested exploration | None |
| `context` | Discussion and proposed keyed edits or an applied question | Only through Apply changes |

A successful reply is not permission to apply its proposal automatically.
Apply locks the conversation and checks the exact question and Context revision captured by the turn. A question-only proposal appends a Chat question and reuses the pack, including an intentionally selected historical revision. A factual change also checks the pack head and appends a revision. A mixed proposal resolves its evidence on that revision in the same transaction. Retrying the same Apply leaves the selection unchanged.

**Apply question** directly saves a new question with the displayed pack and expected previous question ID. The submission ID distinguishes a retry from a second edit. A conflict requires a refreshed selection. Each later turn captures the new task independently of the evidence.
See [H05](component-contracts.md#h05-chat-proposal-to-applied-context).

## Workflow and recovery

Procrastinate delivers `chat.respond` on the `chat` queue with the turn ID and its delivery lock.
[The worker](../backend/chat/worker.py) opens the LangGraph thread `chat:{turn_id}` and the turn's saved trace ID.
PostgreSQL stores node progress and the journal separately. The [workflow](../backend/chat/workflow.py) runs `interpret`, `visualize`, and `respond` against detached records.

The graph receives conversational text and the attachments selected for this message. An unselected artifact contributes no files, metadata or computed evidence. A previous reply may mention a result in prose. Its citation identifiers stay out of model history.
The model receives short references such as `artifact_1` and `a1`. The server resolves validated references to durable records when it saves a reply. Only attached exploratory files can enter Python. Attached verified results supply aggregate evidence for discussion.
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
| Attached explorations and verified results combined | Four distinct items per message |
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
Analysis references must belong to the attached results. A revoked or unavailable result cannot be silently replaced.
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

The [discussion reader](../backend/integration/experiment_discussion.py) checks the selected results against the conversation at submission. It rechecks the policy digest and result checksum when assembling evidence and confirms that publication still holds before saving the reply. A supporting link opens the saved Run Inspector. A later result cannot enter an earlier turn.

See [the discussion contract](component-contracts.md#saved-analysis-to-chat).

## Frontend behavior

The browser subscribes to [saved turn progress](api-reference.md#progress-subscriptions) while a turn is active. The thinking indicator follows the current stage. Chat reloads the saved conversation when the turn ends and displays the complete reply or failure.
Opening the Context Pack panel loads the conversation's selected revision. Hiding and reopening it keeps the selected column. Applying an edit updates the selection from the saved response. The inspector for an existing run continues to use its own frozen revision.

The URL selects the conversation and optional run. Switching side panels keeps run progress connected. Chat can send and receive messages while Design runs or progress is unavailable.

The composer keeps the text, message mode and selected artifacts together in memory for that conversation. Returning from Data, Context or Analysis restores all three. The browser clears the draft when the API accepts the message, when you discard it, or when you sign out or reload the page.

Chat messages can discuss the dataset before or after analysis. Only the **Start Analysis** or **Run again** control in Chat launches an analysis. The Analysis page opens existing runs. New messages use the current Chat contract. A pending turn from a retired contract requires a new message.

Enter sends a message.
Shift+Enter inserts a newline.
Input-method composition does not submit.
Failed saves retain the relevant form state where supported.
Saved conversations and artifacts reopen from the backend.

## Scope

Chat uses durable turns, immutable artifact manifests, explicit input bindings, and isolated computation.
Conversation deletion, cancellation, arbitrary external inputs, and dataset transformations are outside the current chat contract.
See [verification](verification.md#real-model-and-browser-acceptance) for connected acceptance procedures.
