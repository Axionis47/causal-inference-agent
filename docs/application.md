# Application overview

Causal Workspace connects a causal question to the study records, assumptions and calculation behind an answer. A descriptive chart can show an observed difference. Establishing whether that difference has a causal interpretation requires evidence about assignment, timing and the comparison.

## From upload to a saved result

1. Upload a CSV. The [dataset library](user-guide.md#sign-in-and-select-data) keeps the original bytes and an immutable version.
2. Attach study material in [Context](context-slice.md). Review each proposed statement against its source and save a revision. Record remaining uncertainty.
3. Open [Chat](chat-slice.md) with a specific revision. Explore the data or propose a revised question. Apply changes to save the new study account and select it for future turns.
4. Start an [Analysis Run](analysis-run-evidence.md) from the applied question. The inspector shows the exact inputs, evidence, progress and limitations of that run.
5. [Design](experiment-design-handoff.md) evaluates identification and seals a policy. Coding generates an implementation and tests it against an independent synthetic reference.
6. A launch with [live execution](experiment-live-results.md) enabled can apply a verified candidate to the bound data and publish a result without another approval prompt. Open that version in Chat for follow-up discussion.

## Operating boundaries

Each run uses the dataset and context pinned at launch. The analysis cannot fetch new sources or silently change the population or target. Unsupported designs, missing identification, failed checks and unavailable execution can all leave a run without an estimate. Read the recorded reason before interpreting the outcome.

The worker can continue after a browser disconnect. The local installation uses PostgreSQL, private files, Vertex AI and a separate Docker sandbox. Review [external data transfer](security.md#external-data-transfer) and [setup](operations.md) before using private data. Cloud operation is unverified.
