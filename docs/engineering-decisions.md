# Engineering decisions

Causal Workspace makes the relationship between a question, its evidence, and its computation inspectable. The central design decision is to control what evidence reaches each stage and what claims that evidence can support.

This guide explains the reasoning behind the implemented boundaries. The linked contracts own their exact fields and limits. The example below is illustrative, not an acceptance result.

## Give each column a study account

A column name and a few sample values cannot establish what was measured, when it was measured, or how it relates to treatment assignment. Context therefore belongs to a dataset version and uses stable column identities, with separate statement collections for meaning, values, measurement, construction, missingness, and qualifications.

For example, a column can have a definition, several category meanings, a measurement window, and a qualified account of how it was constructed. Each statement keeps its own source, review status, factual basis, and qualifications. Multiple accounts can coexist. A reviewed interpretation remains an interpretation; an empty field remains unknown.

Relationships are separate records with exact participants, timing, and scope. Reviewing one column does not approve every relationship involving it. This avoids turning a convenient display group into scientific authority.

**Tradeoff:** Preparing this account takes user effort. In return, later decisions can cite and reopen the exact statement they relied on. Corrections create revisions, preserving earlier analyses' inputs.

See the [context contract](context-slice.md#keyed-vocabulary), [statement and column models](../backend/context/contracts.py), and [revision and provenance tests](../tests/test_context.py).

## Release context through explicit reads

Analysis starts from the applied question and a fixed revision. The [evidence interface](analysis-run-evidence.md) lets Design page through the inventory, retrieve a record and follow its references. Oversized content retains its exact identity across fragments. A partial page cannot establish that a fact is absent.

## Distinguish the role of a column from its name

Consider an illustrative study asking about the effect of offering a training program on a later assessment score. Suppose the reviewed context contains these statements:

| Column | Supplied account | Consequence for reasoning |
| --- | --- | --- |
| `offer` | Records randomized assignment to an offer. | Binds the requested intervention to assignment. |
| `attendance` | Records participation after the offer. | Has a different meaning and timing from assignment; it cannot silently replace `offer`. |
| `baseline_score` | Measures an assessment before assignment. | Supplies measurement and timing evidence. Any selected use still needs the applicable policy binding. |
| `followup_score` | Measures the assessment in the specified follow-up window. | Binds the outcome and its measurement window. |

Study first records the target, population, units, treatment meanings, assignment account, and exact comparison. Design then evaluates any additional columns in that accepted study's scope. The same column can have different relevance at different assignment events; it does not receive one universal causal label.

A baseline measurement can improve precision without being a common cause of assignment and outcome. Conditioning on attendance after the offer can change the question being answered. [Design](experiment-design-handoff.md) must justify the selected use, timing and assumptions before accepting the policy.

## Verify the computation before using study rows

Coding receives the accepted policy and the pinned library environment. Synthetic cases check a candidate against an independent implementation. A candidate can match one example through an accidental choice of weights. Unequal cluster sizes in the [qualification cases](experiment-capability.md) distinguish equal-cluster weighting from person weighting.

A successful verification binds the implementation, policy, verifier and runtime. Only a live-authorized run can release its exact projected inputs. The [published artifact](experiment-live-results.md) retains the result identity even when a conversation later changes.

## Keep the chat loop explicit

Each saved message binds a dataset version, a context revision and the results available when the user sent it.

```mermaid
flowchart TD
    A[Save turn and exact input bindings] --> B[Interpret current request]
    B --> C[Select published results and Chat artifacts]
    C --> D{Explicit exploration request?}
    D -->|Yes, in chat mode| E[Inspect inputs, run sandbox code, inspect outputs]
    D -->|No| F[Compose reply from bound evidence]
    E --> F
    F --> G{Validate references, numbers and proposals}
    G -->|Valid| H[Publish reply and artifact manifest together]
    G -->|Invalid| I[One correction allowance]
    I --> J[Revalidate, then publish or preserve failure]
```

Exploration supports descriptive computation and charts. Its loop can inspect inputs, execute code, inspect results, and finish within saved budgets. Generated figures must be inspected before publication. Causal execution belongs to the Analysis Runs workflow.

Each exploration request exposes the remaining script, inspection and total action allowances. Every attempted action, including a failed lookup or final submission, uses the total allowance. This lets the agent reserve a final submission even when individual tool allowances remain.

Chat owns the applied question. In **Update context** mode, Chat can propose keyed edits alongside a question. **Apply changes** validates both together. Only a factual edit creates a new Context revision. Discussion alone changes no context. Starting analysis freezes the applied inputs and the execution scope. Chat can discuss only the verified results available to that turn.

## Preserve ownership through failure and recovery

An interrupted worker must reopen the same inputs and record each attempt. Publication checks current authority again under lock. Inspect [the recovery tests](../tests/test_experiment_live.py), [component contracts](component-contracts.md) and [verification guide](verification.md) for the cases covered at each boundary.
