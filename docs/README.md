# Causal Workspace documentation

Start with the [application overview](application.md) for the workflow and the [feature walkthrough](screenshots.md) for screenshots.
Use the [operations guide](operations.md) to run the application locally.

## Product and usage

| Document | Contents |
| --- | --- |
| [Application overview](application.md) | Workflow, runtime components, scientific scope, and operating boundaries |
| [Feature walkthrough](screenshots.md) | Dataset inspection, context review, visualization, and saved analysis |
| [User guide](user-guide.md) | Procedures for uploading data, reviewing context, and running analyses |
| [Term register](glossary.md) | Scientific and application terminology |

## Architecture and contracts

| Document | Contents |
| --- | --- |
| [Architecture](architecture.md) | Module ownership, dependencies, and runtime flow |
| [Technology stack](tech-stack.md) | Library choices, responsibility boundaries, and deployment design |
| [Component contracts](component-contracts.md) | Inputs, validation, transactions, and recovery at handoffs |
| [Data model](data-model.md) | Records, identities, lifecycle, persistence, and schema revisions |
| [Context contract](context-slice.md) | Sources, keyed statements, review, revisions, and retrieval |
| [Chat contract](chat-slice.md) | Turns, exploration, proposals, and artifact access |
| [Analysis contract](analysis-slice.md) | Bounded agents, frozen inputs, handoffs, approval, and execution |
| [Start Analysis and frozen evidence](analysis-run-evidence.md) | New Run bindings, bounded evidence, and Slice 1 edge cases |
| [Statistical capability qualification](experiment-capability.md) | Exact cluster randomization, known answers, and Slice 2A edge cases |
| [Experiment Policy handoff](experiment-design-handoff.md) | Accepted policies, typed Coding candidates, and independent synthetic verification |
| [Trusted execution and verified Chat results](experiment-live-results.md) | Private execution authority, artifact publication, replay, and exact Chat reads |
| [API reference](api-reference.md) | HTTP operations, errors, and event replay |

## Running and verifying

| Document | Contents |
| --- | --- |
| [Operations](operations.md) | Setup, configuration, recovery, backups, and releases |
| [Security boundaries](security.md) | Authentication, isolation, and external data transfer |
| [Testing and verification](verification.md) | Test coverage, commands, numerical checks, and acceptance procedures |
