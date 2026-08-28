# Experiment Policy handoff

Start Analysis binds the applied Question, dataset version, and Context Pack. The Design stage uses that frozen input. The Run inspector opens to an overview of the design status, column coverage, and effects. The Policy, Evidence, and Events views expose the saved scientific details, exact frozen records, and paged journal for the same Run.

## What reaches Design

A separate [input review](../backend/analysis_run/design_evidence.py) sees the question, column labels and the statement fields needed for a preview or a verified read. It receives numbered items in bounded batches. It has no study rows, source files, tools or execution authority. Its only output is one decision per item. It cannot rewrite the question or contribute scientific conclusions.

The reviewer distinguishes a requested effect, a date, a hypothesis or a specified intervention size from a prior finding. For example, a question about the effect of a 2006 law can proceed. A statement that the law increased employment by seven percent could disclose an answer. A mixed record is withheld as a whole.

The controller checks the set of item numbers and binds each decision to the exact record content in the frozen run. Only an explicit `allow` can release text. The other decisions are `withhold` and `uncertain`. An uncleared question stops before the first column decision. A withheld optional record stays out of scientific prompts and cannot serve as a citation. An unavailable required premise prevents the seal. Unknown or repeated item numbers, omissions and provider failures go through bounded repair and can stop the run. The original pack remains available to its owner.

## How Design forms a policy

1. The controller walks the pinned column inventory in pages. Every stable column ID receives a relevance decision. A field can have different scientific roles across questions.
2. The controller maps the stable IDs of relationship participants to exact record keys in the frozen Context Pack. It reads required facts first and resolves an investigator's selected scope to exact unread keys. The author and skeptic share verified read receipts and get separate prompts for their current decisions.
3. The author defines the effect, data bindings, estimator, inference, assumptions, checks, and result contract. The same scientific task applies across causal methods. The author decides the method from the frozen evidence and the requested effect. The skeptic can accept the proposal, request another read from the frozen pack for a material premise, register an objection, or record an unresolved issue. A material finding reopens the affected decision and its dependents.
4. Before freezing, Coding reviews the complete draft, decision IDs and fixed library environment without receiving source rows. It reconstructs the procedure for every step, including optional diagnostics that could change interpretation. It flags choices left open in sample selection, weighting, tuning, calibration, inference or failure handling. The first review consolidates gaps. Design reopens affected decisions and their dependents. An independent scientific review of the revision precedes one further Coding review. Unresolved gaps stop the run. Coding cannot invent missing scientific choices during implementation.
5. The controller records the accepted policy against the current decision revisions and frozen inputs. The Run journal records progress. The inspector pages through each batch of 32 events eight at a time, then requests the next batch after the last sequence it received. The inspector shows **Ready for Coding** as soon as the policy is sealed.

For each effect with statistical inference, the reviewer identifies possible dependence across observations and explains how the design or calculation handles it. For adjusted effects that leave fields unbound, the reviewer must explain baseline selection. For aggregate trajectories, the reviewer must explain how the design handles recurring variation. Relying on an assumption requires a named conditional claim used by the primary procedure. A claim about concurrent changes cannot double as the justification for omitting recurring variation.

The independent review saves a resolution for each material effect, cohort, timing, claim, method, check, and result. It reviews timing from the policy and its anchoring evidence. Resolved factual assessments cite an offered frozen record or a claim backed by records available to the reviewer. Method, check, and result assessments justify the policy's explicit choices and cite evidence when the choice depends on it. A conditional assessment identifies its assumption. An unresolved material assessment keeps the policy from sealing.

Design reads column definitions for fields under consideration and links each definition to its stable column ID. The inquiry catalog offers bounded lookups by ID and label for unread records. When the inventory fits in one page, all stable column IDs remain potential bindings. If a draft binds a column previously marked unused, the controller reads its exact records before independent review. Metadata probes check key uniqueness and column ID format in memory without shell or row access.

During independent planning the skeptic can identify a source row key using one or more exact column names and citations to reviewed, unconflicted records. For a single source without joins, the author must bind every key column and cite that evidence. The key identifies a row. Assignment groups and units of inference remain separate scientific choices.

Each column page also sees a bounded synthesis of earlier pages. The same provider call can add up to three leads or open questions and link a new finding to one it supports, qualifies, challenges, or resolves. It selects only columns on the current page. The controller records the frozen inventory page and links to reviewed context, then saves the changes in the same checkpoint as the column dispositions and cursor. Later inquiries, policy drafting, and critique see a bounded view across topics. Design reads the full frozen records before relying on material factual claims. The stored synthesis retains the earlier findings and their links.

The Design worker also reads physical column representations from the checksum-verified source CSV. It delivers only whether a field is numeric-compatible, needs text storage, or has unspecified representation. Row values, category labels, counts, and target calculations stay outside the Design payload. A draft that selects a numeric source binding for a field that requires text must repair that binding before sealing.

## Prompt responsibilities

Column review decides relevance for one inventory page. The author's inquiry resolves missing design inputs. The skeptic's inquiry independently looks for evidence of a material threat. Policy drafting chooses the scientific method and encodes it in the handoff contract. Independent review checks the draft against the frozen evidence. Revision instructions apply when a finding reopens an exact decision. These tasks share only the frozen-input boundary and, where applicable, the exact evidence citation rules.

## Work budget and recovery

The read budget is the set of inventory pages and admitted exact evidence pages. The controller packs distinct keys against the reader's request limits. A signed cursor earns a further page only when it advances the record index or byte offset. Resolving a scope against the frozen index uses no separate relationship page. An already delivered exact key adds no new read. Complete evidence scopes and their receipts commit before the next scope. A multi-page record interrupted before that commit reopens from its scope's start.

Each model call has an output allowance based on its typed task and the size of its column batch or decision set. The journal records token reservations based on request size and the output allowance. It also records actual token totals when the provider reports them. The operational ceiling uses reservations and covers all deliveries for the Run. The worker checks its time slice between complete items. It enqueues the continuation with the checkpoint in one transaction. The active delivery ID prevents an old job from reentering the Run after it has yielded. All deliveries share the Run's cumulative reservation and original frozen inputs. An operational ceiling returns the unfinished operation in the disposition.

The pilot verifies this behavior on tables with five to ten columns. The 5 and 10 column cases exercise the same relationship evidence at different widths. An 8 column case uses a fragmented record to exercise the byte limit, and interruption and duplicate delivery checks exercise recovery.

When adjusted effects leave fields unbound, independent review reconstructs the fitted adjustment set and challenges unexplained omissions. For an aggregate series, it checks how recurring variation enters the mean or is removed by design. A conditional resolution must cite a named prerequisite of that effect. The inspector retains decisions, objections, review summaries and the digests of reviewed drafts. Token reservations remain internal checkpoint state.

## Coding handoff and synthetic verification

The accepted policy freezes the causal effects, input scope, assumptions, primary analyses, checks, and result meanings. New policies declare each binding's runtime value type, each result's exact numeric measures, and which named check outcomes are adverse. Remaining named outcomes describe a pass. Both Coding and the independent calculator return the same declared measures and check decisions. Stable IDs link each claim to its reviewed evidence and each operation to its declared inputs and outputs. One primary analysis per effect is the default. A primary analysis can return multiple components, such as a 7-day and a 28-day effect with a declared joint interpretation.

New policies declare whether the data require complete keys and whether each method uses instruments. An instrumented fit needs a first-stage strength diagnostic linked to the fit or one of its dependencies. The meaning of a regressor follows the declared procedure and the verified implementation. Its spelling cannot establish its role. A categorical pretreatment trajectory check names its numeric threshold parameter on the check step. The controller validates these declarations before sealing. Historical reads preserve the original policy and digest.

An inferential result also records how uncertainty is calculated. A test declares its null hypothesis, direction, and reference distribution. A calibrated one-sided test specifies the comparison of the reference statistic to the observed statistic, including how to handle ties, or selects an analytic tail. An interval declares its level, coverage, and reference procedure. The Policy view shows the inferential settings and the independent Design review.

The independent scientific reviewer states whether the analysis needs a fixed calendar window and a fixed roster. The reviewer evaluates the actual intervention timing, including whether a date in the cited material refers to the right event. Code checks reviewed citation paths, conditional claims, the selected time binding, typed parameter values and required checks. A date-shaped category label alone creates no timing requirement. Explicit month spans must have valid ordered endpoints.

When the effect requires fixed calendar periods, Design binds the exact labels to the intervention through frozen evidence or an explicit conditional assumption. If membership comes from a single period, Design binds that source period. A balanced panel can also use the union of units observed across the window. An externally specified cohort requires a check for missing members. The trusted runner limits the analysis to the anchored periods and the scoped roster when applicable. Missing required periods or unit-period records withhold estimates, including when a roster member has no rows in the anchored window.

For one frozen source that already has one observation per record and supplies no reviewed row key, the policy uses an empty `unit_keys` list and states the grain explicitly. Equal-valued rows remain separate observations. Policies using keys continue to bind the full reviewed key. Joins and key-uniqueness checks require column keys.

The internal Coding read takes the owner and Run identity, the expected policy revision, and the expected digest. It returns the exact current accepted policy and the project's [fixed library versions](../docker/explore.requirements.txt) with the lockfile digest. The read works when the operation registry, qualification records, and installed worker are unavailable. Historical policies remain inspectable. A late material finding before admission invalidates the frozen handoff and stops that run. After admission the procedure stays locked. A different procedure requires a new run.

Ordered parameters use typed JSON arrays. The Coding plan and verifier receive the same order. Design can specify exact period labels and the roster period directly on the draft window. The compiler binds those values to the window's check step before review. It rejects an inline value that conflicts with an existing check parameter. Earlier draft formats can also bind a missing check parameter from another step when the same named declarations agree. The normal type, timing, and evidence checks still run. Saved policies retain their original representation and digest.

When `EXPERIMENT_CODING_ENABLED=true` is set on the API and worker, a policy seal queues Coding in the same transaction. Each new Coding delivery receives the complete accepted policy and generates Python against the pinned library lock. A trusted driver invokes the policy's exact step graph. Each step receives its named bindings, declared source view, parameters, or predecessor outputs. The source view contains only the projected bindings from the pinned dataset. Design declares whether an input is a table, column values, a column label, or a predecessor output. The compiler resolves each to the exact saved step input before review, and rejects references that cannot supply the requested value. Method IDs carry scientific meaning and stay open to new implementations.

A separate model call submits a deterministic synthetic table generator and an independent calculation of the final outputs from the sealed policy. The verifier validates each row against the declared bindings and checks that the inputs differ before execution. The same trusted driver applies the declared types to synthetic and frozen columns. Text preserves original identifiers, numbers become finite floats, and integers are converted exactly within the supported signed 64-bit range. Empty numeric cells remain missing for the policy to handle. A malformed nonempty numeric cell blocks execution. The driver derives check status from typed outcome labels and rejects a conflicting status. If a reference submission fails, its author receives the previous submission and the exact finding. The verifier freezes the accepted tables and calculation for the policy and compares the candidate's values and checks with them in the enforcing sandbox. The reference must give different results on distinct estimable cases and exercise required feasibility failures. New references provide separate check and estimation functions. The driver evaluates the checks first and withholds the estimate when the policy says failed support blocks calculation. Synthetic tests support admission under the tested conditions. The receipt binds the exact candidate source, typed plan, driver, library lock, installed runtime, frozen selection, and synthetic suite.

During reference qualification the worker uses the failure category and affected check ID to decide which code needs repair. For example, it can regenerate only the synthetic tables when they fail to exercise a check. Repeating that failure on the same check prompts review of the calculation too.

A numerical or contract disagreement can trigger a bounded repair. The worker retains each immutable candidate, records the disagreement, and checks the replacement against the same independent reference. Only a successful candidate can receive live authority. The Coding tab shows its attempt, plan, receipt, or precise blocker.

For a calendar-month design, the independent suite exercises an estimable anchored window alongside a complete historical window and a coverage failure alongside a complete historical window. Where unit-period coverage matters, the failure case retains every period across the table but omits one unit-period observation. The receipt identifies the verification profile and gate fingerprint as well as the private suite fingerprint.

The [trusted execution stage](experiment-live-results.md) checks the receipt against live launch authority before applying the verified program.

## Edge cases

| Case | Expected behavior |
| --- | --- |
| A newer Context Pack becomes applied during a Run | The saved policy basis and evidence inspector resolve the original revision. |
| A newly read record from the frozen pack challenges an earlier decision | Reopen that decision and its dependents. Preserve unrelated decisions and causal target fields. A reviewer must reopen an exact effect ID with frozen evidence before a revision can change its target. |
| An acceptance acknowledgment is lost | Retrying the same submission recovers the same policy revision and event. |
| The operation registry is unavailable | Seal a defensible scientific policy and return its exact Coding handoff with the pinned libraries. |
| A saved Run has a readiness entry from an earlier version | Reopen the original accepted policy. The prior readiness entry remains in storage as historical data. |
| A candidate changes cohort membership or inference | The independent verifier must reject it before live authorization. A scientific change requires a Design revision. |
| Delivery restarts after immutable candidate storage | Reopen the saved candidate and exact current policy before running verification. |
| A material objection arrives after the freeze | Stop before admission and require a new run. Once admitted, keep the original procedure locked. |
| The sandbox or Coding provider temporarily fails | Retry through durable delivery. Record a blocker when retries are exhausted. |
| A policy uses a new method ID | Send the sealed policy to Coding and verify its generated implementation. |
| A step references the single pinned dataset | Resolve its declared view ID to the projected table. Column references and predecessor outputs keep their own IDs. |
| A draft uses the stable ID of an exactly identified binding or qualifies an output with its producing step | Resolve the exact reference during assembly. Keep ambiguous or foreign references subject to validation. |
| A draft repeats a step input name | Collapse identical resolved bindings. If the name points to two different bindings, return the step, name, and both bindings for Design to resolve before sealing. Distinct roles can bind the same column under separate names. |
| A step cites a declared identification claim as a dependency | Record it as an accepted prerequisite claim and schedule the step from its operation dependencies. |
| A scalar output contains its one declared measure | Wrap the value in the canonical result cell. Indexed results and results with multiple measures must provide all declared values. |
| A key and a numeric measure have the same characters | Preserve the key as text and apply the declared numeric conversion only to the measure. |
| An operation expects a frozen column label | Use binding-name access for that input. Ordinary binding access supplies the typed column values. |
| An operation needs a column produced by a transformation | Reference the declared table output and select the exact column label or its values. The driver checks that the selection resolves to one column. |
| A check return pairs a passing label with an adverse status | Reject the contradictory receipt before verification can grant live authority. |
| A step returns its only check under its only declared check output ID | Resolve the one-to-one binding and publish the canonical check ID and status. |
| A generated implementation disagrees with the independent reference | Preserve the attempt and use the disagreement to repair or return a blocker. |
| Two independent case IDs contain identical data | Reject the submission and name the identical cases for repair. |
| A required feasibility check stops the policy | Withhold all results by default. Only an explicitly independent branch can survive. Mark skipped checks missing. |
| A Run has evidence-only authority | Reopen its pinned evidence. The authorizing launch must allow the Coding handoff. |
| A point estimate and its inference describe different units | Preserve both units explicitly and require the declared inference and assumptions before use. |
| The frozen study specifies the interval construction | Carry the reference distribution, confidence level, and sidedness into the accepted policy. The confidence level alone leaves the interval underspecified. |
| One participant produces multiple time-indexed rows | Preserve the exact compound input key when the frozen evidence declares it. A required uniqueness or completeness check has an explicit failure outcome. |
| An assignment score repeats across participants | Use the reviewed participant identifier for observation identity and bind the score separately for the assignment design. |
| A field review or material evidence page is missing | Hold acceptance until every stable column ID and required scope is accounted for. |
| A worker's time slice ends | Commit completed work and enqueue the same Run automatically. |
| A worker stops during a fragmented record | Restart that scope from its last committed boundary. Partial raw evidence stays in memory. |
| A duplicate job arrives after a newer continuation was enqueued | The worker reads the active delivery ID and leaves the newer checkpoint in place. |
| A diagnostic supplies no interpretable finding | Apply the policy's declared consequence for inconclusive or missing checks. |

The [handoff plan](https://chatgpt.com/space/page_8db3ef1312ac8191ab940d47fd1f0d23) and [contract and acceptance cases](https://chatgpt.com/space/page_b958948a5e6c8191bcdb9015378ce9d1) describe the approved stage boundary.

## Verification

Integration tests cover column review at 20, 200, and 2,000 fields, late findings, seal retries, and the Coding handoff with the registry unavailable. A Chromium check reopened a saved cluster policy after a newer Context Pack was applied and the API restarted. The Overview, Policy, Evidence, and Events views were exercised by keyboard and checked at 320, 390, 768, and 1,120 pixels.

Synthetic review cases cover a cluster trial and its roster check, a rollout with worker-month keys and prespecified HC2 inference, a fuzzy cutoff with weak first-stage handling, and a two-component effect with joint inference.

A known-answer integration test sends an unregistered mean contrast through the generated-program contract in the enforcing sandbox. With a controlled Design policy, author, and independent reference, the verifier rejects duplicate case data, exercises a required feasibility failure, rejects an undeclared measure and an incorrect estimate in separate attempts, and publishes the expected result of +6 for the owned conversation.
