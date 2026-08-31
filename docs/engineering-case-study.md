# What I’m learning about giving a causal AI agent more autonomy

Two programs gave me the same estimate for an election study. One warned that something looked unusual about the races near a tie. The other said the check passed. If I had tested only the final number, I would have counted the run as a success.

I started [Causal Workspace](../README.md) with a statistics question about which comparisons I could defend. Building a working prototype gave me a second question. When a run goes wrong, how do I tell whether the model made a poor choice, the tool left out evidence or I gave the agent an ambiguous task?

[The election trace](#the-election-trace) · [Observability](#what-i-can-see-in-a-run) · [The current design](#how-one-study-moves-through-the-system) · [Token use](#what-the-model-calls-cost-in-tokens) · [Evaluation](#what-the-ten-studies-showed)

## The election trace

The [question](../tests/fixtures/causal-studies.json) was whether narrowly winning a US Senate race changed the party's vote share the next time the seat came up. The comparison relied on races immediately above and below a winning margin of zero. An unusual concentration on one side could cast doubt on that comparison.

I worked back from the published result to the two programs and then to the instructions I’d recorded during evaluation. The design specified a density check around zero. It left the programmer to decide how much of the distribution to use for that check.

| What I checked in the first trial | Generated program | Separate calculation |
| --- | ---: | ---: |
| Races used for the main estimate | 451 | 451 |
| Distance from a tie for the main estimate | 10 points | 10 points |
| Approximate bandwidth for the density check | 8.71 points | 73.97 points |
| Conclusion of the density check | Flagged a discontinuity | Passed |

I reconstructed the two bandwidths from the saved formulas using the same 1,297 races with complete inputs. The programs also differed in how they grouped margins. Agreement on the main estimate gave me no reason to prefer either diagnostic.

**I moved that decision earlier.** Before Design can freeze a policy, Coding now has to explain how it would implement every step, including the checks. If it would have to invent a choice, Design gets the objection while revision is still possible. The [handoff tests](../tests/test_experiment_handoff.py) reject a review that skips a diagnostic.

The next trial reproduced the calculations. A scientific reviewer still found a problem. The uncertainty calculation treated recurring races as independent. In a separate follow-up the design accounted for races sharing a state. I needed separate ways to check whether I could *reproduce a calculation* and whether I could *defend a study*.

## What I can see in a run

Tracing became essential because I kept having to answer two different questions. As an analyst, I wanted to know why a result was released. As the engineer, I needed to know exactly what a model call received when it made a mistake.

In the [player retention walkthrough](../README.md#a-real-analysis-of-player-retention), I used both views.

| What I wanted to know | What I checked |
| --- | --- |
| Did the agent commit to a method before it estimated the effect? | The [saved run journal](../backend/integration/experiment_design_store.py) had 23 events. Event 14 froze the policy, event 18 recorded verification and event 23 published the result. |
| What did verification cover? | The [Coding view](../web/src/features/analysis-run/coding.tsx) showed seven checks, including the library versions and agreement with a separate calculation on synthetic data. |
| What did the model see and how much work did it do? | During evaluation I added a recorder around the [model calls](../backend/model_access.py). It captured the requests, replies, elapsed time and token usage for 12 calls. That’s where the [token counts below](#what-the-model-calls-cost-in-tokens) come from. |

**The gap is connecting those views.** The app saves decisions and verification records. It also has optional LangSmith tracing for [context preparation](../backend/context/provider.py), [Chat turns](../backend/chat/worker.py) and model calls. I still can’t reliably follow a single analysis from the user’s question through every retry, tool call and publication decision in one trace. I need that visibility to judge whether another review step earns the time and tokens it costs.

### What a trace taught me about tool design

One response repeated the same citation 723 times before hitting the output limit. I had asked the model to label the source and category of evidence the application already knew how to look up. I changed the tool so the model could give a reference and a note. Code resolved the metadata and checked for duplicates.

The failed response used 64,601 output tokens. Replaying that prompt with the simpler interface produced four operations and five references in 689 output tokens. That was one tool interaction. I still had to check whether the whole study could finish and whether its conclusions made sense.

## How one study moves through the system

**Where does the analyst's judgment matter most?** In the [Cookie Cats experiment](../README.md#a-real-analysis-of-player-retention), someone who knows the game can tell me that the rounds count includes activity after assignment. That one detail explains why filtering out players with zero rounds could bias the comparison.

I can show where to find the population rule in the interface. I still don’t know whether an analyst would spot a bad rule there without my help. One test I’d like to run is to show a design that drops players with zero rounds and see whether someone catches the exclusion, finds the timing evidence and explains how it changes the comparison. That would tell me more about the interface than asking whether the result looks trustworthy.

I’m testing two harnesses. **Design** proposes a method that fits the question and the evidence. **Coding** checks whether the plan is specific enough to implement, then writes and tests the program. The application enforces the order of those steps, controls access to study data and applies the frozen rules for releasing results.

I’m still deciding where to draw that boundary. The election study taught me that writing code can expose a missing scientific decision. Giving Coding a chance to question the plan before it’s frozen is one way I’m testing that lesson.

```mermaid
flowchart TD
    A["Dataset version"] --> D["Start Analysis"]
    B["Reviewed Context Pack"] --> D
    C["Applied question"] --> D
    D --> E["Design and scientific review"]
    E -->|Draft| F["Coding reviews each step"]
    F -->|Missing choice| E
    F -->|Policy frozen| G["Coding and synthetic tests"]
    G -->|Verified and authorized| I["Run on selected columns"]
    I --> J["Results I can attach in Chat"]
    I --> K["Reasons for withholding"]
```

The [React and TypeScript interface](../web/src/features/chat/analysis.tsx) shows the selected versions. [FastAPI](../backend/analysis_run/application.py) checks them under a conversation lock when the analyst starts a run. A conflicting change in another tab stops the launch. The application saves the run and [queues its first job](../backend/integration/analysis_run.py) in one PostgreSQL transaction. Procrastinate delivers the work to a separate Python worker, so closing the browser leaves the job intact. The browser can [reopen saved progress](../web/src/lib/api/progress.ts).

### 1. Build a Context Pack someone can check

When an agent asks someone to repeat a fact, I check what evidence actually reached it. A file name tells the agent that a data dictionary exists. The passage defining `rounds` tells it that the count covers the first 14 days. That makes it possible to spot the mistake of treating play after assignment as baseline activity.

[Preparation](../backend/context/preparation.py) supplies stable column identities, the available fields and numbered lines from selected sources. One model call drafts statements about the dataset, columns and relationships. [Code resolves each citation](../backend/context/extraction.py) against the original text and saves the exact quote and offsets. A separate assessment looks for omissions or unsupported claims. The worker can correct and reassess the draft within a four-call limit.

An exact quotation shows what the source said. The analyst still has to judge whether the interpretation makes sense. They can open a citation, edit a statement, withdraw it or leave it unresolved. Saving creates a revision. The **Context Pack** panel also opens beside Chat, so a person checking the question can inspect the underlying records without losing their place.

<details>
<summary>See how the reviewer checks a source passage in a separate synthetic example</summary>

[![A highlighted passage explains how the program offer was assigned and coded.](images/03-source-citation.png)](images/03-source-citation.png)

</details>

In the retention walkthrough I started with a prepared pack. I kept the [grading criterion](../tests/fixtures/causal-studies.json) about retaining every assigned player out of the model input. Design had to infer the consequence of the 14-day measurement window from the evidence.

### 2. Let the question change while earlier runs stay reproducible

The [Chat workflow](../backend/chat/graph.py) runs three steps per message. It interprets the request, performs exploration if explicitly requested, then composes and validates a response. Each turn gets a LangGraph checkpoint. PostgreSQL stores the ordered conversation, input references and completed calls separately. The worker can reuse a saved call after an interruption.

Here is how I would follow up on the retention study.

| What I do in Chat | What the next turn can use |
| --- | --- |
| Ask “When were rounds measured?” | The selected Context Pack and earlier conversation text. |
| Open the result, select **Use in follow-up** and ask “Which group returned less often, and how uncertain is the estimate?” | The attached result supplies the comparison, estimate, confidence interval and checks. |
| Ask another question without attaching the result | Earlier wording remains in the transcript. The saved calculation and its citation handles are absent from this message's attachments. |
| Edit the applied question | The question gets a new version. The pack stays the same unless I change the evidence. Earlier runs keep their original inputs. |

The [history query](../backend/chat/postgres.py) supplies text and turn status. The [worker](../backend/chat/workflow.py) gives each selected result a short reference such as `a1` and supplies its question, input snapshot and result. The [result reader](../backend/integration/experiment_discussion.py) verifies the policy and result checksums. It checks publication again before saving the reply. An earlier mention of a number cannot silently pull a different run into the discussion.

Charts raised a different problem. If I ask Chat to plot group means, Python runs in a sandbox and the model has to inspect the rendered figure before publishing it. If I later ask for the [same chart](screenshots.md#4-reopen-chat-and-visualization) with different labels, I can attach the saved exploration. Its files are then available to Python for that turn. A verified causal result gives Chat aggregate evidence for discussion. Attaching it does not authorize a new analysis.

For a new question I can choose **Apply question** directly. In **Update context** mode the model can also propose a correction to a study fact. I have to apply it before it changes the pack. That separate action matters when I want to explore a hypothetical without changing the study record.

### 3. Let Design investigate before anyone estimates the effect

Selecting **Start Analysis** authorizes work on the displayed dataset, Context Pack and question. When live execution is enabled, the screen tells the analyst that verified code can run without another prompt.

[Design](../backend/analysis_run/design.py) reviews the column inventory, reads specific records and proposes the population, comparison, estimator, uncertainty calculation and rules for withholding results. A separate reviewer can challenge a premise or request another read from the frozen pack. The model receives no raw study rows. Where the analyst has reviewed the timing, the system can supply [limited checks of earlier periods](context-slice.md#reviewed-timing). The agent can state a necessary assumption and explain what depends on it. It cannot fetch new sources during a run. If the frozen evidence cannot support the comparison, it can stop with a reason.

I use models for decisions that depend on meaning and code for checks I can state precisely. A question about a 2006 law and a claim that employment rose by seven percent both contain numbers. Only the second gives away a finding. An [isolated model review](../backend/analysis_run/design_evidence.py) judges each passage. Code verifies that every supplied item has exactly one decision and passes along only the text explicitly cleared for Design. The model can still miss a disclosure.

For Cookie Cats, the accepted design kept original assignment and all players. The calculation used player ID, assigned gate and day-seven return. It had no use for `rounds`, which the gate itself could influence.

In the [Run Inspector](../web/src/features/analysis-run/workspace.tsx), **Policy** shows the choices and assumptions, **Evidence** lets me check their sources, and **Events** shows how the run progressed. I can check the population before deciding what weight to give the result.

[![The inspector shows the frozen population, comparison, method and confidence interval procedure.](images/gate-design.png)](images/gate-design.png)

### 4. Give Coding a role on both sides of the freeze

**Before the freeze**, Coding reads the draft against the available scientific libraries and reconstructs every operation. It can send a missing choice back for reconsideration. Design can revise the affected choices and send them back through review once. An unresolved gap stops the run. This is where the election bandwidth belonged.

**After the freeze**, [Coding](../backend/analysis_run/coding_author.py) writes Python for the accepted policy. A separate call supplies a reference calculation. Synthetic cases exercise successful estimates and required failures. The [verifier](../backend/integration/experiment_program_runtime.py) compares checks and results inside a network-disabled Docker sandbox. Coding can repair an implementation against the fixed reference. A scientific change requires a new run.

The worker checks that the approved program, data selection, policy and runtime match the verification record before releasing the selected columns. It saves the result in private storage, verifies its identity and checks authorization again before publication. The [recovery tests](../tests/test_experiment_live.py) cover an interruption between calculation and publication.

This limits **p-hacking** within a run. A disappointing estimate cannot send the agent back to choose a more favorable population or method. Someone could still explore the data beforehand or run several analyses and report only one. The product cannot guarantee honest reporting across runs.

### 5. Explain a withheld result

Suppose a study asks about visits and orders. One group has no recorded orders. The system can report visits alone only if the frozen design already says why they stand alone and the [dependency checks](../backend/analysis_run/policy_validation.py) agree. A failed shared identity check blocks both. The operator sees the reason for withholding orders instead of a fabricated zero.

[Partial result tests](../tests/test_partial_release.py) · [Full architecture](architecture.md) · [Design and Coding contract](experiment-design-handoff.md)

## Checking the retention result

I wanted a reader to be able to check what the agent reported with a calculator. I counted returns directly from the study file.

| Assigned gate | Players | Returned on day seven | Retention |
| --- | ---: | ---: | ---: |
| Level 30 | 44,700 | 8,502 | 19.02% |
| Level 40 | 45,489 | 8,279 | 18.20% |

The difference was `100 × (8279 / 45489 − 8502 / 44700)`, or **−0.82 percentage points**. The group counts also reproduced the regression's HC2 robust standard error of 0.259 percentage points. The 95% confidence interval was **−1.33 to −0.31 percentage points**.

That check answers the arithmetic question. The choice to count all 90,189 assigned players, including the 3,994 with zero recorded rounds, answers a different one. I wanted to know what happened when the game *assigned* a later gate. I would have changed the question by selecting players based on how much they played afterward.

## What the model calls cost in tokens

I added up the provider's usage records for the Cookie Cats walkthrough. These are measurements for **one Gemini 3.8 Flash analysis** starting with the prepared pack. They exclude source preparation, Chat and follow-up discussion. The counts include repeated input across calls.

| Work | Calls | Input | Output | Reasoning | Total tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Screen inputs and review columns | 3 | 2,530 | 471 | 1,065 | 4,066 |
| Plan the work, propose the study and challenge the design | 5 | 41,811 | 5,607 | 6,139 | 53,557 |
| Have Coding review the plan before freezing it | 1 | 4,604 | 297 | 1,009 | 5,910 |
| Write the program, reference and synthetic cases | 3 | 15,894 | 2,806 | 9,029 | 27,729 |
| **Total** | **12** | **64,839** | **9,181** | **17,242** | **91,262** |

Planning and scientific review used nearly 59% of the tokens. When I look for ways to reduce that cost, I start with repeated input and bookkeeping. The application already knows which columns the model has seen and where the next page starts. Keeping that work in code leaves the model room to challenge an assumption.

### How I handle wide tables

Suppose a survey score appears near the start of a table and the date of the survey appears near the end. If the survey came after someone joined a program, the program itself could have changed the score. Treating it as a baseline characteristic could distort the comparison. The columns might be dozens of fields apart.

I’m trying to balance how much the model sees in one call with how much it remembers across calls. Sending every definition repeatedly costs tokens. Reviewing each batch in isolation risks losing the connection between score and date.

1. **Track coverage in code.** [Design](../backend/analysis_run/design.py) reviews up to 32 column records at a time. The application checks the column IDs against the frozen inventory and rejects skipped or duplicate entries.
2. **Carry useful questions forward.** A [working summary](../backend/analysis_run/design_synthesis.py) holds up to 12 findings or open questions within 8 KiB. A later batch can challenge a finding about timing. The summary keeps the challenge with the finding it refers to.
3. **Keep the source available.** Design can [read the exact records](analysis-run-evidence.md#launch-and-evidence-handoff) from the frozen Context Pack. That helps if the agent recognizes a gap. It may still overlook the need to check when the survey happened.

In a separate 61-column observational study, the two reviews covered **32 and 29 columns** and used **6,571 and 6,593 total tokens**. Those figures cover the column reviews alone. The [default upload limit](../backend/config.py) is 200 columns. A [test with a simulated model](../tests/test_experiment_handoff.py) raises it to 2,000 to check that each column appears once. That test says nothing about how well a live model would reason over 2,000 columns.

## What the ten studies showed

I ran two full trials with the same [ten questions, source notes and table checksums](../tests/fixtures/causal-studies.json). I recorded three outcomes separately.

1. **Publication.** Did the application release an estimate, withhold it or stop before accepting a design?
2. **Numerical replay.** After publication, did the separate program agree on every result and diagnostic using both the original and reversed row order? The normal application checks synthetic cases before it runs on the study data. This extra replay was part of the evaluation.
3. **Scientific review.** A fresh, blinded model call graded the target, justification for the comparison, choices fixed in advance, uncertainty and study-specific requirements. The author and grader used the same model family, so they could miss the same thing.

| Saved live trial | Publication | Numerical replay | All five scientific criteria met |
| --- | --- | --- | --- |
| First | 9 published. California stopped over who belonged in the study. | 7 of 9 matched. Elections and the observational study had matching estimates but different diagnostic conclusions. | 9 of 9 accepted designs. California had no accepted design to grade. |
| Second | 9 published. The observational study withheld its estimate. | 9 of 9 matched. Both programs also reported that the required overlap model failed to fit in the withheld study. | 8 of 10 designs. Elections and Sicily each scored 3 out of 5. |

The second trial required Coding to spell out the diagnostics. Several things changed between trials, so I cannot attribute the improvement to that change alone. I also kept the withheld study out of the count of reproduced estimates.

**Two follow-ups tested the scientific objections.** The election analysis needed to allow for related races within a state. In Sicily, the policy started in January. A normal winter increase could look like a policy effect. I ran the election study again with uncertainty clustered by state and the Sicily study with seasonal cycles in the model. Each scored five out of five and reproduced the calculations. I kept the original scores above.

I used these studies while developing the system. The scores describe performance on familiar cases and cannot predict how often it will succeed on a new study.

The [local replay instructions](verification.md#replay-the-ten-study-inputs) cover upload, input identity, reopening and queueing. That check stops before the model runs. The [input tests](../tests/test_design_admission.py) and [scientific review tests](../tests/test_experiment_scientific_seal.py) exercise specific decisions at those boundaries.

## Why I needed to be the subject matter expert

In a separate audit of a seat belt study, I found a problem in a design the model reviewer had scored five out of five. The formula selected every field starting with `month_`. It picked up a unique `month_id` along with the intended seasonal indicators.

I checked whether there was any information left to estimate the law's effect. There were 61 months. The controls alone had rank 61. Adding the indicator for the law left the rank at 61. The controls could already reproduce the entire pattern of when the law was in force. The design could not separate the law from the calendar.

That is why I chose a field I knew. My most useful contribution was knowing which question to ask when the software and the reviewer appeared to agree. In another field, I would start by learning how people doing the work spot a plausible mistake and building the first tests with them.

## What I still need to learn

I want to know when the extra review catches a scientific mistake and when it just repeats the same assumption. I also want to see which evidence drops out of a wide table summary and how often people have to reattach a chart to make a follow-up clear.

For the next change, I’ll start with a trace, locate the first decision that went wrong and try the smallest fix I can test. Then I’ll replay the failure, a nearby valid case the change might block and the wider suite. I’ll need fresh studies as well. The familiar ones have already shaped the system.

[Project overview](../README.md) · [Engineering decisions](engineering-decisions.md) · [Verification guide](verification.md)
