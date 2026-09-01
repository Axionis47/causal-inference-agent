# How I decide what to let an AI agent do

Two programs gave me the same estimate for an election study. One warned that something looked unusual about the races near a tie. The other said the check passed. If I’d tested only the final number, I’d have counted the run as a success.

## The election trace

I wanted to know whether narrowly winning a US Senate race affected the party’s vote share the next time the seat came up. The comparison depended on races just above and below a tie being similar. A suspicious pileup on one side would give me a reason to question it.

I worked back from the conflicting checks to the generated Python, the separate calculation and finally the instructions both had received. I’d asked for a check around zero without saying how close to zero to look.

| Choice | Generated program | Separate calculation |
| --- | ---: | ---: |
| Races in the main estimate | 451 | 451 |
| Distance from a tie for the estimate | 10 points | 10 points |
| Approximate bandwidth for the check | 8.71 points | 73.97 points |
| Conclusion | Flagged | Passed |

I reconstructed those bandwidths from the saved formulas and 1,297 races with complete inputs. The programs also grouped margins differently. The trace explained how they disagreed. It couldn’t tell me which diagnostic to trust.

I used to respond to failures like this by adding a specialized tool. That worked for the study in front of me, but a new comparison often meant redesigning both the tool and the sequence of calls. Here the missing decision belonged to the study design. I gave the coding agent a chance to point that out **before the design becomes final**. The application can check that Coding reviewed every diagnostic. Deciding whether a particular bandwidth makes scientific sense still takes judgment.

## When I removed work from the model

Another trace showed the same citation repeated 723 times. I’d asked the agent to return a source and category for evidence the application could already identify. The reply hit the output limit at 64,601 tokens.

I changed the tool to accept a reference and a note. Code looked up the metadata and checked for duplicates. A replay of that one prompt returned four operations and five references in 689 output tokens. That measured one interaction. It told me nothing about the quality of the eventual study.

These failures changed how I build the harness. I look for the first decision that went wrong, try the smallest change I can justify and check whether it also blocks a valid case.

## How one study moves through the system

I’m testing two agents, each with a harness that controls what it can see and do. **Design** decides how to answer a question. **Coding** challenges the plan and implements it. I keep authority over data access and publication in the application because those rules have to hold even when the agent changes its approach.

```mermaid
flowchart TD
    A["Analyst selects a question, dataset and reviewed Context Pack"] --> B["Start Analysis"]
    B --> C["Design proposes a study and gets a scientific review"]
    C --> D["Coding explains how to implement each step"]
    D -->|Missing choice| C
    D -->|Accepted| E["Freeze design and reporting rules"]
    E --> F["Write Python and verify it on synthetic cases"]
    F -->|Verified and authorized| G["Run on selected columns"]
    G --> H["Publish results or explain what was withheld"]
```

### What reaches the agent

A CSV header like `rounds` tells me very little. The definition that mattered in the Cookie Cats study was that the count covered 14 days after assignment. Excluding people who played zero rounds would select on behavior the game could have influenced.

To build a Context Pack, the worker sends stable column IDs and numbered source lines to the model. The model drafts claims about the dataset, columns and relationships. Code matches each citation to the original passage. A separate assessment looks for missing or unsupported claims, with up to four calls in total for drafting, correction and review.

The analyst can read the quote, edit the claim, withdraw it or leave it unresolved. Saving creates a revision. I put the pack beside Chat so the analyst can check the source while framing the question. For the retention run I started with a prepared pack and kept the grading rule about retaining all assigned players out of the prompt.

<details>
<summary>Inspect a source citation in a synthetic study</summary>

![The reviewer can check a claim against the highlighted source passage about assignment.](images/03-source-citation.png)

</details>

### How Chat remembers a study

LangGraph interprets each message, runs an exploration if requested and composes a checked reply. A checkpoint records where the worker stopped. PostgreSQL stores the conversation and completed calls so an interrupted turn can reuse work.

I separate **what was said** from **which evidence to use**. If I ask for a chart, Python runs in a sandbox and the model inspects the rendered figure. Three turns later, Chat still has the discussion. To relabel that exact chart, I select **Use in follow-up**. That gives Python the saved files for one message.

Attaching a published result works similarly. The worker checks the saved design and result against their checksums and supplies the estimates and checks for discussion. A follow-up grants no permission to run a new analysis. I can apply another question to the same pack without changing earlier runs.

### What freezes and why

**Start Analysis** authorizes work on the versions I see. FastAPI checks the selection under a conversation lock. A conflicting edit in another tab stops the launch. PostgreSQL saves the run and queues its first job in one transaction. A Procrastinate worker continues if I close the browser.

Design can read the frozen evidence, state assumptions or stop if the comparison is unsupported. It gets no raw rows and cannot fetch new sources. An isolated model review screens text for leaked findings. Code verifies that every item received a decision, but the reviewer can still miss a disclosure.

Coding explains each proposed operation. If it finds a missing choice, Design can revise once. An unresolved gap stops the run. Otherwise the app freezes the population, estimator, uncertainty calculation and reporting rules.

![The frozen retention design lists the population, both gates, the seven-day outcome and how uncertainty is calculated.](images/gate-design.png)

Coding now writes Python. A separate model call supplies a reference calculation. A network-disabled Docker runner compares the programs on synthetic successes and required failures. Coding can repair its implementation against that reference. A scientific change requires a new run.

With live execution enabled, verified code can run on the selected columns without another approval. Freezing the method before the agent sees the target estimate limits **p-hacking** within a run. Someone can still explore the data beforehand or selectively report one of several runs.

Suppose a study asks about visits and orders. If the orders check fails, the app can release visits alone only when the frozen design allows it and the dependency checks agree. A failed shared identity check blocks both. The inspector shows why each affected result was withheld.

## What I can see and what it costs

The retention journal had 23 events. Event 14 froze the design, 18 recorded verification and 23 published the result. I checked the arithmetic directly. Of 44,700 players assigned level 30, 8,502 returned. Of 45,489 assigned level 40, 8,279 returned. The difference was `100 × (8279 / 45489 − 8502 / 44700)`, or **−0.82 percentage points**.

To see what Gemini 3.8 Flash actually received, I added a recorder during evaluation. These are provider counts for that one run, including repeated inputs. They exclude pack preparation, Chat and follow-ups.

| Step | Calls | Input | Output | Reasoning | Total tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Screen inputs and review columns | 3 | 2,530 | 471 | 1,065 | 4,066 |
| Plan and review the study | 5 | 41,811 | 5,607 | 6,139 | 53,557 |
| Review implementation before freezing | 1 | 4,604 | 297 | 1,009 | 5,910 |
| Write code, reference and test cases | 3 | 15,894 | 2,806 | 9,029 | 27,729 |
| **Total** | **12** | **64,839** | **9,181** | **17,242** | **91,262** |

Planning and scientific review used nearly 59% of the tokens. I want to know when another review earns its cost. The app saves decisions, checks and failures. LangSmith tracing is optional. I still can’t reliably follow every retry, tool call and release decision in one trace.

### Wide tables

A survey score and its measurement date may be dozens of columns apart. If the survey happened after treatment, treating that score as a baseline characteristic could bias the comparison. Sending every definition repeatedly is expensive. Reviewing batches independently risks missing the connection.

Design reads up to 32 columns at once. Code checks every column ID for omissions and duplicates. A summary carries up to 12 findings or questions within 8 KiB between batches. The agent can reopen exact records if it notices a gap.

In a separate 61-column study the two reviews covered 32 and 29 columns and used 6,571 and 6,593 tokens respectively. I can verify coverage. I can’t yet tell how often an important relationship disappears from the summary.

## What the ten studies showed

I ran two trials on the same [ten study questions and grading criteria](../tests/fixtures/causal-studies.json). After publication I ran a separate calculation twice, once in the original row order and once in reverse. Every estimate and diagnostic had to match. A fresh, blinded model call separately assessed the target, comparison, decisions fixed in advance, uncertainty and study-specific requirements.

| Trial | Published | Replayed successfully | Met all five scientific criteria |
| --- | ---: | ---: | ---: |
| First | 9 of 10 | 7 of 9 | 9 of 9 accepted designs |
| Second | 9 of 10 | 9 of 9 | 8 of 10 accepted designs |

In the first trial, California stopped before the design was accepted. In the second, the observational study withheld its estimate because the required overlap model failed to fit. I excluded it from the count of reproduced estimates. Several things changed between trials, so I can’t isolate the effect of the new Coding review.

The second trial reproduced the election calculation but treated recurring races as independent. In Sicily, a winter increase could look like a January policy effect. Follow-ups accounted for clustering by state and seasonality respectively. Both passed all five criteria. The table keeps the original scores.

## Where I still need judgment

The author and grader used the same model family. In a separate seat belt study, the reviewer gave a design five out of five. I noticed that selecting every field starting with `month_` included a unique `month_id` alongside the seasonal indicators. The controls already had rank 61 across 61 months. Adding the law indicator left the rank at 61. There was no variation left to separate the law from the calendar.

That’s why I chose a subject I knew. These ten studies shaped the tools, so I need fresh cases to judge generalization. I also want to see whether another analyst can find a bad population rule, trace it to the source and challenge it without my help.
