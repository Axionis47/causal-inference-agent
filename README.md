# Causal Workspace

My guiding design principle is that **people should stay in control of the decisions that matter and have the evidence to decide whether to trust an AI’s answer.**

Causal Workspace is my end-to-end AI engineering project. I built a web app where you choose the causal question, review the study evidence, and decide when to start. The AI analyst proposes a design, writes Python, and tests it before estimating the effect.

If the app tells you a change hurt player retention, you should be able to check who counted as a player, when that decision was made, and what would have stopped the app from reporting the number. I designed the interface, agent workflow, execution environment, and evaluations around those questions.

[See the app](docs/screenshots.md) · [System architecture](#system-architecture) · [A real analysis](#a-real-analysis-of-player-retention) · [What I learned](#what-i-learned) · [Try it locally](#try-it-locally)

## Why I chose causal inference

**I needed a subject matter expert. I was building this on my own, so that had to be me.**

I believe building reliable tools with probabilistic models takes real subject matter expertise. A model can write code that runs, produce a precise estimate, and give a convincing explanation for the wrong comparison. Someone has to recognize the mistake, explain why it matters, and decide how the product should handle it.

My background in statistics gave me a place to start. In causal inference, I could look at an apparently harmless line of data cleaning and ask whether it changed the question we were answering. I could also turn that concern into a test for the agent.

Working solo taught me how easily an assumption I make in the code can slip into my tests. In a new field, I’d start by learning how people doing the work spot mistakes. Then I’d build the first tests with them.

## How I kept the user in control

I put the review step where the person who knows the study can make the biggest difference. They might spot immediately that “rounds played” includes activity after the outcome was measured. That same detail is easy to miss in a hundred lines of generated Python.

The user checks definitions against source notes in a [Context Pack](docs/context-slice.md), chooses a question in [Chat](docs/user-guide.md#apply-a-causal-question), and selects **Start Analysis**. From there, the agent can choose a method and implement it. The user can inspect the assumptions, evidence, and checks behind the result.

I also wanted a failed analysis to be useful. Suppose a study asks about visits and orders, but one group has no order records. The app explains why it withheld the effect on orders. It can still report visits only if the design established in advance that visits stand alone. A [failed shared check](tests/test_partial_release.py) blocks both.

## System architecture

I split the system around two questions. **Who can change the study? Which code can use the data?** Those decisions belong in the application, where I can enforce and test them even when the model gives a different answer on its next call.

```mermaid
flowchart LR
    UI["React workspace"] <--> API["FastAPI"]
    API <--> DB[("PostgreSQL")]
    API <--> Files["Private file store"]
    DB <--> Worker["Python worker"]
    Files <--> Worker
    Worker <--> Model["Vertex AI"]
    Worker <--> Sandbox["Docker sandbox"]
```

**Chat stays editable while a run keeps its original inputs.** I versioned the question separately from the evidence so users can ask about a different outcome without reviewing the same notes twice. When they click **Start Analysis**, [FastAPI checks the selection](backend/analysis_run/application.py) against what they saw. If another tab changed it, the launch stops. Otherwise the run keeps the exact question, pack, and dataset versions.

**The analysis can outlast the browser session.** FastAPI saves the run and [queues its first job](backend/integration/analysis_run.py) in one PostgreSQL transaction. That prevents a crash between those writes from leaving a run with no job. Procrastinate delivers the job to a Python worker. The [React and TypeScript interface](web/src/lib/api/progress.ts) follows saved progress, so closing the tab leaves the analysis running.

**Design settles the scientific choices before Coding implements them.** To limit p-hacking, I split the worker’s model calls into stages. Design proposes a comparison, a reviewer challenges the assumptions, and Coding flags any choices it would have to guess. None of those calls receives study rows. The [agreed design](docs/experiment-design-handoff.md) fixes the population, method, uncertainty calculation, and failure rules before the run estimates the effect. Changing the procedure requires a new run, though users can still cherry-pick across runs.

**The sandbox controls where generated Python runs. The worker controls what it sees.** A Docker sandbox with networking disabled first runs the program and a [separate calculation](backend/integration/experiment_program_runtime.py) on synthetic cases. Before releasing any study data, the worker checks that the program, design, and runtime still match what passed verification. In the retention study below, it supplied only player ID, assigned gate, and day-seven return. The program never received rounds played.

**Finishing a calculation and publishing it are separate steps.** The worker saves the result in private file storage and records its checksum in PostgreSQL. If the worker stops before publication, it can [recover the result](tests/test_experiment_live.py) without repeating the calculation. It checks authorization again before publishing. When Chat reopens that result, the API verifies the saved file against its checksum.

I accepted extra model calls and a longer wait for an estimate so someone reviewing a surprising result can trace it back to a specific decision.

[Architecture and component ownership](docs/architecture.md) · [Chat workflow in LangGraph](backend/chat/graph.py) · [Engineering decisions](docs/engineering-decisions.md) · [Execution and publication](docs/experiment-live-results.md)

## A real analysis of player retention

In the [Cookie Cats experiment](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing), new players were randomly assigned to a version of the game with a progression gate at level 30 or level 40. I wanted to know whether moving the gate later made players more likely to return seven days after installation.

[![The question I applied in Chat, alongside the dataset and Context Pack revisions used for the run.](docs/images/gate-question.png)](docs/images/gate-question.png)

**Should players who never played a round count?** Here’s the tempting filter.

```python
active_players = players[players["rounds"] > 0]
```

The game assigned a version at installation. The `rounds` column counts play over the next **14 days**, a window that extends past the outcome I wanted to measure. The gate itself could influence how much people play. Filtering on rounds could undo the comparability that random assignment gave us.

I made [keeping every assigned player](tests/fixtures/causal-studies.json) one of the criteria I used to evaluate the agent. I left that criterion out of the prompt so the agent had to work it out from the question and the study notes.

In the [Run Inspector](docs/user-guide.md#start-and-inspect-analysis), I could see the choice the agent made. It compared players by their original assignment and left rounds played out of the calculation. The saved result accounted for **all 90,189 players**, including the 3,994 who played zero rounds.

<details>
<summary>See the population, comparison, and uncertainty calculation the agent committed to</summary>

[![The frozen design compares level 40 with level 30 using an unweighted difference in return rates, HC2 robust standard errors, and a 95% confidence interval.](docs/images/gate-design.png)](docs/images/gate-design.png)

</details>

| Assigned gate | Returned on day seven | Players assigned | Return rate |
| --- | ---: | ---: | ---: |
| Level 30 | 8,502 | 44,700 | 19.02% |
| Level 40 | 8,279 | 45,489 | 18.20% |

Players assigned to level 40 were **0.82 percentage points less likely to return**. That’s about eight fewer returning players per 1,000. The 95% confidence interval ranged from 0.31 to 1.33 percentage points lower.

[![The saved result reopened in Chat, with the estimate, confidence interval, and checks for player IDs, assignments, and outcomes.](docs/images/gate-result.png)](docs/images/gate-result.png)

I checked the estimate and standard error directly from the group counts. A separate implementation reproduced the result, including when I reversed the row order. Those checks tell me the arithmetic holds up. The causal interpretation still depends on the reported random assignment and reliable tracking of returns.

## What I learned

I wanted the same agent to handle different kinds of causal questions. I tested it on [ten studies](tests/fixtures/causal-studies.json), from randomized experiments to policy changes, close elections, and time series. I evaluated the scientific decisions separately from the numerical results. Two failures changed how I built the system.

**Matching estimates can hide a disagreement.** In an election study, two programs agreed on the main estimate but disagreed about whether races clustered unusually close to the cutoff. The design had left open how wide a window to examine. I changed [Coding review](backend/analysis_run/coding_instructions.py) to look for unresolved choices in diagnostics as well as in the main calculation.

**I was asking code to judge meaning.** A rule looking for numbers could flag “the effect of a 2006 law” and miss “employment rose by seven percent.” I moved that judgment to an isolated model. Code [checks that every passage gets one decision](tests/test_design_admission.py) and that each decision applies to the exact text reviewed. The model can still misread a passage.

In the first evaluation, only seven of the nine published results matched a separate calculation on every check. In the second, **all nine published results matched**, including their diagnostics. Both implementations withheld the tenth estimate when a required check for group overlap failed. Eight of the ten designs passed a blinded scientific review. The reviewer used the same model as the author, so they could share blind spots.

<details>
<summary>What changed after scientific review</summary>

The election study included multiple races in the same states. I revised the analysis to account for that dependence when calculating uncertainty. In Sicily, a policy began in January, so a recurring winter rise could look like a policy effect. The revised analysis modeled seasonal cycles directly. Both follow-up runs passed scientific review and numerical replay. I kept their results separate from the original scores.

[Evaluation and verification guide](docs/verification.md) · [Study inputs and review criteria](tests/fixtures/causal-studies.json)

</details>

## Try it locally

Follow the [local setup guide](docs/operations.md#configure-the-local-installation) and [container instructions](docs/operations.md#start-the-container-application). You can upload and inspect the [sample CSV](examples/sample.csv) without model credentials. Full analysis uses Vertex AI, a background worker, and a separate Docker sandbox.

[Evaluation guide](docs/verification.md) · [User guide](docs/user-guide.md) · [Documentation](docs/README.md)
