# Causal Workspace

**Causal Workspace is a work in progress.** I’m building a web app where an analyst sets a causal question and reviews the evidence. An AI agent proposes a comparison, writes Python and tests it. My goal is to help the analyst decide when to trust the answer and when to challenge it.

[Engineering case study](docs/engineering-case-study.md) · [Screenshots](docs/screenshots.md) · [Technology guide](docs/tech-stack.md) · [Current status](#current-status) · [Run locally](#try-it-locally)

## Tech stack

| Technology | How I use it |
| --- | --- |
| Gemini on Vertex AI | Propose a study, then write Python for the frozen design. |
| LangGraph, Procrastinate | LangGraph routes Chat and Design steps while Procrastinate queues jobs. |
| Python, FastAPI, Pydantic | Validate API requests and model responses against schemas. |
| PostgreSQL, SQLAlchemy | Save each run’s input versions and decisions for review. |
| Docker, NumPy, SciPy | Test code offline on synthetic cases before it can access study data. |
| React, TypeScript, TanStack | Show run progress and let analysts reopen the evidence. |

## What I learned from a brittle workflow

I kept building tools that worked well for the study in front of me. Change the comparison or add a second outcome, and I’d find myself adding another tool and redesigning the workflow around it.

I learned to separate the choices that vary by study from the rules I can enforce across studies. The agent can choose a method that fits the evidence. The application controls data access and enforces the [rules for reporting results](docs/engineering-case-study.md#5-explain-a-withheld-result).

**Now I read the trace before adding a rule.** Two failures led me in different directions.

- **I added a review.** In an [election study](docs/engineering-case-study.md#the-election-trace), two programs agreed on the estimate but disagreed about whether races clustered unusually close to a tie. I’d left “close” undefined. The coding agent now flags missing choices while the design can still change.
- **I simplified a tool.** One response repeated the same citation 723 times. I’d asked the model to label each citation with a source and category the application already knew. The failed response used 64,601 output tokens. After I [moved that work into code](docs/engineering-case-study.md#what-a-trace-taught-me-about-tool-design), a replay of that one prompt used 689.

I’m still testing the [split between Design and Coding](docs/engineering-case-study.md#how-one-study-moves-through-the-system). To limit **p-hacking** within a run, the app freezes the population, method and reporting rules before the agent sees the estimate.

## Why I chose causal inference

I wanted to learn AI engineering by building something I could judge for myself. Working alone meant being my own subject matter expert. My statistics background helped me spot when a single line of Python changed the question.

## A real analysis of player retention

In the [Cookie Cats experiment](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing), new players were randomly assigned a progression gate at level 30 or 40. Did moving the gate later change how many came back on day seven?

[![The applied question, dataset version, reviewed Context Pack and Start Analysis control in Chat.](docs/images/gate-question.png)](docs/images/gate-question.png)

**Would you drop the 3,994 players who recorded zero rounds?** The game counted rounds for 14 days, even past the day-seven outcome. Filtering on play could change the groups we were comparing.

The agent kept all **90,189 assigned players**. Day-seven retention was 19.02% at level 30 and 18.20% at level 40. The estimated effect was **0.82 percentage points lower** at level 40, with a 95% confidence interval from 0.31 to 1.33 points lower.

[![The saved retention result, its uncertainty and both data checks, with an option to discuss it in Chat.](docs/images/gate-result.png)](docs/images/gate-result.png)

I could inspect the [frozen design](docs/images/gate-design.png) and check the arithmetic from the [group counts](docs/engineering-case-study.md#checking-the-retention-result). Would another analyst notice if the agent quietly excluded the players with zero rounds? I haven’t tested that yet.

## Where the analyst needs visibility

**Who decides what to analyze?** The analyst checks the [Context Pack](docs/screenshots.md#3-read-the-supporting-source) against the sources and decides when to start. A new question can reuse the same pack. With live execution enabled, verified code can run without a second approval. The [Run Inspector](docs/user-guide.md#start-and-inspect-analysis) shows the assumptions, evidence and failed checks.

**What gets lost in a wide table?** A survey score and its date might be dozens of columns apart. In one [61-column study](docs/engineering-case-study.md#how-i-handle-wide-tables), the agent reviewed 32 columns, then 29, carrying a short summary forward. Code checks that it covered every column. The model can still miss how two columns relate.

**What does “that chart” mean three turns later?** Chat keeps the conversation. To reuse the underlying files, the analyst [attaches the saved chart](docs/screenshots.md#4-reopen-chat-and-visualization). That extra click makes the choice explicit.

## Current status

| Area | What I’ve checked and what’s still open |
| --- | --- |
| Evaluation | In the [second trial on ten familiar studies](docs/engineering-case-study.md#what-the-ten-studies-showed), a separate calculation reproduced all nine published results. One estimate was withheld. Scientific review still found problems in two designs. I need fresh studies to judge how well this generalizes. |
| Observability | The app saves decisions, checks and failures. LangSmith tracing is optional. Following every model call across a run still takes [extra instrumentation](docs/engineering-case-study.md#what-i-can-see-in-a-run). |
| Deployment | The prototype runs locally. Cloud deployment and gVisor isolation remain unverified. |

## Try it locally

Follow [local setup](docs/operations.md#configure-the-local-installation) and [start the development processes](docs/operations.md#start-development-processes). You can upload the [sample CSV](examples/sample.csv) and inspect it without a model. Full analysis requires Vertex AI, a background worker and an enforcing Docker sandbox. Check the [execution settings](docs/operations.md#configuration-reference) and [data sent to external services](docs/security.md#external-data-transfer) before using private data.

[User guide](docs/user-guide.md) · [System architecture](docs/architecture.md) · [Verification](docs/verification.md) · [All documentation](docs/README.md)
