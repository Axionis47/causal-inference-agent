# Causal Workspace

**Causal Workspace is a work in progress.** I’m building this prototype to explore how much of a causal analysis I can hand to an AI agent while keeping the analyst in control.

I can upload a CSV, review the study notes and ask a question in Chat. The agent proposes a comparison, writes Python and tests it. I’m still figuring out how to make its decisions easy to question.

[Engineering case study](docs/engineering-case-study.md) · [Screenshots](docs/screenshots.md) · [Current status](#current-status) · [Run locally](#try-it-locally)

## Why I chose causal inference

I wanted to learn AI engineering by building something I could judge for myself. Working alone meant being my own subject matter expert. My statistics background helped me spot when a reasonable-looking line of Python changed the question being answered.

My goal is to give someone who knows the study enough control and evidence to decide **when to trust the answer and when to challenge it.**

## A real analysis of player retention

In the [Cookie Cats experiment](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing), new players were randomly assigned a progression gate at level 30 or 40. Did moving the gate later change how many came back on day seven?

[![The applied question, dataset version, reviewed Context Pack and Start Analysis control in Chat.](docs/images/gate-question.png)](docs/images/gate-question.png)

**Would you drop the 3,994 players who recorded zero rounds?** The game counted rounds for 14 days, even past the day-seven outcome. Filtering on play could change the groups we were comparing.

The agent kept all **90,189 assigned players**. Day-seven retention was 19.02% at level 30 and 18.20% at level 40. The estimated effect was **0.82 percentage points lower** at level 40, with a 95% confidence interval from 0.31 to 1.33 points lower.

[![The saved retention result, its uncertainty and both data checks, with an option to discuss it in Chat.](docs/images/gate-result.png)](docs/images/gate-result.png)

I could check the [frozen design](docs/images/gate-design.png) and reproduce the arithmetic from the [group counts](docs/engineering-case-study.md#checking-the-retention-result). The harder test is whether another analyst would notice if the agent had quietly left those players out. I haven’t established that yet.

## Questions guiding the design

**Who decides what to analyze?** The analyst checks the [Context Pack](docs/screenshots.md#3-read-the-supporting-source) against the sources, corrects it, sets the question and starts the run. The agent proposes the method. With live execution enabled, verified code can run without a second approval.

**Can the analyst see why a decision was made?** In the [Run Inspector](docs/user-guide.md#start-and-inspect-analysis), you can check who counted, follow a claim back to its source and see which checks failed. I’m still working out which decisions need to be visible up front.

**What gets lost in a wide table?** A survey score may look like a baseline measurement until a column much farther along reveals when the survey happened. Repeating every definition on every call costs tokens. In one [61-column study](docs/engineering-case-study.md#how-i-handle-wide-tables), the agent reviewed 32 columns, then 29. It carried a short summary forward and could reopen the source records. I can check that it covered every column. It can still miss a relationship between them.

**What does “that chart” mean three turns later?** Chat keeps the conversation. I ask the analyst to [attach the saved chart](docs/screenshots.md#4-reopen-chat-and-visualization) when they want to reuse its files. It takes an extra click to make the choice explicit.

## How tracing changed my approach

In an [election study](docs/engineering-case-study.md#the-election-trace), two programs agreed on the estimate but disagreed about whether races clustered unusually close to a tie. The trace showed I’d left each program to decide what counted as “close.”

I changed the [handoff between Design and Coding](docs/engineering-case-study.md#how-one-study-moves-through-the-system). Coding now flags ambiguous choices while Design can still revise the plan. I’m still testing that division of work. To limit **p-hacking** within a run, the app freezes the population, method and reporting rules before the agent sees the estimate.

Tracing also showed me when to simplify a tool. After one response repeated the same citation 723 times, I [moved the bookkeeping into code](docs/engineering-case-study.md#what-a-trace-taught-me-about-tool-design).

## Current status

| Area | Where it stands |
| --- | --- |
| Evaluation | In the [second trial on ten familiar studies](docs/engineering-case-study.md#what-the-ten-studies-showed), a separate calculation reproduced all nine published results. One estimate was withheld. Review still found problems in two designs. Performance on new studies remains an open question. |
| Observability | I can inspect saved decisions, checks and failures. Following individual model calls across a whole run still takes [extra instrumentation](docs/engineering-case-study.md#what-i-can-see-in-a-run). |
| Deployment | The prototype runs locally. Cloud deployment and gVisor isolation remain unverified. |

## Try it locally

Follow [local setup](docs/operations.md#configure-the-local-installation) and [start the development processes](docs/operations.md#start-development-processes). You can upload the [sample CSV](examples/sample.csv) and inspect it without a model. Full analysis requires Vertex AI, a background worker and an enforcing Docker sandbox. Check the [execution settings](docs/operations.md#configuration-reference) and [data sent to external services](docs/security.md#external-data-transfer) before using private data.

[User guide](docs/user-guide.md) · [System architecture](docs/architecture.md) · [Verification](docs/verification.md) · [All documentation](docs/README.md)
