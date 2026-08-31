# Causal Workspace

**How much of a causal analysis can I hand to an AI agent while keeping the analyst in control?** Causal Workspace is my working prototype for exploring that question.

You review the data and study notes, ask a question in Chat and decide when to start. The agent proposes a comparison, writes Python and tests it. You can inspect its assumptions and see why it reported or withheld an estimate.

[Engineering case study](docs/engineering-case-study.md) · [Screenshots](docs/screenshots.md) · [Current status](#current-status) · [Run locally](#try-it-locally)

## Why I chose causal inference

I wanted to learn AI engineering by building something I could judge for myself. Working alone meant being my own subject matter expert. My statistics background helped me spot when a reasonable-looking line of Python changed the question being answered.

I want the person who knows the study to **control the decisions that matter and see enough evidence to decide whether they trust the answer.**

## A real analysis of player retention

In the [Cookie Cats experiment](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing), new players were randomly assigned a progression gate at level 30 or 40. Did moving the gate later change how many came back on day seven?

[![The applied question, dataset version, reviewed Context Pack and Start Analysis control in Chat.](docs/images/gate-question.png)](docs/images/gate-question.png)

**Would you drop the 3,994 players who recorded zero rounds?** The game counted rounds for 14 days, even past the day-seven outcome. Filtering on play could change the groups we were comparing.

The agent kept all **90,189 assigned players**. Day-seven retention was 19.02% at level 30 and 18.20% at level 40. The estimated effect was **0.82 percentage points lower** at level 40, with a 95% confidence interval from 0.31 to 1.33 points lower.

[![The saved retention result, its uncertainty and both data checks, with an option to discuss it in Chat.](docs/images/gate-result.png)](docs/images/gate-result.png)

I could check the [frozen design](docs/images/gate-design.png) and reproduce the arithmetic from the [group counts](docs/engineering-case-study.md#checking-the-retention-result). Whether the result supports a causal claim still depends on the assignment and measurement records.

## What I had to figure out along the way

**What does a column mean?** The header `rounds` leaves out the 14-day window. The [Context Pack](docs/screenshots.md#3-read-the-supporting-source) lets you check the agent’s interpretation against the source, correct it and reuse that work for another question.

**What happens when the table gets wide?** In one [61-column study](docs/engineering-case-study.md#how-i-handle-wide-tables), the agent reviewed 32 columns, then 29. I added a running summary so later evidence could challenge earlier assumptions. I’m still testing what gets lost.

**What does “that chart” mean three turns later?** Chat remembers the conversation. To reuse a calculation, select **Use in follow-up** on the [saved chart](docs/screenshots.md#4-reopen-chat-and-visualization). That extra click makes it clear which files the agent can use for this message.

## How tracing changed my approach

In an [election study](docs/engineering-case-study.md#the-election-trace), two programs agreed on the estimate but disagreed about whether races clustered unusually close to a tie. Tracing the calculations back to the instructions showed me I’d left each program to decide what counted as “close.”

Tracing became essential. I learned to ask what I’d given the model to work with before adding another rule. When it repeated one citation 723 times, I found I’d given it bookkeeping the application could do. I [simplified the tool](docs/engineering-case-study.md#what-a-trace-taught-me-about-tool-design).

For the election problem, I changed the [handoff between Design and Coding](docs/engineering-case-study.md#how-one-study-moves-through-the-system). Coding flags ambiguous choices while Design can still revise the plan. I’m still testing that division of work. To limit **p-hacking** within a run, the app freezes the population, method and reporting rules before the agent sees the estimate.

## Current status

| Area | Where it stands |
| --- | --- |
| Evaluation | In the [second ten-study trial](docs/engineering-case-study.md#what-the-ten-studies-showed), a separate calculation reproduced all nine published results. One estimate was withheld. Review still found problems in two designs. I don’t know yet how well this generalizes to new studies. |
| Observability | I can inspect saved decisions, checks and failures. Following individual model calls across a whole run still takes [extra instrumentation](docs/engineering-case-study.md#what-i-can-see-in-a-run). |
| Deployment | The prototype runs locally. Cloud deployment and gVisor isolation remain unverified. |

## Try it locally

Follow [local setup](docs/operations.md#configure-the-local-installation) and [start the development processes](docs/operations.md#start-development-processes). You can upload the [sample CSV](examples/sample.csv) and inspect it without a model. Full analysis requires Vertex AI, a background worker and an enforcing Docker sandbox. Check the [execution settings](docs/operations.md#configuration-reference) and [data sent to external services](docs/security.md#external-data-transfer) before using private data.

[User guide](docs/user-guide.md) · [System architecture](docs/architecture.md) · [Verification](docs/verification.md) · [All documentation](docs/README.md)
