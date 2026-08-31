# Causal Workspace

Causal Workspace is a web app for analysts who want to use AI to investigate cause and effect. You review the evidence, choose the question and decide when to run the analysis. The agent proposes a study design, writes Python and tests it. You can inspect which people it included, which assumptions it made and why it reported or withheld an estimate.

[Engineering case study](docs/engineering-case-study.md) · [Screenshots](docs/screenshots.md) · [Current status](#current-status) · [Run locally](#try-it-locally)

## Why I built it

My design principle for this AI engineering project was simple. **People should control the decisions that matter and see enough evidence to decide whether they trust the answer.**

I was working alone, so I needed a problem where I could be the subject matter expert. A probabilistic model can produce convincing code for the wrong comparison. My background in statistics let me recognize that mistake, explain why it mattered and turn it into a test.

## A real analysis of player retention

In the [Cookie Cats experiment](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing), new players were randomly assigned a progression gate at level 30 or 40. Did moving the gate later change how many came back on day seven?

[![The applied question, dataset version, reviewed Context Pack and Start Analysis control in Chat.](docs/images/gate-question.png)](docs/images/gate-question.png)

**Would you drop the 3,994 players who recorded zero rounds?** The game counted rounds for 14 days, even past the day-seven outcome. Filtering on play could change the groups we were comparing.

The agent kept all **90,189 assigned players**. Day-seven retention was 19.02% at level 30 and 18.20% at level 40. The estimated effect was **0.82 percentage points lower** at level 40, with a 95% confidence interval from 0.31 to 1.33 points lower.

[![The saved retention result, its uncertainty and both data checks, with an option to discuss it in Chat.](docs/images/gate-result.png)](docs/images/gate-result.png)

I could check the [frozen design](docs/images/gate-design.png) and reproduce the arithmetic from the [group counts](docs/engineering-case-study.md#checking-the-retention-result). Whether the result supports a causal claim still depends on the assignment and measurement records.

## What I learned

**Read the trace before adding a rule.** In an [election study](docs/engineering-case-study.md#the-election-trace), two programs agreed on the estimate and disagreed about whether races clustered unusually close to a tie. The trace showed that the design left each programmer to decide what counted as “close.”

That’s why Coding checks the plan for missing decisions while Design can still revise it. The system then freezes the population, method and reporting rules before the agent sees the estimated effect. This limits **p-hacking** within a run. A person could still run several analyses and selectively report one.

## Current status

| Area | Where it stands |
| --- | --- |
| Local workflow | Upload a CSV, review sources, apply a question in Chat and start an analysis. You can [inspect the design and verification checks](docs/engineering-case-study.md#how-one-study-moves-through-the-system), reopen results and attach them to a follow-up question. |
| Evaluation | In the [second ten-study trial](docs/engineering-case-study.md#what-the-ten-studies-showed), a separate calculation reproduced all nine published results. One estimate was withheld. Eight designs passed every scientific criterion. |
| Deployment | I tested the app locally. Cloud deployment and gVisor isolation remain unverified. |

## Try it locally

Follow [local setup](docs/operations.md#configure-the-local-installation) and [start the development processes](docs/operations.md#start-development-processes). You can upload the [sample CSV](examples/sample.csv) and inspect it without a model. Full analysis requires Vertex AI, a background worker and an enforcing Docker sandbox. Check the [execution settings](docs/operations.md#configuration-reference) and [data sent to external services](docs/security.md#external-data-transfer) before using private data.

[User guide](docs/user-guide.md) · [System architecture](docs/architecture.md) · [Verification](docs/verification.md) · [All documentation](docs/README.md)
