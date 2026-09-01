# Causal Workspace

I’m building a **working prototype for causal analysis**. An analyst reviews the evidence and decides what to ask. An AI agent proposes a study, writes Python and tests it. The hardest part is helping the analyst spot a bad decision even when the numbers look right.

[Engineering case study](docs/engineering-case-study.md) · [Run locally](docs/tech-stack.md)

## Tech stack

| Technology | How I use it |
| --- | --- |
| Gemini on Vertex AI | Propose a study and write Python for the agreed design. |
| LangGraph, Procrastinate | LangGraph routes Chat and Design. Procrastinate queues jobs. |
| Python, FastAPI, Pydantic | Validate requests and model responses. |
| PostgreSQL, SQLAlchemy | Keep input versions, decisions and results together. |
| Docker, NumPy, SciPy | Test generated code on synthetic data in an isolated runner. |
| React, TypeScript, TanStack | Let analysts inspect sources, follow a run and reopen results. |

## Why I built it this way

Working alone, I needed a field where I could be my own subject matter expert. My statistics background gave me a way to challenge a plausible answer.

I started with specialized tools and a fixed sequence of steps. I thought that would make the agent reliable. It worked well on familiar studies, but adding a second outcome often meant building another tool and redesigning the workflow.

**Now I read the trace before I add a rule.** In an election study, two programs agreed on the estimate but disagreed on a diagnostic. I gave the coding agent a chance to flag missing decisions while the design can still change. In another run the agent repeated one citation 723 times. That time I simplified the tool and let code look up the source.

I’m still testing how much freedom to give the Design and Coding agents. To limit p-hacking within a run, the app freezes the population, method and reporting rules before the agent sees the effect.

## Would you keep players who never played a round?

In the [Cookie Cats experiment](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing), players were randomly assigned a gate at level 30 or 40. Did moving it to level 40 change how many came back on day seven?

![The analyst can edit the question or authorize a run on the displayed dataset and Context Pack.](docs/images/gate-question.png)

Dropping 3,994 players with zero rounds sounds like routine cleanup. But the game counted rounds for **14 days after assignment**. The gate itself could change how much someone played. Filtering on play would change the comparison.

The run kept all 90,189 assigned players. Day-seven retention was 19.02% at level 30 and 18.20% at level 40. The estimate was **0.82 percentage points lower** at level 40, with a 95% confidence interval from 0.31 to 1.33 points lower.

![Saved result showing the estimated difference in retention, uncertainty and both data checks.](docs/images/gate-result.png)

## What I’m still testing

- **Analyst control.** You can inspect sources, reuse a reviewed Context Pack for a new question and see why a result was withheld. Would another analyst notice if the agent quietly dropped the players with zero rounds? I haven’t tested that yet.
- **Context.** A 61-column study needed two passes. The app checks coverage, but the model can miss a relationship across batches. Chat remembers the discussion. You reattach a saved chart or result to give a follow-up the exact evidence.
- **Reliability.** In a second trial on ten familiar studies, a separate calculation reproduced all nine published results. One estimate was withheld. Two designs still fell short in scientific review. I need unseen studies and better tracing across retries to understand where this breaks.

The app runs locally. You can upload and reopen a CSV without a model. Full analysis needs Vertex AI, a worker and an enforcing Docker sandbox. Cloud deployment remains unverified.
