# Causal Workspace

Causal Workspace is a local web application for exploring a CSV, documenting how the data was collected, and tracing a causal analysis back to its question, assumptions, and computation.

In the [eight-row example](examples/sample.csv), the treatment group averages **72.75** at follow-up and the control group averages **66**. Did treatment cause the 6.75-point difference? The file tells us who was in each group. It says nothing about how they got there.

That gap is why I built this project. My background is in statistics, and I want to be able to challenge an answer by inspecting the study design and the calculation that produced it. In Causal Workspace, you can check a column definition against its source, revise the question, and reopen the exact inputs behind a saved result.

[![A saved conversation and a descriptive chart from a synthetic program-offer study](docs/images/04-chat-visualization.png)](docs/screenshots.md)

## Try it locally

For an existing installation, read the [upgrade instructions](docs/operations.md#release-and-rollback) first. The current migration permanently deletes historical registered analyses.

You need Docker with Compose. You can upload, inspect, download, and reopen data without model credentials. For a new installation, run these commands from the repository root.

```sh
cp -n .env.example .env
mkdir -p .runtime/files .runtime/sandbox
id -u
id -g
```

In `.env`, set `DB_PASSWORD` to a private URL-safe password and use the same value in `DATABASE_URL`. Add `LOCAL_UID` and `LOCAL_GID` using the two numbers printed above, in order. For this walkthrough, set `EXPERIMENT_LIVE_ENABLED=false` and `LANGSMITH_TRACING=false`.

```sh
docker compose --profile app build api web
docker compose up -d --wait db
docker compose --profile app run --rm api .venv/bin/alembic upgrade head
docker compose --profile app run --rm api .venv/bin/python -m backend.worker schema
docker compose --profile app run --rm api .venv/bin/python -m backend.cli user --email you@example.com
docker compose --profile app up -d api web
```

Choose a password of at least 12 characters when prompted. Running the account command again for the same email resets its password and signs out existing sessions.

Open [Causal Workspace](http://127.0.0.1:8088), log in, and choose **Upload CSV**. Give [sample.csv](examples/sample.csv) a title and select **Save dataset**. Check that the first ID is `001`. Return to **Dataset library**, reopen the dataset, and use **Download original** to compare the saved file with your upload.

## From a CSV to an analysis

For model-assisted work, [configure Vertex AI and start the worker and sandbox](docs/operations.md#start-the-container-application). Build and deploy the API, worker, and sandbox from the same revision. Older sandbox images can process requests before the current worker releases them. Review [what leaves the machine](docs/security.md) before using sensitive data.

1. In **Context**, attach study notes or a codebook, select the sources, and choose **Prepare selected sources**. Review proposed statements against their citations. Save a revision with any remaining uncertainties explicit.
2. In **Chat**, open a conversation with that revision. Ask for a descriptive comparison or chart. Use **Update context** to propose a question or correction, then review it and select **Apply changes**.
3. In **Analysis**, check the applied question and revision before selecting **Start Analysis**. The run pins the question, dataset version, and context. Later edits leave those inputs unchanged.
4. In **Run Inspector**, inspect the policy, evidence, verification checks, and events. A run can stop with a documented limitation. When a verified result is published, open it in Chat to inspect the values and discuss the same saved version.

### What Start Analysis authorizes

The [Analysis Runs workflow](docs/experiment-live-results.md) can run verified code on the selected data without a second approval prompt when Design, Coding, and live execution are enabled. **The example environment enables live execution.** Keep `EXPERIMENT_LIVE_ENABLED=false` on the API and worker for design and synthetic verification only.

## Inside the application

React and TypeScript provide the workspace. FastAPI checks ownership and saves records in PostgreSQL. A separate worker processes durable jobs, so closing the browser leaves a submitted run intact. The sandbox runs computations. Local file storage preserves original uploads and artifacts. Cloud deployment is pending.

- [Architecture and module ownership](docs/architecture.md) · [Data model](docs/data-model.md) · [API reference](docs/api-reference.md)
- [Engineering decisions](docs/engineering-decisions.md) · [Design and verification](docs/experiment-design-handoff.md)
- [Development setup](docs/operations.md#start-development-processes) · [Testing](docs/verification.md) · [All documentation](docs/README.md)
