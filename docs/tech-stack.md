# Run Causal Workspace locally

Run the commands below from the repository root using Docker with Compose v2. For a first look, you can run just PostgreSQL, FastAPI and the web app. Uploading and reopening a CSV works without cloud credentials.

## Start a fresh installation

These commands assume an empty database. For an existing installation, check the [data model and migration ledger](data-model.md#migration-ledger) first.

```sh
cp -n .env.example .env
mkdir -p .runtime/files .runtime/sandbox
id -u
id -g
```

Edit `.env` before starting services.

- Set a random URL-safe `DB_PASSWORD`. Put the same password in `DATABASE_URL` for commands you run on the host.
- Add `LOCAL_UID` and `LOCAL_GID` using the two numbers above so the containers can write to your private directories.
- Set `EXPERIMENT_LIVE_ENABLED=false` and `LANGSMITH_TRACING=false`. The example file enables both. Leave them off for this first run.

```sh
docker compose --profile app build api web
docker compose up -d --wait db
docker compose --profile app run --rm api .venv/bin/alembic upgrade head
docker compose --profile app run --rm api .venv/bin/python -m backend.worker schema
docker compose --profile app run --rm api .venv/bin/python -m backend.cli user --email you@example.com
docker compose --profile app up -d api web
```

The account command prompts for a password of at least 12 characters. Running it again for that email resets the password and signs out existing sessions.

Open [the local app](http://127.0.0.1:8088), sign in and choose **Upload CSV**. Select [examples/sample.csv](../examples/sample.csv). Open the saved dataset, reload the page and compare the headers and rows with the original. Default limits are 10 MiB, 100,000 rows and 200 columns.

## Enable AI analysis

**Check what can leave your machine.** Vertex AI can receive source passages, questions, context, code, observations and chart images. Optional LangSmith tracing can send model inputs, outputs and diagnostics to a second service. Start with synthetic data. Keep credentials, traces and study files private.

1. Set `VERTEX_PROJECT`, `VERTEX_LOCATION` and `GEMINI_MODEL` in `.env`. Set `VERTEX_ADC_FILE` to the absolute path of your Google Application Default Credentials JSON file. Compose mounts it read-only in the worker.
2. Keep `EXPERIMENT_CODING_ENABLED=true`. Start the worker and sandbox with live execution still disabled.

```sh
docker compose --profile app up -d --build --wait
docker compose --profile app ps
```

3. Check that the sandbox is healthy. It runs generated Python with networking disabled, resource limits and no application credentials. To allow verified code to use selected study columns, set `EXPERIMENT_LIVE_ENABLED=true` and run `docker compose --profile app up -d api worker`. This applies to newly authorized runs.

### Follow one question

1. In **Context**, add a study note or data dictionary and prepare the pack. Open the citations, correct the draft and save a reviewed revision.
2. Open Chat with that pack. Choose **Set analysis question**, then **Apply question**. Check the selected versions before pressing **Start Analysis**. With live execution enabled, this authorizes execution without a second prompt.
3. Select **Inspect run** to review the policy, evidence, generated code and checks. Reopen **Analysis** after a reload. A withheld result should explain the failed check.
4. Select **Use in follow-up** on a saved result or chart to attach it to one message. **Edit question** lets you reuse the same pack. The earlier run keeps its original question.

## If work stops

```sh
curl --fail http://127.0.0.1:8088/api/health
docker compose --profile app logs --tail 100 api worker sandbox
```

The health endpoint checks the API and database. If a run stays queued, check the worker, credentials and sandbox separately. Reopen the saved run before starting another. A new run creates a separate record.

Caddy serves React and proxies `/api`. The worker handles model calls and background jobs. The API and worker share PostgreSQL and private storage. Back up the database and `.runtime/files` together after writes stop. Keep the database volume when restarting. This setup uses loopback HTTP and a development account. Cloud hosting and gVisor isolation remain unverified.

## Development checks

For host development use Python 3.12, uv, Node 24.5 or later within major 24 and pnpm 11.3.0. The [generated API schema](../web/openapi.json) lists the routes and request types. After an API change, run `uv run python -m backend.cli openapi` and `pnpm --dir web api:types`.

```sh
uv sync --frozen
pnpm --dir web install --frozen-lockfile
uv run python scripts/check_docs.py
pnpm --dir web lint
pnpm --dir web build
```

The backend suite resets data in the disposable `causal_test` database. Create it once with the first command below. Keep application workers off this database.

```sh
docker compose exec -T db createdb -U causal causal_test
uv run python scripts/test.py
```

The default suite blocks real model calls. Sandbox tests need a separate enforcing runner and `EXPERIMENT_TEST_SANDBOX_QUEUE`. To replay the ten study inputs after test setup, run `STUDY_TABLES=/path/to/tables uv run python -m pytest -q tests/study_replay.py`. The matching CSV extracts are outside Git. This verifies input hashes, launch, reopening and queueing. It stops before model execution and scientific grading.
