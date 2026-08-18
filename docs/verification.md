# Verification and evidence

Verify what the user can reopen after each action, which inputs were used and what the system withheld after a failure. Run numerical and provider checks separately so a successful API request cannot stand in for evidence about the estimate.

## Static and database checks

```sh
uv run ruff check backend tests migrations scripts
uv run mypy backend
pnpm --dir web lint
pnpm --dir web build
uv run alembic check
```

Run database integration tests only against the isolated `causal_test` database.
Create that database once if it is absent:

```sh
docker compose exec -T db createdb -U causal causal_test
```

Run the suite:

```sh
uv run python scripts/test.py
```

The script installs application and worker schemas before pytest.
It refuses a test database name other than `causal_test`.
The fixtures reset test data.
Do not point destructive tests at the preview or a user's database.

## Replay the ten study inputs

The [study fixtures](../tests/fixtures/causal-studies.json) include questions, column definitions, study notes, source links, input checksums and review criteria. Keep the prepared CSVs outside Git. Each filename must match its case key, such as `hillstrom.csv`. A raw download may differ from the frozen extract.

Use a disposable test database with no worker connected. After installing the test schemas above, point `STUDY_TABLES` at the directory containing the ten CSVs. The [opt-in replay](../tests/study_replay.py) uses the same isolated database and resets its test data.

```sh
STUDY_TABLES=/path/to/tables uv run python -m pytest -q tests/study_replay.py
```

Each case checks the input hashes, uploads the table and notes, saves a reviewed context, starts an Analysis Run, reopens the saved binding and checks that the Design job is queued for that run. Review criteria stay outside the model inputs. This check makes no model calls and assigns no scientific score.

## Boundary coverage

| Boundary | Check |
| --- | --- |
| [Dataset intake](../tests/test_datasets.py) | Byte preservation, replay, ownership and malformed input |
| [Context](../tests/test_context.py) and [Chat](../tests/test_chat.py) | Revision conflicts, source citations, isolated artifacts and recovery |
| [Launch](../tests/test_analysis_run.py) | Selection fingerprints, concurrent Apply, rollback and frozen evidence |
| [Design](../tests/test_experiment_handoff.py) and [scientific review](../tests/test_experiment_scientific_seal.py) | Decision dependencies, evidence and policy acceptance |
| [Coding](../tests/test_experiment_coding.py) and [synthetic checks](../tests/test_experiment_verification_profiles.py) | Candidate identity, rejected implementations and known-answer comparisons |
| [Execution](../tests/test_experiment_live.py) | Revocation, exact version, stale verification, publication and owner checks |

## Sandbox verification

The [generated-program tests](../tests/test_experiment_program_sandbox.py) require a separate enforcing sandbox built from the same checkout. Use a private test queue with the sandbox as its only consumer. Set `EXPERIMENT_TEST_SANDBOX_QUEUE` to the absolute path of that queue when running `scripts/test.py`. The default suite skips the cases that need this service. Keep all test storage and database credentials separate from live installations.

Compare known answers, mandatory feasibility failures and deliberately wrong candidates. A passing case only establishes the tested behavior under the declared inputs and runtime. The [cluster qualification](experiment-capability.md) describes the assumptions and shapes covered by its independent reference.

## Real-model and browser acceptance

Use a synthetic dataset in an isolated installation. Start the worker and matching sandbox, configure Vertex AI and review [data transfer](security.md#external-data-transfer). Use [Context acceptance](../scripts/context_acceptance.py) and [Chat acceptance](../scripts/chat_acceptance.py) with the corresponding local account and dataset. Inspect provider inputs, outputs, usage, validation failures and saved receipts. Check that a run with no published result supplies no number to Chat.

Run `pnpm --dir web test:browser` against the test application with the credentials and fixture paths named by each [browser spec](../web/e2e). Report skipped fixture-dependent journeys separately. Check upload, save, reopen, a concurrent revision, Chat navigation, **Start Analysis**, a reload of the exact run and the result link. Confirm the original question stays fixed after a later Apply.

## Documentation checks

Run `uv run python scripts/check_docs.py` to check local links, API operation coverage and active tables. Compare the generated schema against FastAPI and type-check the browser client. Rehearse schema upgrades, rollback and restore against disposable copies as described in [operations](operations.md#release-and-rollback).
