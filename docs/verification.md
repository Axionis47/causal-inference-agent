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
Tests that request the isolated database fixture, including API client tests, reset test data. Pure contract checks skip this setup. The default suite blocks real model calls.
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
| [Launch](../tests/test_analysis_run.py) | Question revisions on a shared pack, sourced timing, selection fingerprints, concurrent Apply, rollback and frozen evidence |
| [Design](../tests/test_experiment_handoff.py) and [scientific review](../tests/test_experiment_scientific_seal.py) | Decision dependencies, scientific objections, bounded Coding review and policy acceptance |
| [Coding](../tests/test_experiment_coding.py) and [synthetic checks](../tests/test_experiment_verification_profiles.py) | Candidate identity, rejected implementations and known-answer comparisons |
| [Execution](../tests/test_experiment_live.py) | Revocation, exact version, stale verification, publication and owner checks |
| [Partial results](../tests/test_partial_release.py) | Exact dependent outputs, shared failures, withheld explanations and independent sandbox calculations |

The [input review tests](../tests/test_design_admission.py) check that the question and evidence kept by the controller match the exact supplied decisions. They check missing and duplicated decisions, masked hints and definitions, and a summary containing a year. With the configured provider, run `python -m scripts.verify_design_admission` for one live call using only synthetic inputs. It pairs questions that differ only in wording with disclosures that express the same finding in digits and words. Inspect both the isolated review verdicts and the downstream prompts. A successful classifier test does not demonstrate that every disclosure will be caught.

## Sandbox verification

The [generated-program tests](../tests/test_experiment_program_sandbox.py) require a separate enforcing sandbox built from the same checkout. Use a private test queue with the sandbox as its only consumer. Set `EXPERIMENT_TEST_SANDBOX_QUEUE` to the absolute path of that queue when running `scripts/test.py`. The default suite skips the cases that need this service. Keep all test storage and database credentials separate from live installations.

Compare known answers, mandatory feasibility failures and deliberately wrong candidates. A passing case only establishes the tested behavior under the declared inputs and runtime. The [cluster qualification](experiment-capability.md) describes the assumptions and shapes covered by its independent reference.

## Real-model and browser acceptance

Use a synthetic dataset in an isolated installation. Start the worker and matching sandbox, configure Vertex AI and review [data transfer](security.md#external-data-transfer). Use [Context acceptance](../scripts/context_acceptance.py) and [Chat acceptance](../scripts/chat_acceptance.py) with the corresponding local account and dataset. Inspect provider inputs, outputs, usage, validation failures and saved receipts. Check that a run with no published result supplies no number to Chat.

Run `pnpm --dir web test:browser` against the test application with the credentials and fixture paths named by each [browser spec](../web/e2e). Report skipped fixture-dependent journeys separately. Check upload, save, reopen, a concurrent revision, Chat navigation, **Start Analysis**, a reload of the exact run and the result link. Confirm the original question stays fixed after a later Apply.

For the [question editing journey](../web/e2e/question.spec.ts), set `E2E_QUESTION_RUN` to the absolute path of a saved Run binding from the test account on a reviewed pack without an embedded question. The test opens a new conversation, applies a question, starts a real run, then changes the question and reloads on a narrow screen. It checks the earlier run and the pack revision list against the API. Use an isolated worker and test credentials because the launch can enqueue work.

Set `E2E_PARTIAL_RUN` to the binding of a published run with one withheld effect and one scalar estimate. The read-only browser check verifies that withheld effects carry reasons without numeric cells, then reloads the result on mobile.

## Documentation checks

Run `uv run python scripts/check_docs.py` to check local links, API operation coverage and active tables. Compare the generated schema against FastAPI and type-check the browser client. Rehearse schema upgrades, rollback and restore against disposable copies as described in [operations](operations.md#release-and-rollback).
