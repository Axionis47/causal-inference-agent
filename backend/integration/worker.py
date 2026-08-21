"""Delivery composition root. Job identities and recovery schedules are stable."""

import asyncio
from collections.abc import Callable
from uuid import UUID

from procrastinate.job_context import JobContext
from procrastinate.jobs import Job, Status
from sqlalchemy import Select

from backend.config import settings
from backend.integration import experiment_coding, experiment_design, experiment_live
from backend.integration.chat import mark_chat_deliveries_failed, run_chat_turn
from backend.integration.context import (
    mark_context_deliveries_failed,
    run_context_preparation,
)
from backend.jobs import app, failed_job_ids
from backend.models import now


async def _recover(
    task: str, mark_failed: Callable[[Select[int]], None], *,
    heartbeat: int = 60, can_retry: Callable[[Job], bool] | None = None,
) -> None:
    stalled = await app.job_manager.get_stalled_jobs(task_name=task, seconds_since_heartbeat=heartbeat)
    for job in stalled:
        if can_retry is None or await asyncio.to_thread(can_retry, job):
            await app.job_manager.retry_job(job, retry_at=now())
        else:
            await app.job_manager.finish_job(job, status=Status.FAILED, delete_job=False)
    await asyncio.to_thread(mark_failed, failed_job_ids(task))


@app.task(name="context.prepare", queue="context")
async def prepare_context(operation_id: str) -> None:
    await asyncio.to_thread(run_context_preparation, UUID(operation_id))


@app.periodic(cron="* * * * *")
@app.task(name="context.recover", queue="context")
async def recover_context(timestamp: int) -> None:
    await _recover(prepare_context.name, mark_context_deliveries_failed)


@app.task(name="chat.respond", queue="chat")
async def respond(turn_id: str) -> None:
    await asyncio.to_thread(run_chat_turn, UUID(turn_id))


@app.periodic(cron="* * * * *")
@app.task(name="chat.recover", queue="chat")
async def recover_chat(timestamp: int) -> None:
    await _recover(respond.name, mark_chat_deliveries_failed)


@app.task(name="experiment.run", queue="experiment", retry=1, pass_context=True)
async def design(context: JobContext, run_id: str) -> None:
    await asyncio.to_thread(experiment_design.process, UUID(run_id), context.job.id)


@app.periodic(cron="* * * * *")
@app.task(name="experiment.recover", queue="experiment")
async def recover_experiment(timestamp: int) -> None:
    await _recover(design.name, experiment_design.mark_failed, heartbeat=120)


@app.task(name="experiment.coding", queue="experiment-coding", retry=1)
async def code(run_id: str, revision: int, digest: str) -> None:
    await asyncio.to_thread(
        experiment_coding.process, UUID(run_id), revision, digest, model=experiment_design.VertexDesign(),
    )


@app.periodic(cron="* * * * *")
@app.task(name="experiment.coding.recover", queue="experiment-coding")
async def recover_coding(timestamp: int) -> None:
    if not settings().experiment_coding_enabled:
        return
    await asyncio.to_thread(experiment_coding.enqueue_existing)
    await _recover(code.name, experiment_coding.mark_failed, heartbeat=120, can_retry=lambda job: job.attempts < 1)


@app.task(name="experiment.live", queue="experiment-live", retry=1)
async def execute_experiment(run_id: str, intent_id: str) -> None:
    await asyncio.to_thread(experiment_live.process, UUID(intent_id))


@app.periodic(cron="* * * * *")
@app.task(name="experiment.live.recover", queue="experiment-live")
async def recover_live_experiment(timestamp: int) -> None:
    def can_retry(job: Job) -> bool:
        return job.attempts < 1 and experiment_live.can_retry(UUID(str(job.task_kwargs["intent_id"])))

    await _recover(execute_experiment.name, experiment_live.mark_failed, heartbeat=120, can_retry=can_retry)
