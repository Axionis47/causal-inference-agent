"""Delivery composition root. Job identities and recovery schedules are stable."""

import asyncio
from uuid import UUID

from procrastinate.job_context import JobContext
from procrastinate.jobs import Status

from backend.analysis import jobs as analysis_jobs
from backend.chat import jobs as chat_jobs
from backend.config import settings
from backend.integration import experiment_coding, experiment_design, experiment_live
from backend.integration.readers import Analyses
from backend.jobs import app
from backend.models import now


@app.task(name="chat.respond", queue="chat")
async def respond(turn_id: str) -> None:
    await asyncio.to_thread(chat_jobs.process, UUID(turn_id), Analyses())


@app.periodic(cron="* * * * *")
@app.task(name="chat.recover", queue="chat")
async def recover_chat(timestamp: int) -> None:
    for job in await app.job_manager.get_stalled_jobs(task_name="chat.respond", seconds_since_heartbeat=60):
        await app.job_manager.retry_job(job, retry_at=now())
    failed = await app.job_manager.list_jobs_async(task="chat.respond", status="failed")
    await asyncio.to_thread(chat_jobs.mark_failed, [job.id for job in failed if job.id is not None])



@app.task(name="analysis.run", queue="analysis")
async def analyze(run_id: str) -> None:
    await asyncio.to_thread(analysis_jobs.process, UUID(run_id))


@app.periodic(cron="* * * * *")
@app.task(name="analysis.recover", queue="analysis")
async def recover_analysis(timestamp: int) -> None:
    for job in await app.job_manager.get_stalled_jobs(task_name="analysis.run", seconds_since_heartbeat=60):
        await app.job_manager.retry_job(job, retry_at=now())
    failed = await app.job_manager.list_jobs_async(task="analysis.run", status="failed")
    ids = [job.id for job in failed if job.id is not None]
    if ids:
        await asyncio.to_thread(analysis_jobs.mark_failed, ids)



@app.task(name="experiment.run", queue="experiment", retry=1, pass_context=True)
async def design(context: JobContext, run_id: str) -> None:
    await asyncio.to_thread(experiment_design.process, UUID(run_id), context.job.id)


@app.periodic(cron="* * * * *")
@app.task(name="experiment.recover", queue="experiment")
async def recover_experiment(timestamp: int) -> None:
    for job in await app.job_manager.get_stalled_jobs(task_name="experiment.run", seconds_since_heartbeat=120):
        await app.job_manager.retry_job(job, retry_at=now())
    failed = await app.job_manager.list_jobs_async(task="experiment.run", status="failed")
    await asyncio.to_thread(experiment_design.mark_failed, [job.id for job in failed if job.id is not None])


@app.task(name="experiment.coding", queue="experiment-coding", retry=1)
async def code(run_id: str, revision: int, digest: str) -> None:
    await asyncio.to_thread(experiment_coding.process, UUID(run_id), revision, digest)


@app.periodic(cron="* * * * *")
@app.task(name="experiment.coding.recover", queue="experiment-coding")
async def recover_coding(timestamp: int) -> None:
    if not settings().experiment_coding_enabled:
        return
    await asyncio.to_thread(experiment_coding.enqueue_existing)
    for job in await app.job_manager.get_stalled_jobs(task_name="experiment.coding", seconds_since_heartbeat=120):
        if job.attempts < 1:
            await app.job_manager.retry_job(job, retry_at=now())
        else:
            await app.job_manager.finish_job(job, status=Status.FAILED, delete_job=False)
    failed = await app.job_manager.list_jobs_async(task="experiment.coding", status="failed")
    await asyncio.to_thread(experiment_coding.mark_failed, [job.id for job in failed if job.id is not None])


@app.task(name="experiment.live", queue="experiment-live", retry=1)
async def execute_experiment(run_id: str, intent_id: str) -> None:
    await asyncio.to_thread(experiment_live.process, UUID(intent_id))


@app.periodic(cron="* * * * *")
@app.task(name="experiment.live.recover", queue="experiment-live")
async def recover_live_experiment(timestamp: int) -> None:
    for job in await app.job_manager.get_stalled_jobs(task_name="experiment.live", seconds_since_heartbeat=120):
        if job.attempts < 1 and await asyncio.to_thread(
            experiment_live.can_retry, UUID(str(job.task_kwargs["intent_id"])),
        ):
            await app.job_manager.retry_job(job, retry_at=now())
        else:
            await app.job_manager.finish_job(job, status=Status.FAILED, delete_job=False)
    failed = await app.job_manager.list_jobs_async(task="experiment.live", status="failed")
    await asyncio.to_thread(experiment_live.mark_failed, [job.id for job in failed if job.id is not None])
