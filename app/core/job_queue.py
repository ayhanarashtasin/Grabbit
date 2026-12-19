"""Bounded in-memory job queue with atomic PostgreSQL reservation and O(1) per-owner lookups.

Incoming links join a bounded waiting queue. Workers take the first eligible job in arrival order,
respecting the per-user running limit and processing each batch one link at a time.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from app.core.contracts import TERMINAL_STATES, ExtractionRequest, JobRecord, JobState
from app.core.errors import IllegalTransitionError
from app.core.url_validator import ValidatedUrl
from app.storage.db import Database, ReserveOutcome

log = logging.getLogger(__name__)
MAX_BATCH_LINKS = 20
MAX_QUEUED_PER_USER = MAX_BATCH_LINKS


@dataclass(frozen=True)
class BatchPosition:
    number: int
    total: int


@dataclass(eq=False)
class JobHandle:
    job: JobRecord
    request: ExtractionRequest
    validated: ValidatedUrl
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    batch: BatchPosition | None = None


class SubmitStatus(StrEnum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    USER_BUSY = "user_busy"
    QUEUE_FULL = "queue_full"


@dataclass(frozen=True)
class SubmitResult:
    status: SubmitStatus
    handle: JobHandle | None = None
    waiting: bool = False


class CancelKind(StrEnum):
    NOTHING = "nothing"
    QUEUED = "queued"
    RUNNING = "running"


@dataclass(frozen=True)
class CancelResult:
    kind: CancelKind
    handle: JobHandle | None = None
    queued_cancelled: int = 0


class Runner(Protocol):
    """Anything with `async run(handle)`; implemented by `app.core.worker.JobRunner`."""

    async def run(self, handle: JobHandle) -> None: ...


class JobQueue:
    def __init__(
        self,
        db: Database,
        *,
        max_queue_size: int,
        max_active_per_user: int,
        max_concurrent: int,
        max_queued_per_user: int = MAX_QUEUED_PER_USER,
    ) -> None:
        self._db = db
        self._max_queue = max_queue_size
        self._max_per_user = max_active_per_user
        self._max_concurrent = max_concurrent
        self._max_queued_per_user = max(1, max_queued_per_user)
        self._changed = asyncio.Event()
        self._pending_reservations = 0
        self._pending_owner_reservations: dict[int, int] = {}
        self._waiting: OrderedDict[str, JobHandle] = OrderedDict()
        self._running: dict[str, JobHandle] = {}
        self._owner_waiting: dict[int, OrderedDict[str, JobHandle]] = {}
        self._owner_running: dict[int, dict[str, JobHandle]] = {}
        self._workers: list[asyncio.Task[None]] = []

    # ------------------------------------------------------------------ internal owner index
    def _add_waiting(self, handle: JobHandle) -> None:
        self._waiting[handle.job.id] = handle
        self._owner_waiting.setdefault(handle.job.owner_id, OrderedDict())[handle.job.id] = handle

    def _pop_waiting(self, job_id: str) -> JobHandle | None:
        handle = self._waiting.pop(job_id, None)
        if handle is not None:
            bucket = self._owner_waiting.get(handle.job.owner_id)
            if bucket is not None:
                bucket.pop(job_id, None)
                if not bucket:
                    self._owner_waiting.pop(handle.job.owner_id, None)
        return handle

    def _add_running(self, handle: JobHandle) -> None:
        self._running[handle.job.id] = handle
        self._owner_running.setdefault(handle.job.owner_id, {})[handle.job.id] = handle

    def _pop_running(self, job_id: str) -> JobHandle | None:
        handle = self._running.pop(job_id, None)
        if handle is not None:
            bucket = self._owner_running.get(handle.job.owner_id)
            if bucket is not None:
                bucket.pop(job_id, None)
                if not bucket:
                    self._owner_running.pop(handle.job.owner_id, None)
        return handle

    # ------------------------------------------------------------------ introspection
    @property
    def waiting_count(self) -> int:
        return len(self._waiting)

    @property
    def running_count(self) -> int:
        return len(self._running)

    def active_for(self, owner_id: int) -> JobHandle | None:
        running = self._owner_running.get(owner_id)
        if running:
            return next(iter(running.values()))
        waiting = self._owner_waiting.get(owner_id)
        if waiting:
            return next(iter(waiting.values()))
        return None

    def handle_for(self, job_id: str) -> JobHandle | None:
        return self._running.get(job_id) or self._waiting.get(job_id)

    def _owner_waiting_count(self, owner_id: int) -> int:
        return len(self._owner_waiting.get(owner_id, ())) + self._pending_owner_reservations.get(owner_id, 0)

    def _has_active_caption_for_parent(self, owner_id: int, parent_job_id: str) -> bool:
        for pool in (self._owner_running.get(owner_id, {}), self._owner_waiting.get(owner_id, {})):
            for handle in pool.values():
                if handle.job.caption_only and handle.job.parent_job_id == parent_job_id:
                    return True
        return False

    def _has_active_url(self, owner_id: int, chat_id: int, extraction_url: str) -> bool:
        for pool in (self._owner_running.get(owner_id, {}), self._owner_waiting.get(owner_id, {})):
            for handle in pool.values():
                if (
                    not handle.job.caption_only
                    and not handle.job.audio_only
                    and handle.job.parent_job_id is None
                    and handle.job.chat_id == chat_id
                    and handle.request.extraction_url == extraction_url
                ):
                    return True
        return False

    # ------------------------------------------------------------------ submit / cancel
    async def submit(self, job: JobRecord, request: ExtractionRequest, validated: ValidatedUrl) -> SubmitResult:
        if job.caption_only and job.parent_job_id is not None:
            if self._has_active_caption_for_parent(job.owner_id, job.parent_job_id):
                return SubmitResult(SubmitStatus.DUPLICATE)
        if (
            not job.caption_only
            and not job.audio_only
            and job.parent_job_id is None
            and self._has_active_url(job.owner_id, job.chat_id, request.extraction_url)
        ):
            return SubmitResult(SubmitStatus.DUPLICATE)
        if len(self._waiting) + self._pending_reservations >= self._max_queue:
            return SubmitResult(SubmitStatus.QUEUE_FULL)
        if self._owner_waiting_count(job.owner_id) >= self._max_queued_per_user:
            return SubmitResult(SubmitStatus.USER_BUSY)
        # Keep Retry and Original files subject to their existing admission limit.
        limit = None
        if job.parent_job_id is not None and not job.caption_only:
            active = self.active_for(job.owner_id)
            if active is not None and active.batch is not None:
                return SubmitResult(SubmitStatus.USER_BUSY)
            limit = self._max_per_user
        self._pending_reservations += 1
        self._pending_owner_reservations[job.owner_id] = self._pending_owner_reservations.get(job.owner_id, 0) + 1
        try:
            outcome = await self._db.reserve_job(job, max_active_per_user=limit)
        finally:
            self._pending_reservations -= 1
            rem = self._pending_owner_reservations.get(job.owner_id, 1) - 1
            if rem <= 0:
                self._pending_owner_reservations.pop(job.owner_id, None)
            else:
                self._pending_owner_reservations[job.owner_id] = rem
        return self._accept((JobHandle(job=job, request=request, validated=validated),), outcome)

    async def submit_batch(self, handles: Sequence[JobHandle]) -> SubmitResult:
        first = handles[0]
        owner_id = first.job.owner_id
        if await self._db.has_batch(first.job):
            return SubmitResult(SubmitStatus.DUPLICATE)
        if len(self._waiting) + self._pending_reservations + len(handles) > self._max_queue:
            return SubmitResult(SubmitStatus.QUEUE_FULL)
        if self._owner_waiting_count(owner_id) + len(handles) > self._max_queued_per_user:
            return SubmitResult(SubmitStatus.USER_BUSY)
        self._pending_reservations += len(handles)
        self._pending_owner_reservations[owner_id] = self._pending_owner_reservations.get(owner_id, 0) + len(handles)
        try:
            outcome = await self._db.reserve_batch([handle.job for handle in handles])
        finally:
            self._pending_reservations -= len(handles)
            rem = self._pending_owner_reservations.get(owner_id, len(handles)) - len(handles)
            if rem <= 0:
                self._pending_owner_reservations.pop(owner_id, None)
            else:
                self._pending_owner_reservations[owner_id] = rem
        return self._accept(handles, outcome)

    def _accept(self, handles: Sequence[JobHandle], outcome: ReserveOutcome) -> SubmitResult:
        if outcome is ReserveOutcome.DUPLICATE:
            return SubmitResult(SubmitStatus.DUPLICATE)
        if outcome is ReserveOutcome.USER_BUSY:
            return SubmitResult(SubmitStatus.USER_BUSY)
        first = handles[0]
        waiting = self.active_for(first.job.owner_id) is not None or len(self._running) >= self._max_concurrent
        for handle in handles:
            self._add_waiting(handle)
        self._changed.set()
        return SubmitResult(SubmitStatus.ACCEPTED, first, waiting=waiting)

    def _queued_batch(self, member: JobHandle) -> Iterator[JobHandle]:
        job = member.job
        waiting = self._owner_waiting.get(job.owner_id)
        if not waiting:
            return iter(())
        return (
            handle
            for handle in waiting.values()
            if handle.batch is not None
            and handle.job.owner_id == job.owner_id
            and handle.job.chat_id == job.chat_id
            and handle.job.origin_message_id == job.origin_message_id
        )

    async def cancel_for_owner(self, owner_id: int) -> CancelResult:
        handle = self.active_for(owner_id)
        if handle is None:
            return CancelResult(CancelKind.NOTHING)

        job_id = handle.job.id
        running = job_id in self._running
        if handle.batch is not None:
            waiting = list(self._queued_batch(handle))
        else:
            waiting = [] if running else [handle]
        queued_ids = [queued.job.id for queued in waiting]
        current = await self._db.get_job(job_id) if running else None
        starting = current is not None and current.state is JobState.QUEUED
        if starting:
            queued_ids.append(job_id)  # the worker took it but the runner has not entered RUNNING
        try:
            await self._db.cancel_queued_jobs(queued_ids)
        except IllegalTransitionError:
            return CancelResult(CancelKind.NOTHING)
        for queued in waiting:
            self._pop_waiting(queued.job.id)
            queued.cancel_event.set()
        self._changed.set()
        if current is not None and current.state not in TERMINAL_STATES:
            if not handle.cancel_event.is_set():
                handle.cancel_event.set()
                if handle.task is not None:
                    handle.task.cancel()
            # A task cancelled before its runner starts cannot send the final status itself.
            kind = CancelKind.QUEUED if starting else CancelKind.RUNNING
            return CancelResult(kind, handle, len(queued_ids))
        if waiting:
            return CancelResult(CancelKind.QUEUED, handle, len(waiting))
        return CancelResult(CancelKind.NOTHING)

    # ------------------------------------------------------------------ worker side
    async def next_job(self) -> JobHandle:
        """Wait for the oldest eligible job without blocking other owners behind a busy one."""
        while True:
            await self._changed.wait()
            blocked = {
                owner_id
                for owner_id, jobs in self._owner_running.items()
                if any(h.batch is not None for h in jobs.values())
            }
            for job_id, handle in self._waiting.items():
                owner_id = handle.job.owner_id
                running_for_owner = len(self._owner_running.get(owner_id, ()))
                if owner_id in blocked or running_for_owner >= self._max_per_user:
                    continue
                if handle.batch is not None and running_for_owner:
                    blocked.add(owner_id)  # don't let later links pass a waiting batch from this owner
                    continue
                self._pop_waiting(job_id)
                self._add_running(handle)
                return handle
            self._changed.clear()

    def finish(self, handle: JobHandle, *, advance: bool = True) -> None:
        self._pop_running(handle.job.id)
        self._pop_waiting(handle.job.id)
        if advance:
            self._changed.set()

    async def _worker_loop(self, runner: Runner) -> None:
        me = asyncio.current_task()
        assert me is not None
        while True:
            handle = await self.next_job()
            handle.task = asyncio.create_task(runner.run(handle), name=f"job-{handle.job.id[:8]}")
            try:
                await handle.task
            except asyncio.CancelledError:
                if me.cancelling():
                    raise  # this WORKER is being shut down
                # otherwise only the job was cancelled (user /cancel): keep serving the queue
            except Exception:
                log.exception("job runner crashed", extra={"fields": {"job_id": handle.job.id}})
            finally:
                self.finish(handle, advance=not me.cancelling())
            if me.cancelling():
                # A runner may swallow the cancellation it was handed (user-cancel racing with
                # shutdown). Without this check the loop would block on the queue and stop() hang.
                raise asyncio.CancelledError

    def start(self, runner: Runner) -> None:
        for i in range(self._max_concurrent):
            self._workers.append(asyncio.create_task(self._worker_loop(runner), name=f"worker-{i}"))

    async def stop(self) -> list[JobHandle]:
        """Cancel workers (running jobs are interrupted) and mark still-waiting jobs interrupted."""
        for w in self._workers:
            w.cancel()
        for w in self._workers:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await w
        self._workers.clear()
        leftover = list(self._waiting.values())
        for handle in leftover:
            with contextlib.suppress(IllegalTransitionError, KeyError):
                await self._db.transition(handle.job.id, JobState.INTERRUPTED, error_code="INTERRUPTED")
        self._waiting.clear()
        self._owner_waiting.clear()
        self._owner_running.clear()
        return leftover
