"""Job orchestrator / state machine (T02.8, T04.8, T04.9, FR-10..FR-15).

QUEUED -> RUNNING (resolve, discover, fetch) -> PREPARING (validate) -> UPLOADING (Telegram)
-> terminal state. Every path - success, failure, cancel, shutdown - goes through `_finish`, and
the job workspace is always removed in a `finally` block.

Invariants worth stating:
* "Completed" is only reported when Telegram confirmed every expected item AND the source's
  completeness was proven; otherwise the state is PARTIAL / UNVERIFIED / DELIVERY_UNKNOWN.
* An interrupted send is never replayed automatically.
* A user cancel (cancel_event set) ends the job quietly; a shutdown cancel (event unset) marks it
  INTERRUPTED and re-raises so the process can exit.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from app.bot import messages
from app.bot.messages import FinalReport
from app.config import Settings
from app.core.contracts import (
    Access,
    DeliveryMode,
    DeliveryOutcome,
    ExtractionRequest,
    ExtractionResult,
    ItemKind,
    JobState,
    Platform,
    PostDetails,
    PostManifest,
    PostType,
    PostView,
    Soundtrack,
)
from app.core.deadline import Deadline
from app.core.errors import BotError, ErrorCode, IllegalTransitionError
from app.core.job_queue import BatchPosition, JobHandle
from app.core.ports import Deliverer, ExtractionBackend, Notifier
from app.core.retry import retry_async
from app.core.url_validator import UrlKind, ValidatedUrl
from app.logging_setup import log_event, redact
from app.services.cleanup import WorkspaceManager
from app.storage.db import CachedPost, Database

log = logging.getLogger(__name__)
_TIKTOK_429_WINDOW_SECONDS = 15.0
_TIKTOK_DIRECT_429_THRESHOLD = 2
_TIKTOK_PROXY_429_THRESHOLD = 5
_POST_DETAILS_TIMEOUT_SECONDS = 5.0
_INSTAGRAM_DETAILS_TTL_SECONDS = 60.0
_INSTAGRAM_DETAILS_RETRY_SECONDS = 30.0
_INSTAGRAM_DETAILS_CACHE_LIMIT = 1024
_NEGATIVE_CACHE_TTL_SECONDS = 30.0
_NEGATIVE_CACHE_MAX_ENTRIES = 1024
_COALESCIBLE_FAILURES = frozenset(
    {ErrorCode.NOT_FOUND_OR_EXPIRED, ErrorCode.ACCESS_RESTRICTED, ErrorCode.UNSUPPORTED_POST}
)


@dataclasses.dataclass
class _InFlight:
    event: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    error: BotError | None = None


@dataclasses.dataclass
class RunContext:
    """Mutable per-run scratch so a cancellation can still see what had been achieved."""

    result: ExtractionResult | None = None
    outcome: DeliveryOutcome | None = None
    error: BotError | None = None
    state: JobState | None = None
    resolve_s: float | None = None
    discover_s: float | None = None
    fetch_s: float | None = None
    extraction_s: float | None = None
    telegram_s: float | None = None
    cache_hit: bool = False
    direct_url: bool = False
    direct_post_details: PostDetails | None = None
    resolved_post_id: str | None = None
    resolved_post_hint: str | None = None
    owner_only: bool = False
    expected_count: int | None = None
    status_tasks: list[asyncio.Task[None]] = dataclasses.field(default_factory=list)
    batch: BatchPosition | None = None


def decide_final_state(result: ExtractionResult, outcome: DeliveryOutcome) -> JobState:
    """Map extraction + delivery results to a terminal state. Never optimistic."""
    delivered = len(outcome.confirmed_positions)
    if outcome.unknown_positions:
        return JobState.DELIVERY_UNKNOWN
    if delivered == 0:
        return JobState.FAILED
    if outcome.failed_positions or result.omissions or result.completeness == "partial":
        return JobState.PARTIAL
    if delivered < len(result.assets):
        return JobState.PARTIAL  # something was planned but never confirmed
    return JobState.COMPLETED if result.completeness == "complete" else JobState.UNVERIFIED


def _decide_direct_state(total_items: int, outcome: DeliveryOutcome) -> JobState:
    delivered = len(outcome.confirmed_positions)
    if outcome.unknown_positions:
        return JobState.DELIVERY_UNKNOWN
    if delivered == 0:
        return JobState.FAILED
    if outcome.failed_positions or delivered < total_items:
        return JobState.PARTIAL
    return JobState.COMPLETED


class JobRunner:
    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        extractor: ExtractionBackend,
        deliverer: Deliverer,
        notifier: Notifier,
        workspaces: WorkspaceManager,
        sleep=asyncio.sleep,
    ) -> None:
        self.settings = settings
        self.db = db
        self.extractor = extractor
        self.deliverer = deliverer
        self.notifier = notifier
        self.workspaces = workspaces
        self._sleep = sleep
        self._tiktok_retry_at = 0.0
        self._tiktok_429_times: deque[float] = deque()
        self._inflight: dict[tuple[str, str, str, int, bool], _InFlight] = {}
        self._neg_cache: OrderedDict[tuple[str, str], tuple[BotError, float]] = OrderedDict()
        self._instagram_details: OrderedDict[str, tuple[PostDetails | None, float]] = OrderedDict()
        self._instagram_details_inflight: dict[str, asyncio.Event] = {}
        self.consecutive_extraction_failures = 0  # read by the optional alerting monitor

    # ------------------------------------------------------------------ public
    async def run(self, handle: JobHandle) -> None:
        job_id = handle.job.id
        ctx = RunContext(batch=handle.batch)
        started = time.monotonic()
        shutdown = False
        workspace: Path | None = None
        try:
            try:
                await self.db.transition(job_id, JobState.RUNNING)
            except IllegalTransitionError:
                return  # cancelled between dequeue and start: nothing to do, nothing to clean
            try:
                workspace = self.workspaces.create(job_id)
                await self._pipeline(handle, workspace, ctx)
            except asyncio.CancelledError:
                if handle.cancel_event.is_set():
                    ctx.state = JobState.CANCELLED
                else:
                    ctx.state = JobState.INTERRUPTED
                    shutdown = True
            except BotError as err:
                ctx.error = err
                ctx.state = JobState.CANCELLED if err.code is ErrorCode.CANCELLED else JobState.FAILED
            except Exception as exc:
                log_event(
                    log,
                    logging.ERROR,
                    "unexpected error in job",
                    job_id=job_id,
                    error_type=type(exc).__name__,
                    error=redact(exc),
                )
                ctx.error = BotError(ErrorCode.INTERNAL_ERROR, type(exc).__name__)
                ctx.state = JobState.FAILED
            await asyncio.shield(self._finish(handle, ctx, started))
        finally:
            if workspace is not None:
                self.workspaces.release(job_id)
        if shutdown:
            raise asyncio.CancelledError

    def _fire_status(self, ctx: RunContext, job, text: str) -> None:
        """Send a progress update without blocking extraction or upload on Telegram RTT."""
        if ctx.batch is not None:
            # One progress send per link is enough, including links fulfilled from cache.
            if text == messages.SENDING:
                return
            text = f"Processing {ctx.batch.number} of {ctx.batch.total}: {text}"
        ctx.status_tasks.append(asyncio.create_task(self.notifier.status(job, text), name=f"status-{job.id[:8]}"))

    async def _advance_to_uploading(self, job_id: str, expected_count: int | None) -> None:
        job = await self.db.get_job(job_id)
        if job is None:
            return
        if job.state is JobState.RUNNING:
            await self.db.transition(job_id, JobState.PREPARING, expected_count=expected_count)
            await self.db.transition(job_id, JobState.UPLOADING)
        elif job.state is JobState.PREPARING:
            await self.db.transition(job_id, JobState.UPLOADING, expected_count=expected_count)

    # ------------------------------------------------------------------ pipeline
    async def _pipeline(self, handle: JobHandle, workspace: Path, ctx: RunContext) -> None:
        job_id = handle.job.id
        job = await self.db.get_job(job_id) or handle.job
        self._fire_status(ctx, job, messages.fetching_text(job))

        validated = handle.validated
        if validated.kind is UrlKind.SHORT_LINK:
            validated = await self._resolve_short_link(handle, validated, ctx)
            self._raise_if_cancelled(handle)
        ctx.resolved_post_id = validated.post_id
        ctx.resolved_post_hint = validated.post_hint
        inline_targets = getattr(self.deliverer, "inline_targets", None)
        target = inline_targets.get(job_id) if isinstance(inline_targets, dict) else None
        if target is not None:
            target.post_id = ctx.resolved_post_id
            target.is_story = ctx.resolved_post_hint == "story"
        if job.caption_only:
            await self._deliver_caption(handle, validated, workspace, ctx)
            return
        try:
            if job.audio_only:
                await self._deliver_audio(handle, validated, workspace, ctx)
                return
            await self._deliver_post(handle, validated, workspace, ctx)
        finally:
            drop_discovery = getattr(self.extractor, "drop_cached_discovery", None)
            if drop_discovery is not None:
                drop_discovery(handle.request.job_id, validated.platform)

    async def _deliver_caption(
        self, handle: JobHandle, validated: ValidatedUrl, workspace: Path, ctx: RunContext
    ) -> None:
        job = handle.job
        post_id = validated.post_id
        if validated.platform is not Platform.X or not post_id:
            raise BotError(ErrorCode.UNSUPPORTED_POST)
        await self.db.transition(job.id, JobState.PREPARING, expected_count=1)
        cached = await self.deliverer.cached_post_screenshot(job, post_id)
        if cached is not None:
            await self._advance_to_uploading(job.id, 1)
            ctx.outcome = await self.deliverer.deliver_cached_post_screenshot(job, cached, post_id=post_id)
        if ctx.outcome is None:  # No cache entry, or Telegram definitely rejected the stored file_id.
            image = await self.deliverer.prepare_post_screenshot(job, post_id, workspace)
            self._raise_if_cancelled(handle)
            if not image:
                raise BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, reason="caption_unavailable")
            await self._advance_to_uploading(job.id, 1)
            self._fire_status(ctx, job, messages.SENDING)
            ctx.outcome = await self.deliverer.deliver_post_screenshot(job, image, post_id=post_id)
        ctx.state = _decide_direct_state(1, ctx.outcome)
        if ctx.state is JobState.FAILED:
            ctx.error = BotError(next(iter(ctx.outcome.failure_codes.values()), ErrorCode.UPLOAD_FAILED))

    async def _try_deliver_cached(
        self, handle: JobHandle, validated: ValidatedUrl, workspace: Path, ctx: RunContext
    ) -> bool:
        job_id = handle.job.id
        job = await self.db.get_job(job_id) or handle.job
        deliver_cached = getattr(self.deliverer, "deliver_cached", None)
        if (
            self.settings.media_cache_ttl_seconds <= 0
            or deliver_cached is None
            or not validated.post_id
            or validated.post_hint == "story"
        ):
            return False
        cap = job.video_cap_bytes
        cached = await self.db.get_media_cache(job.platform, validated.post_id, job.delivery_mode, cap)
        if cached is None and cap is not None:
            cached = await self.db.get_media_cache(job.platform, validated.post_id, job.delivery_mode)
        if cached is None or not cached.fits_video_cap(cap):
            return False
        can_reuse = getattr(self.deliverer, "can_reuse_cached_media", None)
        if can_reuse is not None and not can_reuse(job, cached):
            return False  # Different photo delivery preference; keep valid cache entry for other users.
        original_cache = cached
        if job.post_view is PostView.DETAIL:
            cached = await self._fill_cached_post_details(handle, validated, workspace, cached)
        self._raise_if_cancelled(handle)
        await self._advance_to_uploading(job_id, cached.expected_count)
        t0 = time.monotonic()
        outcome = await deliver_cached(await self.db.get_job(job_id) or job, cached)
        if outcome is not None:
            ctx.telegram_s = round(time.monotonic() - t0, 1)
            ctx.cache_hit = True
            ctx.outcome = outcome
            ctx.expected_count = cached.expected_count
            ctx.state = _decide_direct_state(len(cached.items), outcome)
            if ctx.state is JobState.FAILED:
                code = next(iter(outcome.failure_codes.values()), ErrorCode.UPLOAD_FAILED)
                ctx.error = BotError(code)
            elif (
                ctx.state is JobState.COMPLETED and cached.platform is Platform.TIKTOK and cached is not original_cache
            ):
                await self.db.put_media_cache(cached, ttl_seconds=self.settings.media_cache_ttl_seconds)
            return True
        # Unusable file_ids rejected by Telegram: evict and extract fresh before any media has been sent.
        await self.db.delete_media_cache(job.platform, validated.post_id, job.delivery_mode, cached.video_cap_bytes)
        return False

    async def _wait_for_inflight(self, handle: JobHandle, event: asyncio.Event) -> None:
        wait_ev = asyncio.create_task(event.wait())
        wait_cancel = asyncio.create_task(handle.cancel_event.wait())
        try:
            done, pending = await asyncio.wait(
                {wait_ev, wait_cancel},
                timeout=float(self.settings.extraction_timeout_seconds),
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if wait_cancel in done:
                self._raise_if_cancelled(handle)
        finally:
            for task in (wait_ev, wait_cancel):
                if not task.done():
                    task.cancel()
            await asyncio.gather(wait_ev, wait_cancel, return_exceptions=True)

    def _is_reel_owner_dm(self, job, validated: ValidatedUrl) -> bool:
        return (
            not self.settings.instagram_session_for_public_posts
            and job.platform is Platform.INSTAGRAM
            and validated.post_hint in {"reel", "post"}
            and job.owner_id > 0
            and job.chat_id == job.owner_id
            and job.owner_id in self.settings.instagram_reel_owner_ids
        )

    def _get_negative_cache(self, key: tuple[str, str]) -> BotError | None:
        hit = self._neg_cache.get(key)
        if hit is None:
            return None
        err, expires_at = hit
        if expires_at > time.monotonic():
            self._neg_cache.move_to_end(key)
            return err
        self._neg_cache.pop(key, None)
        return None

    def _put_negative_cache(self, key: tuple[str, str], err: BotError) -> None:
        self._neg_cache[key] = (err, time.monotonic() + _NEGATIVE_CACHE_TTL_SECONDS)
        self._neg_cache.move_to_end(key)
        while len(self._neg_cache) > _NEGATIVE_CACHE_MAX_ENTRIES:
            self._neg_cache.popitem(last=False)

    async def _deliver_post(self, handle: JobHandle, validated: ValidatedUrl, workspace: Path, ctx: RunContext) -> None:
        job_id = handle.job.id
        job = await self.db.get_job(job_id) or handle.job
        # 1. Pre-extraction Telegram file_id cache hit (public non-Story posts only).
        if await self._try_deliver_cached(handle, validated, workspace, ctx):
            return

        cacheable = bool(
            self.settings.media_cache_ttl_seconds > 0
            and getattr(self.deliverer, "deliver_cached", None) is not None
            and validated.post_id
            and validated.post_hint != "story"
        )
        neg_eligible = (
            cacheable
            and validated.post_id is not None
            and job.parent_job_id is None
            and not self._is_reel_owner_dm(job, validated)
        )
        neg_key = (job.platform.value, validated.post_id) if (neg_eligible and validated.post_id is not None) else None
        if neg_key is not None and (cached_err := self._get_negative_cache(neg_key)) is not None:
            raise cached_err

        flight_key: tuple[str, str, str, int, bool] | None = None
        flight: _InFlight | None = None
        if cacheable and validated.post_id is not None:
            flight_key = (
                job.platform.value,
                validated.post_id,
                job.delivery_mode.value,
                job.video_cap_bytes or 0,
                bool(job.inline_photos),
            )
            # Single-flight coalescing: avoid duplicate downloads/transcodes when many users send the same viral link.
            while (leader := self._inflight.get(flight_key)) is not None:
                await self._wait_for_inflight(handle, leader.event)
                self._raise_if_cancelled(handle)
                if neg_eligible and leader.error is not None:
                    raise leader.error
                if await self._try_deliver_cached(handle, validated, workspace, ctx):
                    return
                if neg_key is not None and (cached_err := self._get_negative_cache(neg_key)) is not None:
                    raise cached_err
            flight = _InFlight()
            self._inflight[flight_key] = flight

        try:
            try:
                direct_outcome = await self._extract(handle, validated, workspace, ctx)
            except BotError as err:
                if neg_key is not None and err.code in _COALESCIBLE_FAILURES:
                    shared = BotError(err.code, reason=err.reason)
                    if flight is not None:
                        flight.error = shared
                    self._put_negative_cache(neg_key, shared)
                raise

            if direct_outcome is not None:
                ctx.outcome = direct_outcome
                ctx.direct_url = True
                total_items = ctx.expected_count or len(direct_outcome.confirmed_positions)
                ctx.state = _decide_direct_state(total_items, direct_outcome)
                cached_ok, items = False, None
                if ctx.state is JobState.FAILED:
                    code = next(iter(direct_outcome.failure_codes.values()), ErrorCode.UPLOAD_FAILED)
                    ctx.error = BotError(code)
                elif ctx.state is JobState.COMPLETED:
                    cached_ok, items = await self._store_media_cache(job, ctx, expected=ctx.expected_count)
                await self._finalize_inline(job, ctx, items, carousel_cached=cached_ok)
                return

            self._raise_if_cancelled(handle)
            assert ctx.result is not None
            ctx.expected_count = ctx.result.expected_count
            cur = await self.db.get_job(job_id)
            if cur is None or cur.state is JobState.RUNNING:
                await self.db.transition(job_id, JobState.PREPARING, expected_count=ctx.result.expected_count)
            ctx.result = self._validate_assets(workspace, ctx.result)

            cur = await self.db.get_job(job_id)
            if cur is None or cur.state is JobState.PREPARING:
                await self.db.transition(job_id, JobState.UPLOADING)
            self._fire_status(ctx, job, messages.SENDING)
            start = time.monotonic()
            try:
                ctx.outcome = await self.deliverer.deliver(
                    await self.db.get_job(job_id) or job, handle.request, ctx.result, workspace
                )
            finally:
                ctx.telegram_s = round(time.monotonic() - start, 1)
            ctx.state = decide_final_state(ctx.result, ctx.outcome)
            cached_ok, items = False, None
            if ctx.state is JobState.FAILED:
                code = next(iter(ctx.outcome.failure_codes.values()), ErrorCode.UPLOAD_FAILED)
                ctx.error = BotError(code)
            elif ctx.state is JobState.COMPLETED and ctx.result.completeness == "complete":
                cached_ok, items = await self._store_media_cache(job, ctx, expected=ctx.result.expected_count)
            elif (take_fn := getattr(self.deliverer, "take_confirmed_cache_items", None)) is not None:
                items = take_fn(job.id)
            await self._finalize_inline(job, ctx, items, carousel_cached=cached_ok)
        finally:
            if flight_key is not None and flight is not None:
                if self._inflight.get(flight_key) is flight:
                    del self._inflight[flight_key]
                flight.event.set()

    async def _fill_cached_post_details(
        self, handle: JobHandle, validated: ValidatedUrl, workspace: Path, cached: CachedPost
    ) -> CachedPost:
        """Refresh Instagram counts or backfill missing TikTok captions before reusing Telegram media."""
        if cached.platform is Platform.INSTAGRAM:
            details = await self._refresh_instagram_details(handle, validated, workspace, cached.post_id)
            return dataclasses.replace(cached, post_details=details) if details is not None else cached
        if (
            cached.platform is not Platform.TIKTOK
            or (cached.post_details is not None and cached.post_details.description is not None)
            or time.monotonic() < self._tiktok_retry_at
        ):
            return cached
        details = await self._discover_cached_post_details(
            self._resolved_request(handle, validated), workspace, cached.post_id
        )
        return dataclasses.replace(cached, post_details=details) if details is not None else cached

    def _remember_instagram_details(self, post_id: str, details: PostDetails | None, ttl: float) -> None:
        self._instagram_details[post_id] = (details, time.monotonic() + ttl)
        self._instagram_details.move_to_end(post_id)
        if len(self._instagram_details) > _INSTAGRAM_DETAILS_CACHE_LIMIT:
            self._instagram_details.popitem(last=False)

    async def _refresh_instagram_details(
        self, handle: JobHandle, validated: ValidatedUrl, workspace: Path, post_id: str
    ) -> PostDetails | None:
        while (pending := self._instagram_details_inflight.get(post_id)) is not None:
            await self._wait_for_inflight(handle, pending)
        previous = self._instagram_details.get(post_id)
        if previous is not None and previous[1] > time.monotonic():
            self._instagram_details.move_to_end(post_id)
            return previous[0]

        pending = asyncio.Event()
        self._instagram_details_inflight[post_id] = pending
        try:
            # Original-mode discovery skips Instagram's CDN probes for Telegram video compatibility.
            request = self._resolved_request(handle, validated).model_copy(
                update={"delivery_mode": DeliveryMode.ORIGINAL, "video_cap_bytes": None}
            )
            details = await self._discover_cached_post_details(request, workspace, post_id)
            if details is not None:
                self._remember_instagram_details(post_id, details, _INSTAGRAM_DETAILS_TTL_SECONDS)
                return details
            last_known = previous[0] if previous is not None else None
            self._remember_instagram_details(post_id, last_known, _INSTAGRAM_DETAILS_RETRY_SECONDS)
            return last_known
        finally:
            del self._instagram_details_inflight[post_id]
            pending.set()

    async def _discover_cached_post_details(
        self, request: ExtractionRequest, workspace: Path, post_id: str
    ) -> PostDetails | None:
        timeout = min(self.settings.extraction_timeout_seconds, _POST_DETAILS_TIMEOUT_SECONDS)
        try:
            async with asyncio.timeout(timeout):
                manifest = await self.extractor.discover(request, workspace, Deadline(timeout))
        except BotError as err:
            if request.platform is Platform.TIKTOK and err.code is ErrorCode.RATE_LIMITED:
                self._pause_tiktok(err)
            return None
        except TimeoutError:
            return None
        except Exception as exc:
            log_event(log, logging.DEBUG, "post details unavailable", error_type=type(exc).__name__)
            return None
        if (
            manifest.platform is request.platform
            and manifest.post_id == post_id
            and manifest.access is Access.PERMITTED_PUBLIC
        ):
            details = manifest.post_details
            if request.platform is Platform.TIKTOK and (details is None or details.description is None):
                return PostDetails(description="")
            return details
        return None

    async def _deliver_audio(
        self, handle: JobHandle, validated: ValidatedUrl, workspace: Path, ctx: RunContext
    ) -> None:
        s = self.settings
        job = handle.job
        request = self._resolved_request(handle, validated)
        from_video = not (
            job.platform is Platform.TIKTOK
            and job.delivery_mode is DeliveryMode.MEDIA
            and job.parent_job_id is not None
        )

        async def attempt() -> Soundtrack:
            self.workspaces.clear(workspace)
            deadline = Deadline(s.extraction_timeout_seconds)
            try:
                async with asyncio.timeout(s.extraction_timeout_seconds + 5):
                    track = await self.extractor.fetch_soundtrack(
                        request, workspace, deadline, max_bytes=s.max_temp_bytes_per_job, from_video=from_video
                    )
            except TimeoutError:
                raise BotError(ErrorCode.DOWNLOAD_TIMEOUT, "hard audio extraction timeout") from None
            if track is None:
                if not from_video:
                    raise BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, reason="soundtrack_unavailable")
                raise BotError(ErrorCode.MEDIA_INVALID, reason="audio_conversion_failed")
            return track

        start = time.monotonic()
        try:
            track = await self._retry_extraction(validated.platform, attempt)
        finally:
            ctx.extraction_s = round(time.monotonic() - start, 1)
        self._raise_if_cancelled(handle)
        await self._advance_to_uploading(job.id, 1)
        self._fire_status(ctx, job, messages.SENDING)
        start = time.monotonic()
        try:
            ctx.outcome = await self.deliverer.deliver_audio(job, track, workspace)
        finally:
            ctx.telegram_s = round(time.monotonic() - start, 1)
        ctx.state = _decide_direct_state(1, ctx.outcome)
        if ctx.state is JobState.FAILED:
            ctx.error = BotError(next(iter(ctx.outcome.failure_codes.values()), ErrorCode.UPLOAD_FAILED))

    async def _store_media_cache(self, job, ctx: RunContext, *, expected: int | None) -> tuple[bool, list | None]:
        take_fn = getattr(self.deliverer, "take_confirmed_cache_items", None)
        items = take_fn(job.id) if take_fn is not None else None
        if (
            ctx.owner_only
            or self.settings.media_cache_ttl_seconds <= 0
            or not ctx.resolved_post_id
            or ctx.resolved_post_hint == "story"
            or not items
        ):
            return False, items
        # Never let a user with "Original photo files" overwrite the shared MEDIA cache entry with
        # document file_ids (which breaks cache hits for default inline-photo users and Inline Mode).
        if (
            job.delivery_mode is DeliveryMode.MEDIA
            and not job.inline_photos
            and any(i.kind is ItemKind.PHOTO for i in items)
        ):
            return False, items
        details = ctx.result.post_details if ctx.result is not None else ctx.direct_post_details
        if details is None and job.platform in {Platform.TIKTOK, Platform.INSTAGRAM}:
            # Record that the extractor checked this post and didn't find a caption.
            details = PostDetails(description="")
        if (
            job.platform is Platform.INSTAGRAM
            and ctx.resolved_post_id not in self._instagram_details
            and ctx.resolved_post_id not in self._instagram_details_inflight
        ):
            self._remember_instagram_details(ctx.resolved_post_id, details, _INSTAGRAM_DETAILS_TTL_SECONDS)
        await self.db.put_media_cache(
            CachedPost(
                platform=job.platform,
                post_id=ctx.resolved_post_id,
                delivery_mode=job.delivery_mode,
                expected_count=expected,
                items=items,
                video_cap_bytes=job.video_cap_bytes,
                post_details=details,
            ),
            ttl_seconds=self.settings.media_cache_ttl_seconds,
        )
        return True, items

    async def _finalize_inline(self, job, ctx: RunContext, items: list | None, *, carousel_cached: bool) -> None:
        finalize = getattr(self.deliverer, "finalize_inline", None)
        targets = getattr(self.deliverer, "inline_targets", None)
        if finalize is None or not isinstance(targets, dict) or job.id not in targets:
            return
        if ctx.state in {JobState.COMPLETED, JobState.PARTIAL, JobState.UNVERIFIED}:
            if not await finalize(job, items, carousel_cached=carousel_cached):
                ctx.state = JobState.FAILED
                ctx.error = BotError(ErrorCode.UPLOAD_FAILED)

    @staticmethod
    def _raise_if_cancelled(handle: JobHandle) -> None:
        if handle.cancel_event.is_set():
            raise BotError(ErrorCode.CANCELLED)

    # ------------------------------------------------------------------ extraction
    @staticmethod
    def _resolved_request(handle: JobHandle, validated: ValidatedUrl) -> ExtractionRequest:
        return handle.request.model_copy(
            update={
                "extraction_url": validated.extraction_url,
                "resolved_url": validated.extraction_url,
                "post_hint": validated.post_hint,
            }
        )

    def _pause_tiktok(self, error: BotError) -> BotError:
        now = time.monotonic()
        cutoff = now - _TIKTOK_429_WINDOW_SECONDS
        while self._tiktok_429_times and self._tiktok_429_times[0] <= cutoff:
            self._tiktok_429_times.popleft()
        self._tiktok_429_times.append(now)
        has_proxy = bool(self.settings.egress_proxy_url)
        threshold = _TIKTOK_PROXY_429_THRESHOLD if has_proxy else _TIKTOK_DIRECT_429_THRESHOLD
        if len(self._tiktok_429_times) < threshold:
            # A solitary 429 (or one bad rotating-proxy exit IP) must not black out TikTok for all users.
            return error
        base_cooldown = 15.0 if has_proxy else 30.0
        cooldown = max(base_cooldown, min(error.retry_after or base_cooldown, 120.0))
        self._tiktok_retry_at = max(self._tiktok_retry_at, now + cooldown)
        self._tiktok_429_times.clear()
        remaining = self._tiktok_retry_at - now
        log_event(
            log,
            logging.WARNING,
            "pausing TikTok extraction after repeated rate limits",
            upstream_reason=error.reason,
            retry_after_s=round(remaining, 1),
            has_proxy=has_proxy,
        )
        return BotError(ErrorCode.RATE_LIMITED, reason="tiktok_cooldown", retry_after=remaining)

    async def _retry_extraction[T](
        self,
        platform: Platform,
        attempt: Callable[[], Awaitable[T]],
        *,
        on_retry: Callable[[int, float, BaseException], None] | None = None,
    ) -> T:
        async def guarded_attempt() -> T:
            if platform is not Platform.TIKTOK:
                return await attempt()
            remaining = self._tiktok_retry_at - time.monotonic()
            if remaining > 0:
                raise BotError(ErrorCode.RATE_LIMITED, reason="tiktok_cooldown", retry_after=remaining)
            try:
                return await attempt()
            except BotError as error:
                if error.code is not ErrorCode.RATE_LIMITED:
                    raise
                raise self._pause_tiktok(error) from None

        return await retry_async(
            guarded_attempt,
            max_retries=self.settings.retry_max_attempts,
            base_delay=self.settings.retry_base_delay_seconds,
            max_delay=self.settings.retry_max_delay_seconds,
            sleep=self._sleep,
            on_retry=on_retry,
        )

    async def _resolve_short_link(self, handle: JobHandle, validated: ValidatedUrl, ctx: RunContext) -> ValidatedUrl:
        s = self.settings

        async def attempt() -> ValidatedUrl:
            deadline = Deadline(s.extraction_timeout_seconds)
            t0 = time.monotonic()
            try:
                async with asyncio.timeout(s.extraction_timeout_seconds + 5):
                    return await self.extractor.resolve(validated, deadline)
            except TimeoutError:
                raise BotError(ErrorCode.DOWNLOAD_TIMEOUT, "short link resolution timed out") from None
            finally:
                ctx.resolve_s = round(time.monotonic() - t0, 1)

        return await self._retry_extraction(validated.platform, attempt)

    async def _extract(
        self, handle: JobHandle, validated: ValidatedUrl, workspace: Path, ctx: RunContext
    ) -> DeliveryOutcome | None:
        s = self.settings
        job_id = handle.job.id
        direct_candidates_fn = getattr(self.extractor, "direct_url_candidates", None)
        deliver_direct_fn = getattr(self.deliverer, "deliver_direct_urls", None)
        extract_elapsed = 0.0

        def on_retry(n: int, delay: float, exc: BaseException) -> None:
            log_event(
                log,
                logging.WARNING,
                "retrying extraction",
                job_id=job_id,
                attempt=n,
                delay=round(delay, 1),
                error=getattr(getattr(exc, "code", None), "value", type(exc).__name__),
            )

        async def discover_step(request: ExtractionRequest, deadline: Deadline) -> PostManifest:
            t0 = time.monotonic()
            try:
                manifest = await self.extractor.discover(request, workspace, deadline)
            finally:
                ctx.discover_s = round(time.monotonic() - t0, 1)
            self._check_manifest(manifest, request)
            ctx.owner_only = manifest.access is Access.PERMITTED_OWNER
            ctx.resolved_post_id = ctx.resolved_post_id or manifest.post_id
            if manifest.post_type is PostType.STORY:
                ctx.resolved_post_hint = "story"
            inline_targets = getattr(self.deliverer, "inline_targets", None)
            target = inline_targets.get(job_id) if isinstance(inline_targets, dict) else None
            if target is not None:
                target.post_id = ctx.resolved_post_id
                target.is_story = ctx.resolved_post_hint == "story"
            return manifest

        async def fetch_step(
            request: ExtractionRequest, manifest: PostManifest, deadline: Deadline
        ) -> ExtractionResult:
            t0 = time.monotonic()
            try:
                return await self.extractor.fetch(request, manifest, workspace, deadline)
            finally:
                ctx.fetch_s = round(time.monotonic() - t0, 1)

        async def initial_attempt() -> tuple[
            ExtractionRequest, PostManifest, list[Any] | None, ExtractionResult | None
        ]:
            self.workspaces.clear(workspace)  # a retry must not see the previous attempt's partials
            deadline = Deadline(s.extraction_timeout_seconds)
            try:
                async with asyncio.timeout(s.extraction_timeout_seconds + 5):
                    request = self._resolved_request(handle, validated)
                    manifest = await discover_step(request, deadline)

                    # Optional fast path: probe CDN URLs inside the extraction timeout, then
                    # return before calling Telegram so direct-URL sends are never wrapped in the
                    # extraction timeout or replayed by `_retry_extraction`.
                    if (
                        not ctx.owner_only
                        and s.direct_telegram_url
                        and request.delivery_mode is DeliveryMode.MEDIA
                        and request.video_cap_bytes is None
                        and direct_candidates_fn is not None
                        and deliver_direct_fn is not None
                    ):
                        candidates = await direct_candidates_fn(request.job_id, manifest, deadline)
                        if candidates:
                            return request, manifest, candidates, None

                    return request, manifest, None, await fetch_step(request, manifest, deadline)
            except TimeoutError:
                raise BotError(ErrorCode.DOWNLOAD_TIMEOUT, "hard extraction timeout") from None

        async def run_extraction[T](attempt_fn: Callable[[], Awaitable[T]]) -> T:
            nonlocal extract_elapsed
            t0 = time.monotonic()
            try:
                out = await self._retry_extraction(validated.platform, attempt_fn, on_retry=on_retry)
            except BotError as err:
                if err.code in {ErrorCode.EXTRACTOR_CHANGED, ErrorCode.DOWNLOAD_TIMEOUT}:
                    self.consecutive_extraction_failures += 1
                raise
            finally:
                extract_elapsed += time.monotonic() - t0
                ctx.extraction_s = round(extract_elapsed, 1)
            self.consecutive_extraction_failures = 0
            return out

        request, manifest, candidates, result = await run_extraction(initial_attempt)

        if candidates is not None and deliver_direct_fn is not None:
            self._raise_if_cancelled(handle)
            await self._advance_to_uploading(job_id, manifest.expected_count)
            cur_job = await self.db.get_job(job_id) or handle.job
            self._fire_status(ctx, cur_job, messages.SENDING)
            tg0 = time.monotonic()
            try:
                outcome = await deliver_direct_fn(cur_job, candidates, post_details=manifest.post_details)
            except TimeoutError:
                positions = [c.position for c in candidates]
                await self.db.record_delivery(job_id, 0, positions, "unknown", [], ErrorCode.DELIVERY_UNKNOWN)
                outcome = DeliveryOutcome(unknown_positions=positions)
            finally:
                ctx.telegram_s = round(time.monotonic() - tg0, 1)
            if outcome is not None:
                ctx.expected_count = manifest.expected_count
                ctx.direct_post_details = manifest.post_details
                return outcome

            # Telegram definitely rejected the direct URL (TelegramBadRequest -> None): fall back
            # to local download + upload. Reuse the already-discovered manifest on the first try;
            # any retry re-discovers so expired CDN URLs / popped discovery caches refresh.
            self._raise_if_cancelled(handle)
            cached_manifest: PostManifest | None = manifest

            async def fallback_attempt() -> ExtractionResult:
                nonlocal cached_manifest
                self.workspaces.clear(workspace)
                deadline = Deadline(s.extraction_timeout_seconds)
                try:
                    async with asyncio.timeout(s.extraction_timeout_seconds + 5):
                        cur_manifest = cached_manifest
                        cached_manifest = None
                        if cur_manifest is None:
                            cur_manifest = await discover_step(request, deadline)
                        return await fetch_step(request, cur_manifest, deadline)
                except TimeoutError:
                    raise BotError(ErrorCode.DOWNLOAD_TIMEOUT, "hard extraction timeout") from None

            result = await run_extraction(fallback_attempt)

        ctx.result = result
        return None

    def _check_manifest(self, manifest: PostManifest, request: ExtractionRequest) -> None:
        owner_reel = (
            manifest.access is Access.PERMITTED_OWNER
            and manifest.platform is request.platform is Platform.INSTAGRAM
            and request.post_hint in {"reel", "post"}
            and request.owner_id > 0
            and request.chat_id == request.owner_id
            and request.owner_id in self.settings.instagram_reel_owner_ids
        )
        if manifest.access is not Access.PERMITTED_PUBLIC and not owner_reel:
            raise BotError(ErrorCode.ACCESS_RESTRICTED, f"access={manifest.access.value}")
        limit = self.settings.max_items_per_job
        count = max(len(manifest.items), manifest.expected_count or 0)
        if count > limit:
            raise BotError(ErrorCode.LIMIT_EXCEEDED, f"{count} items > limit {limit}")

    def _validate_assets(self, workspace: Path, result: ExtractionResult) -> ExtractionResult:
        """Re-check everything the (untrusted) extractor reported before it can be sent."""
        s = self.settings
        if len(result.assets) > s.max_items_per_job:
            raise BotError(ErrorCode.LIMIT_EXCEEDED, "too many items")
        checked, total = [], 0
        for asset in result.assets:
            real = self.workspaces.resolve_inside(workspace, asset.local_path)
            actual = real.stat().st_size
            if actual != asset.size_bytes or actual == 0:
                raise BotError(ErrorCode.MEDIA_INVALID, "reported size does not match file", position=asset.position)
            total += actual
            checked.append(asset.model_copy(update={"local_path": real}))
        if total > s.max_temp_bytes_per_job:
            raise BotError(ErrorCode.LIMIT_EXCEEDED, "temporary byte budget exceeded")
        return result.model_copy(update={"assets": checked})

    # ------------------------------------------------------------------ finishing
    async def _finish(self, handle: JobHandle, ctx: RunContext, started: float) -> None:
        job_id = handle.job.id
        state = ctx.state or JobState.FAILED
        error_code = ctx.error.code if ctx.error else (ErrorCode.INTERRUPTED if state is JobState.INTERRUPTED else None)
        try:
            job = await self.db.transition(job_id, state, error_code=error_code)
        except IllegalTransitionError:
            job = await self.db.get_job(job_id) or handle.job
        # Re-read counters: the deliverer persisted confirmed batches even if it never returned.
        job = await self.db.get_job(job_id) or job
        if job.state is JobState.COMPLETED:
            try:
                await self.db.increment_user_downloads(job.owner_id)
            except Exception as exc:
                log_event(
                    log, logging.DEBUG, "could not increment user download counter", error_type=type(exc).__name__
                )

        outcome = ctx.outcome
        result = ctx.result
        report = FinalReport(
            state=job.state,
            original_url=job.original_url,
            batch=ctx.batch,
            delivered=job.delivered_count,
            expected=(result.expected_count if result and result.expected_count is not None else job.expected_count),
            omitted_positions=[o.position for o in (result.omissions if result else []) if o.position is not None],
            failed_positions=list(outcome.failed_positions) if outcome else [],
            unknown_positions=list(outcome.unknown_positions) if outcome else [],
            failure_codes=list(outcome.failure_codes.values()) if outcome else [],
            error=ctx.error,
            retry_offered=bool(
                job.state in {JobState.INTERRUPTED, JobState.DELIVERY_UNKNOWN}
                or (job.state is JobState.FAILED and ctx.error is not None and ctx.error.owner_retryable)
            ),
        )
        log_event(
            log,
            logging.INFO,
            "job finished",
            job_id=job_id,
            platform=job.platform.value,
            state=job.state.value,
            delivered=job.delivered_count,
            expected=report.expected,
            error_code=error_code.value if isinstance(error_code, ErrorCode) else error_code,
            error_reason=ctx.error.reason if ctx.error else None,
            cache_hit=ctx.cache_hit,
            direct_url=ctx.direct_url,
            resolve_s=ctx.resolve_s,
            discover_s=ctx.discover_s,
            fetch_s=ctx.fetch_s,
            extraction_s=ctx.extraction_s,
            telegram_s=ctx.telegram_s,
            media_bytes=sum(asset.size_bytes for asset in ctx.result.assets) if ctx.result is not None else None,
            duration_s=round(time.monotonic() - started, 1),
        )
        if ctx.status_tasks:
            await asyncio.gather(*ctx.status_tasks, return_exceptions=True)
            ctx.status_tasks.clear()
        try:
            await self.notifier.finish(job, report)
        except Exception as exc:
            log_event(log, logging.WARNING, "could not send final status", job_id=job_id, error_type=type(exc).__name__)
