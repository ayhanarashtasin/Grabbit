"""Telegram delivery (T04.4, T04.5, T04.6, T04.8, T04.10).

Executes a `DeliveryPlan` against the Bot API and reports an honest `DeliveryOutcome`.

Principles
* Uploads read from a file DESCRIPTOR opened with O_NOFOLLOW and verified (regular file, expected size)
  after validation, so the untrusted worker cannot swap a path for a symlink to a bot secret in between.
* Outcomes are classified, never assumed. A definite Telegram rejection (400/403/413/429) means nothing
  was delivered; a network error / timeout / 5xx is AMBIGUOUS - the message may have been sent - and is
  recorded as `unknown`, after which no further batch is sent and nothing is replayed automatically.
* 429 (flood wait) is the one retryable case: Telegram guarantees it processed nothing, so waiting the
  requested time and repeating is safe. Bounded to two retries.
* If Telegram refuses an inline photo or video (400), the same bytes are re-sent once as a document - a
  lossless fallback, never a re-encode.
* Each batch outcome is written to PostgreSQL immediately, so even a crash mid-album leaves an accurate
  record of what was confirmed; a cancellation during an in-flight send is recorded as `unknown`.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import sys
import time
from collections import OrderedDict
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import aiohttp
from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramEntityTooLarge,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
    TelegramUnauthorizedError,
)
from aiogram.types import (
    BufferedInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputFile,
    InputMediaDocument,
    InputMediaPhoto,
    InputMediaVideo,
    Message,
    MessageEntity,
    ReplyParameters,
)

from app.bot.context import InlineTarget
from app.bot.inline import INLINE_CAPTION_LIMIT, build_input_media
from app.bot.keyboards import inline_carousel_keyboard, media_keyboard
from app.bot.messages import original_link_line
from app.config import Settings
from app.core.contracts import (
    Completeness,
    DeliveryMode,
    DeliveryOutcome,
    ExtractionRequest,
    ExtractionResult,
    ItemKind,
    JobRecord,
    Platform,
    PostDetails,
    Soundtrack,
)
from app.core.errors import BotError, ErrorCode
from app.extractors.base import DirectUrlItem
from app.logging_setup import log_event
from app.media.delivery_plan import (
    GROUP_MAX,
    Caps,
    CaptionLink,
    PlannedItem,
    QuoteSpan,
    SendAs,
    Step,
    chunk,
    fits_inline_photo,
    plan_attribution,
    plan_delivery,
    utf16_length,
)
from app.media.probe import HASH_VIDEO_LIMIT, _jpeg_header
from app.media.x_screenshot import XScreenshotWorker, capture_x_post
from app.services.cleanup import WorkspaceManager
from app.storage.db import CachedMediaItem, CachedPost, CachedScreenshot, Database

log = logging.getLogger(__name__)
MAX_FLOOD_RETRIES = 2
MAX_FLOOD_WAIT = 60.0
RECENT_FILE_LIMIT = 128
DELIVERED_CACHE_LIMIT = 64
# 64 KiB avoids Windows ProactorEventLoop drain stalls; 512 KiB cuts POSIX asyncio.to_thread hops 8x.
DEFAULT_UPLOAD_CHUNK_BYTES = (64 << 10) if sys.platform == "win32" else (512 << 10)
_MAX_AUDIO_THUMBNAIL_BYTES = 200_000
_MAX_AUDIO_THUMBNAIL_EDGE = 320
_SAFE_AUDIO_FILENAME_RE = re.compile(r"[^A-Za-z0-9 _-]+")


def _safe_filename_part(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(_SAFE_AUDIO_FILENAME_RE.sub("", value).split()).strip(" .-_")


def _audio_filename(job: JobRecord, soundtrack: Soundtrack, *, requested: bool, is_photo_soundtrack: bool) -> str:
    if soundtrack.title or soundtrack.performer:
        performer = _safe_filename_part(soundtrack.performer)
        title = _safe_filename_part(soundtrack.title)
        if performer and title:
            stem = title if performer.casefold() in title.casefold() else f"{performer} - {title}"
        else:
            stem = performer or title
        stem = stem[:64].rstrip(" .-_")
        if stem:
            return f"{stem}.mp3"
        prefix = "tiktok" if (not requested or is_photo_soundtrack) else job.platform.value
        return f"{prefix}_{job.id[:8]}.mp3"
    return "tiktok_soundtrack.mp3" if (not requested or is_photo_soundtrack) else f"{job.platform.value}_audio.mp3"

type FileKey = tuple[int, int, SendAs, str | None, str | None]


@dataclass(frozen=True)
class SendItem:
    send_as: SendAs
    ref: InputFile | str
    width: int | None = None
    height: int | None = None
    duration: float | None = None


def _extract_media_ref(message: Message, send_as: SendAs) -> tuple[str | None, SendAs]:
    if send_as is SendAs.PHOTO:
        media = max(
            message.photo or (), key=lambda photo: (photo.width * photo.height, photo.file_size or 0), default=None
        )
        return (media.file_id if media and media.file_id else None), send_as
    if send_as is SendAs.VIDEO:
        if message.video and message.video.file_id:
            return message.video.file_id, SendAs.VIDEO
        # Telegram converts silent MP4s (e.g. X GIFs and silent IG Reels) into `message.animation`.
        anim = getattr(message, "animation", None)
        if anim and anim.file_id:
            return anim.file_id, SendAs.ANIMATION
        return None, send_as
    if send_as is SendAs.ANIMATION:
        anim = getattr(message, "animation", None)
        return (anim.file_id if anim and anim.file_id else None), SendAs.ANIMATION
    media = message.document
    return (media.file_id if media and media.file_id else None), send_as


class FdInputFile(InputFile):
    """Streams an already-validated file descriptor. Re-readable (positional reads), so a flood-wait
    retry can send the same file again without reopening any path."""

    def __init__(self, fd: int, filename: str, size: int, chunk_size: int = DEFAULT_UPLOAD_CHUNK_BYTES) -> None:
        super().__init__(filename=filename, chunk_size=chunk_size)
        self._fd = fd
        self._size = size
        self.read_sha256: str | None = None

    @property
    def size(self) -> int:
        return self._size

    def _read_at(self, offset: int, n: int) -> bytes:
        if hasattr(os, "pread"):
            return os.pread(self._fd, n, offset)
        os.lseek(self._fd, offset, os.SEEK_SET)  # Windows: os.pread unavailable
        return os.read(self._fd, n)

    async def read(self, bot: Bot) -> AsyncGenerator[bytes, None]:
        self.read_sha256 = None
        digest = hashlib.sha256() if self._size <= HASH_VIDEO_LIMIT else None
        offset = 0
        while offset < self._size:
            chunk_bytes = await asyncio.to_thread(self._read_at, offset, min(self.chunk_size, self._size - offset))
            if not chunk_bytes:
                break
            offset += len(chunk_bytes)
            if digest is not None:
                digest.update(chunk_bytes)
            yield chunk_bytes
        if digest is not None and offset == self._size:
            self.read_sha256 = digest.hexdigest()


@dataclass
class StepResult:
    outcome: str  # "sent" | "failed" | "unknown"
    message_ids: list[int] = field(default_factory=list)
    code: ErrorCode | None = None
    abort: bool = False  # stop sending further batches
    cached_items: list[CachedMediaItem] = field(default_factory=list)

    @classmethod
    def from_messages(cls, sent: Sequence[Message], expected_count: int) -> StepResult:
        message_ids = [message.message_id for message in sent]
        if len(message_ids) != expected_count:
            # We cannot tell which positions arrived. Never replay an ambiguous send.
            return cls("unknown", message_ids=message_ids, code=ErrorCode.DELIVERY_UNKNOWN, abort=True)
        return cls("sent", message_ids=message_ids)


def classify_send_error(exc: BaseException) -> StepResult:
    """Map a Bot API exception to a definite failure or an ambiguous (unknown) outcome."""
    # NOTE: TelegramEntityTooLarge subclasses TelegramNetworkError, so it MUST be checked first: a 413
    # is a definite rejection, while a plain network error is ambiguous.
    if isinstance(exc, TelegramEntityTooLarge):
        return StepResult("failed", code=ErrorCode.FILE_TOO_LARGE)
    if isinstance(exc, TelegramRetryAfter):
        return StepResult("failed", code=ErrorCode.RATE_LIMITED, abort=True)
    if isinstance(exc, TelegramForbiddenError | TelegramUnauthorizedError):
        return StepResult("failed", code=ErrorCode.UPLOAD_FAILED, abort=True)  # blocked/revoked: stop
    if isinstance(exc, TelegramBadRequest):
        return StepResult("failed", code=ErrorCode.UPLOAD_FAILED)
    if isinstance(exc, TelegramNetworkError | TelegramServerError | TimeoutError | aiohttp.ClientError | OSError):
        return StepResult("unknown", code=ErrorCode.DELIVERY_UNKNOWN, abort=True)
    if isinstance(exc, TelegramAPIError):
        return StepResult("unknown", code=ErrorCode.DELIVERY_UNKNOWN, abort=True)  # unrecognised: be conservative
    raise exc


@dataclass
class _Accumulator:
    confirmed: list[int] = field(default_factory=list)
    message_ids: list[int] = field(default_factory=list)
    failed: dict[int, ErrorCode] = field(default_factory=dict)
    unknown: list[int] = field(default_factory=list)


class TelegramDeliverer:
    def __init__(
        self,
        bot: Bot,
        db: Database,
        settings: Settings,
        workspaces: WorkspaceManager,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        inline_targets: dict[str, InlineTarget] | None = None,
    ) -> None:
        self._bot = bot
        self._db = db
        self._s = settings
        self._ws = workspaces
        self._sleep = sleep
        self.inline_targets = inline_targets if inline_targets is not None else {}
        self._file_ids: OrderedDict[FileKey, tuple[str, float]] = OrderedDict()
        self._delivered_cache: OrderedDict[str, list[CachedMediaItem]] = OrderedDict()
        self._screenshot_slot = asyncio.Semaphore(1)  # one-shot browser processes, one at a time
        # Started on the first caption request and stopped when idle.
        self._screenshot_worker = (
            XScreenshotWorker(
                proxy=settings.egress_proxy_url,
                min_free_bytes=settings.min_free_disk_bytes,
                concurrency=settings.x_screenshot_concurrency,
            )
            if settings.x_screenshot_warm
            else None
        )

    async def aclose(self) -> None:
        if self._screenshot_worker is not None:
            await self._screenshot_worker.aclose()

    def take_confirmed_cache_items(self, job_id: str) -> list[CachedMediaItem] | None:
        return self._delivered_cache.pop(job_id, None)

    def _remember_delivered(self, job_id: str, items: list[CachedMediaItem], expected_total: int) -> None:
        if len(items) == expected_total and expected_total > 0 and all(i.file_id for i in items):
            ordered = sorted(items, key=lambda i: i.position)
            self._delivered_cache[job_id] = ordered
            self._delivered_cache.move_to_end(job_id)
            while len(self._delivered_cache) > DELIVERED_CACHE_LIMIT:
                self._delivered_cache.popitem(last=False)

    # ------------------------------------------------------------------ public
    async def deliver(
        self, job: JobRecord, request: ExtractionRequest, result: ExtractionResult, workspace: Path
    ) -> DeliveryOutcome:
        caps = Caps(
            file_bytes=self._s.file_cap_bytes,
            native_hevc=self._s.native_hevc,
            video_bytes=job.video_cap_bytes,
            photo_bytes=self._s.photo_cap_bytes if job.inline_photos else 0,
        )
        plan = plan_delivery(
            result.assets,
            mode=job.delivery_mode,
            caps=caps,
            url=job.original_url,
            platform=job.platform,
            original_button_enabled=await self._db.original_button_enabled(job.owner_id, job.platform),
            expected_count=result.expected_count,
            post_details=result.post_details,
            post_view=job.post_view,
        )
        acc = _Accumulator()
        captured: list[CachedMediaItem] = []
        for r in plan.rejected:
            acc.failed[r.position] = r.code
            log_event(log, logging.INFO, "item not deliverable", job_id=job.id, position=r.position, code=r.code.value)

        stop = False
        is_inline = job.id in self.inline_targets
        lang = await self._db.get_language(job.owner_id)
        soundtrack = (
            job.platform is Platform.TIKTOK
            and job.delivery_mode is DeliveryMode.MEDIA
            and result.expected_count == len(result.assets) == 1
            and result.assets[0].kind is ItemKind.PHOTO
        )
        keyboard = (
            None
            if (is_inline or plan.link_message)
            else media_keyboard(job, original=plan.button_on_media, soundtrack=soundtrack, lang=lang)
        )
        for batch_index, step in enumerate(plan.steps):
            if stop:  # an earlier batch had an uncertain/blocked outcome: do not pile more sends on top
                for pos in step.positions:
                    acc.failed.setdefault(pos, ErrorCode.UPLOAD_FAILED)
                continue
            res = await self._send_step(job, step, workspace, batch_index, keyboard=keyboard, first=batch_index == 0)
            await self._record_batch(job, batch_index, step.positions, res, acc)
            captured += res.cached_items
            stop = res.abort

        if not is_inline and plan.link_message and acc.confirmed:
            await self._send_link_text(job, plan.link_message, plan.button_on_link, acc)
        if not is_inline and plan.overflow_quote and acc.confirmed:
            await self._send_overflow_quote(job, plan.overflow_quote, acc)
        outcome = self._outcome(acc, len(result.assets))
        if outcome.completeness is Completeness.COMPLETE:
            self._remember_delivered(job.id, captured, len(result.assets))
        elif is_inline and captured:
            self._remember_delivered(job.id, captured, len(captured))
        return outcome

    async def deliver_cached(self, job: JobRecord, cached: CachedPost) -> DeliveryOutcome | None:
        """Deliver a previously cached post using Telegram file_ids directly.

        A photo file_id can only be reused in its original Telegram format.
        Returns `None` if the entry is unusable or batch 0 is definitely rejected (`TelegramBadRequest`),
        so the caller can evict it and fall back to fresh extraction before anything has been sent.
        """
        if not self.can_reuse_cached_media(job, cached):
            return None
        items = sorted(cached.items, key=lambda i: i.position)
        target = self.inline_targets.get(job.id)
        if target is not None:
            positions = [i.position for i in items]
            edited = await self._edit_inline(
                target,
                items,
                url=job.original_url,
                platform=job.platform,
                mode=job.delivery_mode,
                carousel_cached=True,
            )
            if edited is None:
                return None  # stale file_id -> caller evicts cache and extracts fresh
            res = (
                StepResult("sent")
                if edited
                else StepResult("failed", code=ErrorCode.UPLOAD_FAILED, abort=True)
            )
            acc = _Accumulator()
            await self._record_batch(job, 0, positions, res, acc)
            return self._outcome(acc, len(items))
        batches = chunk(items)
        has_photo = any(i.kind is ItemKind.PHOTO for i in items)
        attribution = plan_attribution(
            job.original_url,
            [len(batch) for batch in batches],
            platform=job.platform,
            mode=job.delivery_mode,
            has_photo=has_photo,
            original_button_enabled=await self._db.original_button_enabled(job.owner_id, job.platform),
            expected_count=cached.expected_count,
            post_details=cached.post_details,
            post_view=job.post_view,
        )

        acc = _Accumulator()
        stop = False
        lang = await self._db.get_language(job.owner_id)
        soundtrack = (
            job.platform is Platform.TIKTOK
            and job.delivery_mode is DeliveryMode.MEDIA
            and cached.expected_count == len(items) == 1
            and items[0].kind is ItemKind.PHOTO
        )
        kb = (
            None
            if attribution.link_message
            else media_keyboard(job, original=attribution.button_on_media, soundtrack=soundtrack, lang=lang)
        )
        for batch_index, (batch, caption) in enumerate(zip(batches, attribution.captions, strict=True)):
            positions = [i.position for i in batch]
            if stop:
                for pos in positions:
                    acc.failed.setdefault(pos, ErrorCode.UPLOAD_FAILED)
                continue
            specs = [
                SendItem(SendAs(item.send_as), item.file_id, item.width, item.height, item.duration_seconds)
                for item in batch
            ]
            try:
                sent = await self._send_batch(
                    job,
                    specs,
                    caption,
                    kb,
                    first=batch_index == 0,
                    quote=attribution.quote if batch_index == 0 else None,
                    caption_link=attribution.caption_link if batch_index == 0 else None,
                )
            except asyncio.CancelledError:
                await self._db.record_delivery(job.id, batch_index, positions, "unknown", [], ErrorCode.CANCELLED)
                raise
            except TelegramBadRequest:
                if batch_index == 0 and not acc.confirmed:
                    bad_fids = {i.file_id for i in batch}
                    for k in [k for k, (fid, _exp) in self._file_ids.items() if fid in bad_fids]:
                        self._file_ids.pop(k, None)
                    return None  # stale file_id, nothing was sent -> caller evicts & extracts fresh
                res = StepResult("failed", code=ErrorCode.UPLOAD_FAILED)
            except Exception as exc:
                res = classify_send_error(exc)
            else:
                res = StepResult.from_messages(sent, len(specs))
            await self._record_batch(job, batch_index, positions, res, acc)
            stop = res.abort

        if attribution.link_message and acc.confirmed:
            await self._send_link_text(job, attribution.link_message, attribution.button_on_link, acc)
        if attribution.overflow_quote and acc.confirmed:
            await self._send_overflow_quote(job, attribution.overflow_quote, acc)
        return self._outcome(acc, len(items))

    def can_reuse_cached_media(self, job: JobRecord, cached: CachedPost) -> bool:
        """Check the cached media type and size before any optional detail lookup."""
        cap = job.video_cap_bytes
        return (
            bool(cached.items)
            and all(i.kind is not ItemKind.PHOTO or self._cached_photo_matches(job, i) for i in cached.items)
            and (cap is not None or cached.video_cap_bytes is None)
            and cached.fits_video_cap(min(cap, self._s.file_cap_bytes) if cap is not None else None)
        )

    def _cached_photo_matches(self, job: JobRecord, item: CachedMediaItem) -> bool:
        if not job.inline_photos:
            return item.send_as == SendAs.DOCUMENT.value
        if item.send_as == SendAs.PHOTO.value:
            return True
        return item.send_as == SendAs.DOCUMENT.value and not fits_inline_photo(
            item.size_bytes, item.width, item.height, min(self._s.photo_cap_bytes, self._s.file_cap_bytes)
        )

    async def _record_batch(
        self, job: JobRecord, batch_index: int, positions: list[int], res: StepResult, acc: _Accumulator
    ) -> None:
        await self._db.record_delivery(job.id, batch_index, positions, res.outcome, res.message_ids, res.code)
        if res.outcome == "sent":
            acc.confirmed += positions
            acc.message_ids += res.message_ids
        elif res.outcome == "failed":
            for pos in positions:
                acc.failed[pos] = res.code or ErrorCode.UPLOAD_FAILED
        else:
            acc.unknown += positions

    async def deliver_direct_urls(
        self, job: JobRecord, items: list[DirectUrlItem], *, post_details: PostDetails | None = None
    ) -> DeliveryOutcome | None:
        """Let Telegram fetch public cookie-free CDN URLs for single-batch, video-only Media-mode posts.

        Atomic: only runs on 1..10 items (one Telegram API call). On `TelegramBadRequest` (e.g. URL >20 MB,
        CDN blocked from Telegram DC, or bad codec), nothing was sent and `None` is returned so the caller
        falls back seamlessly to local download + probe + multipart upload.
        """
        if job.delivery_mode is not DeliveryMode.MEDIA or not (1 <= len(items) <= GROUP_MAX):
            return None
        if job.video_cap_bytes is not None or any(i.kind is not ItemKind.VIDEO for i in items):
            return None
        ordered = sorted(items, key=lambda i: i.position)
        if any(it.exceeds_url_cap() for it in ordered):
            return None  # Telegram refuses video URL fetches over 20 MB.

        attribution = plan_attribution(
            job.original_url,
            [len(ordered)],
            platform=job.platform,
            mode=job.delivery_mode,
            has_photo=False,
            original_button_enabled=False,
            post_details=post_details,
            post_view=job.post_view,
        )
        positions = [i.position for i in ordered]
        specs = [SendItem(SendAs.VIDEO, i.url, i.width, i.height, i.duration) for i in ordered]
        is_inline = job.id in self.inline_targets
        lang = await self._db.get_language(job.owner_id)
        keyboard = None if (is_inline or attribution.link_message) else media_keyboard(job, original=False, lang=lang)
        try:
            sent = await self._send_batch(
                job,
                specs,
                attribution.captions[0],
                keyboard,
                first=True,
                quote=attribution.quote,
                caption_link=attribution.caption_link,
            )
        except asyncio.CancelledError:
            await self._db.record_delivery(job.id, 0, positions, "unknown", [], ErrorCode.CANCELLED)
            raise
        except TelegramBadRequest:
            return None  # Telegram definitely did not send; caller falls back to local download+upload
        except Exception as exc:
            res = classify_send_error(exc)
        else:
            res = StepResult.from_messages(sent, len(positions))
        await self._db.record_delivery(job.id, 0, positions, res.outcome, res.message_ids, res.code)
        if res.outcome != "sent":
            acc = _Accumulator()
            if res.outcome == "failed":
                for pos in positions:
                    acc.failed[pos] = res.code or ErrorCode.UPLOAD_FAILED
            else:
                acc.unknown += positions
            return self._outcome(acc, len(ordered))

        acc = _Accumulator(confirmed=list(positions), message_ids=list(res.message_ids))
        captured: list[CachedMediaItem] = []
        for it, msg in zip(ordered, sent, strict=True):
            video = msg.video
            anim = getattr(msg, "animation", None) if not (video and video.file_id) else None
            media = video if (video and video.file_id) else (anim if (anim and anim.file_id) else None)
            if media and media.file_id:
                # Prefer dimensions/duration probed by Telegram on the fetched video/animation.
                actual_send_as = SendAs.VIDEO.value if media is video else SendAs.ANIMATION.value
                captured.append(
                    CachedMediaItem(
                        position=it.position,
                        kind=it.kind,
                        send_as=actual_send_as,
                        file_id=media.file_id,
                        width=media.width or it.width,
                        height=media.height or it.height,
                        duration_seconds=media.duration or it.duration,
                        size_bytes=media.file_size or it.size_bytes,
                    )
                )
        self._remember_delivered(job.id, captured, len(ordered))
        if not is_inline and attribution.link_message:
            await self._send_link_text(job, attribution.link_message, attribution.button_on_link, acc)
        if not is_inline and attribution.overflow_quote:
            await self._send_overflow_quote(job, attribution.overflow_quote, acc)
        return self._outcome(acc, len(ordered))

    async def finalize_inline(
        self, job: JobRecord, items: Sequence[CachedMediaItem] | None, *, carousel_cached: bool
    ) -> bool:
        """Swap an inline placeholder message with the staged media's file_id."""
        target = self.inline_targets.get(job.id)
        if target is None or target.media_edited:
            return True
        if not items:
            return False
        edited = await self._edit_inline(
            target,
            items,
            url=job.original_url,
            platform=job.platform,
            mode=job.delivery_mode,
            carousel_cached=carousel_cached,
        )
        return bool(edited)

    async def _edit_inline(
        self,
        target: InlineTarget,
        items: Sequence[CachedMediaItem],
        *,
        url: str,
        platform: Platform,
        mode: DeliveryMode,
        carousel_cached: bool,
    ) -> bool | None:
        ordered = sorted(items, key=lambda i: i.position)
        total = len(ordered)
        caption = (f"1 / {total}\n{original_link_line(url)}" if total > 1 else original_link_line(url))[
            :INLINE_CAPTION_LIMIT
        ]
        kb = (
            inline_carousel_keyboard(platform, mode, target.post_id, 0, total)
            if (carousel_cached and total > 1 and target.post_id and not target.is_story)
            else None
        )
        media = build_input_media(ordered[0], caption)
        try:
            await self._with_flood_wait(
                lambda: self._bot.edit_message_media(
                    inline_message_id=target.inline_message_id, media=media, reply_markup=kb
                )
            )
        except TelegramBadRequest as exc:
            msg = exc.message.lower()
            if "message is not modified" in msg:
                target.media_edited = True
                return True
            if "message_id_invalid" in msg or "message to edit not found" in msg:
                target.media_edited = True
                return False
            log_event(log, logging.WARNING, "inline edit_message_media rejected", error=exc.message[:120])
            return None
        except TelegramAPIError as exc:
            log_event(log, logging.WARNING, "inline edit_message_media failed", error_type=type(exc).__name__)
            return None
        target.media_edited = True
        return True

    async def _send_batch(
        self,
        job: JobRecord,
        specs: Sequence[SendItem],
        caption: str | None,
        keyboard: InlineKeyboardMarkup | None,
        *,
        first: bool,
        quote: QuoteSpan | None = None,
        caption_link: CaptionLink | None = None,
    ) -> list[Message]:
        """Send one batch of uploads, Telegram file IDs, or video URLs."""
        reply = (
            ReplyParameters(message_id=job.origin_message_id, allow_sending_without_reply=True)
            if first and job.origin_message_id > 0
            else None
        )
        timeout = self._s.upload_timeout_seconds
        common: dict[str, Any] = {"chat_id": job.chat_id, "request_timeout": timeout}
        if reply is not None:
            common["reply_parameters"] = reply
        entities = self._quote_entities(quote)
        if caption_link is not None:
            if caption_link.offset is None:
                rows = keyboard.inline_keyboard if keyboard else []
                button = InlineKeyboardButton(text=f"Open {caption_link.label}", url=caption_link.url)
                keyboard = InlineKeyboardMarkup(inline_keyboard=[*rows, [button]])
            else:
                link_entity = MessageEntity(
                    type="text_link", offset=caption_link.offset, length=len(caption_link.label), url=caption_link.url
                )
                entities = [*(entities or []), link_entity]

        async def call() -> list[Message]:
            if len(specs) == 1:
                item = specs[0]
                single = {**common, "caption": caption, "caption_entities": entities, "reply_markup": keyboard}
                if item.send_as is SendAs.VIDEO:
                    msg = await self._bot.send_video(
                        video=item.ref,
                        width=item.width,
                        height=item.height,
                        duration=round(item.duration) if item.duration else None,
                        supports_streaming=True,
                        **single,
                    )
                elif item.send_as is SendAs.ANIMATION:
                    msg = await self._bot.send_animation(
                        animation=item.ref,
                        width=item.width,
                        height=item.height,
                        duration=round(item.duration) if item.duration else None,
                        **single,
                    )
                elif item.send_as is SendAs.PHOTO:
                    msg = await self._bot.send_photo(photo=item.ref, **single)
                else:
                    msg = await self._bot.send_document(
                        document=item.ref, disable_content_type_detection=True, **single
                    )
                return [msg]
            media: list[InputMediaPhoto | InputMediaVideo | InputMediaDocument] = []
            for idx, item in enumerate(specs):
                text = {"caption": caption, "caption_entities": entities} if idx == 0 else {}
                if item.send_as is SendAs.VIDEO:
                    media.append(
                        InputMediaVideo(
                            media=item.ref,
                            **text,
                            width=item.width,
                            height=item.height,
                            duration=round(item.duration) if item.duration else None,
                            supports_streaming=True,
                        )
                    )
                elif item.send_as is SendAs.PHOTO:
                    media.append(InputMediaPhoto(media=item.ref, **text))
                else:
                    media.append(InputMediaDocument(media=item.ref, disable_content_type_detection=True, **text))
            return await self._bot.send_media_group(media=media, **common)

        return await self._with_flood_wait(call)

    # ------------------------------------------------------------------ one batch
    async def _send_step(
        self,
        job: JobRecord,
        step: Step,
        workspace: Path,
        batch_index: int,
        *,
        keyboard: InlineKeyboardMarkup | None,
        first: bool,
    ) -> StepResult:
        fds: list[int] = []
        try:
            try:
                files = self._open_files(job, step.items, workspace, fds)
            except BotError as err:
                return StepResult("failed", code=err.code)
            try:
                return await self._send_files(job, step, files, keyboard, first)
            except BotError:
                raise
            except TelegramBadRequest:
                if not any(i.send_as is not SendAs.DOCUMENT for i in step.items):
                    return StepResult("failed", code=ErrorCode.UPLOAD_FAILED)
                # Telegram refused the inline media: send the same bytes as documents instead.
                log_event(log, logging.INFO, "native send rejected; falling back to documents", job_id=job.id)
                as_docs = tuple(
                    PlannedItem(i.asset, SendAs.DOCUMENT, "telegram rejected the native upload") for i in step.items
                )
                try:
                    return await self._send_files(job, replace(step, items=as_docs), files, keyboard, first)
                except BotError:
                    raise
                except Exception as exc:
                    return classify_send_error(exc)
            except Exception as exc:
                return classify_send_error(exc)
        except asyncio.CancelledError:
            # Cancelled while a send may have been in flight: Telegram might still deliver it.
            await self._db.record_delivery(job.id, batch_index, step.positions, "unknown", [], ErrorCode.CANCELLED)
            raise
        finally:
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _open_files(
        self, job: JobRecord, items: tuple[PlannedItem, ...], workspace: Path, fds: list[int]
    ) -> list[FdInputFile]:
        files: list[FdInputFile] = []
        for item in items:
            a = item.asset
            fd = self._ws.open_validated(workspace, a.local_path, expected_size=a.size_bytes)
            fds.append(fd)
            name = f"{job.platform.value}_{a.position + 1:02d}{a.local_path.suffix.lower()}"
            files.append(FdInputFile(fd, name, a.size_bytes))
        return files

    async def _send_files(
        self,
        job: JobRecord,
        step: Step,
        files: list[FdInputFile],
        keyboard: InlineKeyboardMarkup | None,
        first: bool,
    ) -> StepResult:
        items = step.items
        keys: list[FileKey] = []
        sources: list[FdInputFile | str] = []
        for item, file in zip(items, files, strict=True):
            key = (job.owner_id, job.chat_id, item.send_as, file.filename, item.asset.sha256)
            keys.append(key)
            cached = self._file_ids.get(key)
            if cached is not None and cached[1] > time.monotonic():
                # Verify the current bytes from the open descriptor before reusing Telegram's copy.
                async for _ in file.read(self._bot):
                    pass
                if file.read_sha256 == item.asset.sha256:
                    sources.append(cached[0])
                    continue
            sources.append(file)

        specs = [
            SendItem(item.send_as, source, item.asset.width, item.asset.height, item.asset.duration_seconds)
            for item, source in zip(items, sources, strict=True)
        ]

        try:
            sent = await self._send_batch(
                job, specs, step.caption, keyboard, first=first, quote=step.quote, caption_link=step.caption_link
            )
        except TelegramBadRequest:
            reused = [key for key, source in zip(keys, sources, strict=True) if isinstance(source, str)]
            if not reused:
                raise
            for key in reused:
                self._file_ids.pop(key, None)
            # A 400 is a definite rejection. Retry with the validated files before changing media type.
            sources = list(files)
            specs = [replace(spec, ref=file) for spec, file in zip(specs, files, strict=True)]
            sent = await self._send_batch(
                job, specs, step.caption, keyboard, first=first, quote=step.quote, caption_link=step.caption_link
            )

        result = StepResult.from_messages(sent, len(items))
        if result.outcome != "sent":
            return result
        expires = time.monotonic() + self._s.job_metadata_ttl_hours * 3600
        for key, item, source, message in zip(keys, items, sources, sent, strict=True):
            fid, actual_send_as = _extract_media_ref(message, item.send_as)
            if fid:
                result.cached_items.append(
                    CachedMediaItem(
                        position=item.asset.position,
                        kind=item.asset.kind,
                        send_as=actual_send_as.value,
                        file_id=fid,
                        width=item.asset.width,
                        height=item.asset.height,
                        duration_seconds=item.asset.duration_seconds,
                        size_bytes=item.asset.size_bytes,
                    )
                )
            if isinstance(source, str) or source.read_sha256 is None or source.read_sha256 != key[-1]:
                continue
            if fid and actual_send_as is item.send_as:
                self._file_ids[key] = (fid, expires)
                self._file_ids.move_to_end(key)
                if len(self._file_ids) > RECENT_FILE_LIMIT:
                    self._file_ids.popitem(last=False)
        return result

    async def _with_flood_wait[T](self, call: Callable[[], Awaitable[T]]) -> T:
        """Retry ONLY on 429: Telegram guarantees it processed nothing, so repeating cannot duplicate."""
        for attempt in range(MAX_FLOOD_RETRIES + 1):
            try:
                return await call()
            except TelegramRetryAfter as exc:
                if attempt == MAX_FLOOD_RETRIES or float(exc.retry_after) > MAX_FLOOD_WAIT:
                    raise
                await self._sleep(float(exc.retry_after) + 1)
        raise AssertionError("unreachable")

    # ------------------------------------------------------------------ extras
    async def prepare_post_screenshot(self, job: JobRecord, post_id: str, workspace: Path) -> bytes | None:
        """Capture the X embed for a caption request."""
        options: dict[str, Any] = {
            "max_bytes": self._s.file_cap_bytes,
            "min_free_bytes": self._s.min_free_disk_bytes,
            "proxy": self._s.egress_proxy_url,
        }
        try:
            if self._screenshot_worker is not None:  # the warm worker bounds its own concurrency
                return await capture_x_post(post_id, workspace, **options, worker=self._screenshot_worker)
            async with self._screenshot_slot:
                return await capture_x_post(post_id, workspace, **options)
        except Exception as exc:
            log_event(log, logging.WARNING, "could not capture X post", job_id=job.id,
                      error_type=type(exc).__name__)  # fmt: skip
            return None

    async def cached_post_screenshot(self, job: JobRecord, post_id: str) -> CachedScreenshot | None:
        """The caption image Telegram already holds for this post, if the file_id cache is enabled."""
        if self._s.media_cache_ttl_seconds <= 0:
            return None
        return await self._db.get_post_screenshot(job.platform, post_id)

    async def _next_batch_index(self, job_id: str) -> int:
        rows = await self._db.list_deliveries(job_id)
        return rows[-1].batch_index + 1 if rows else 0

    async def _remember_screenshot(self, job: JobRecord, post_id: str, sent: Message) -> None:
        ttl = self._s.media_cache_ttl_seconds
        media = sent.photo[-1] if sent.photo else sent.document
        if ttl > 0 and media and media.file_id:
            await self._db.put_post_screenshot(
                job.platform,
                post_id,
                CachedScreenshot(media.file_id, "photo" if sent.photo else "document"),
                ttl_seconds=ttl,
            )

    async def deliver_post_screenshot(self, job: JobRecord, image: bytes, *, post_id: str) -> DeliveryOutcome:
        """Upload the requested caption image and remember its file_id after confirmation."""

        file = BufferedInputFile(image, filename="x-post.png")
        timeout = min(self._s.upload_timeout_seconds, 15)
        batch_index = await self._next_batch_index(job.id)
        reply = ReplyParameters(message_id=job.origin_message_id, allow_sending_without_reply=True)

        async def send() -> Message:
            if len(image) <= self._s.photo_cap_bytes:
                try:
                    return await self._bot.send_photo(
                        job.chat_id, file, reply_parameters=reply, request_timeout=timeout
                    )
                except TelegramBadRequest:
                    pass  # A very tall post may exceed Telegram's native photo dimension limits.
            return await self._bot.send_document(job.chat_id, file, reply_parameters=reply, request_timeout=timeout)

        sent: Message | None = None
        try:
            sent = await self._with_flood_wait(send)
        except asyncio.CancelledError:
            await self._db.record_delivery(job.id, batch_index, [0], "unknown", [], ErrorCode.CANCELLED)
            raise
        except Exception as exc:
            result = classify_send_error(exc)
        else:
            result = StepResult.from_messages([sent] if sent.photo or sent.document else [], 1)
        acc = _Accumulator()
        await self._record_batch(job, batch_index, [0], result, acc)
        if sent is not None and result.outcome == "sent":
            await self._remember_screenshot(job, post_id, sent)
        return self._outcome(acc, 1)

    async def deliver_cached_post_screenshot(
        self, job: JobRecord, shot: CachedScreenshot, *, post_id: str
    ) -> DeliveryOutcome | None:
        """Resend a caption image Telegram already holds, exactly as it was first sent (photo or document).

        Returns None only when Telegram definitely rejected the stored file_id. The entry is then
        evicted and the caller may render the post again. All other outcomes are recorded."""
        timeout = min(self._s.upload_timeout_seconds, 15)
        batch_index = await self._next_batch_index(job.id)
        reply = ReplyParameters(message_id=job.origin_message_id, allow_sending_without_reply=True)
        send_file = self._bot.send_photo if shot.send_as == "photo" else self._bot.send_document

        async def send() -> Message:
            return await send_file(job.chat_id, shot.file_id, reply_parameters=reply, request_timeout=timeout)

        try:
            sent = await self._with_flood_wait(send)
        except asyncio.CancelledError:
            await self._db.record_delivery(job.id, batch_index, [0], "unknown", [], ErrorCode.CANCELLED)
            raise
        except TelegramBadRequest:
            await self._db.delete_post_screenshot(job.platform, post_id)
            log_event(log, logging.INFO, "stored X screenshot file_id rejected; rendering again", job_id=job.id)
            return None
        except Exception as exc:
            result = classify_send_error(exc)
        else:
            result = StepResult.from_messages([sent] if sent.photo or sent.document else [], 1)
        acc = _Accumulator()
        await self._record_batch(job, batch_index, [0], result, acc)
        return self._outcome(acc, 1)

    async def deliver_soundtrack(self, job: JobRecord, soundtrack: Soundtrack, workspace: Path) -> None:
        """Send an optional MP3 after a confirmed single photo, outside its source-item count."""
        batch_index = await self._next_batch_index(job.id)
        result = await self._upload_audio(job, soundtrack, workspace, batch_index, [])
        await self._db.record_delivery(job.id, batch_index, [], result.outcome, result.message_ids, result.code)

    async def deliver_audio(self, job: JobRecord, soundtrack: Soundtrack, workspace: Path) -> DeliveryOutcome:
        """Send the MP3 as the only item in an /audio job."""
        positions = [0]
        result = await self._upload_audio(job, soundtrack, workspace, 0, positions)
        acc = _Accumulator()
        await self._record_batch(job, 0, positions, result, acc)
        return self._outcome(acc, 1)

    def _load_audio_thumbnail(
        self, workspace: Path, path: Path, size_bytes: int, *, job_id: str
    ) -> BufferedInputFile | None:
        if not 0 < size_bytes <= _MAX_AUDIO_THUMBNAIL_BYTES:
            return None
        try:
            tfd = self._ws.open_validated(workspace, path, expected_size=size_bytes)
        except BotError as exc:
            log_event(log, logging.WARNING, "ignoring invalid audio thumbnail", job_id=job_id, detail=exc.detail)
            return None
        try:
            chunks: list[bytes] = []
            remaining = size_bytes
            while remaining > 0:
                block = os.read(tfd, remaining)
                if not block:
                    break
                chunks.append(block)
                remaining -= len(block)
            raw = b"".join(chunks)
        except OSError:
            return None
        finally:
            os.close(tfd)
        if len(raw) != size_bytes:
            return None
        hdr = _jpeg_header(raw)
        if hdr is None or hdr[0] > _MAX_AUDIO_THUMBNAIL_EDGE or hdr[1] > _MAX_AUDIO_THUMBNAIL_EDGE:
            return None
        return BufferedInputFile(raw, filename="cover.jpg")

    async def _upload_audio(
        self, job: JobRecord, soundtrack: Soundtrack, workspace: Path, batch_index: int, positions: list[int]
    ) -> StepResult:
        requested = bool(positions)
        is_photo_soundtrack = job.platform is Platform.TIKTOK and job.delivery_mode is DeliveryMode.MEDIA
        filename = _audio_filename(job, soundtrack, requested=requested, is_photo_soundtrack=is_photo_soundtrack)
        default_title = "TikTok soundtrack" if (not requested or is_photo_soundtrack) else "Video audio"
        title = soundtrack.title or default_title
        caption = original_link_line(job.original_url) if requested and not is_photo_soundtrack else None
        timeout = self._s.upload_timeout_seconds if requested else min(8, self._s.upload_timeout_seconds)
        try:
            if soundtrack.size_bytes > self._s.file_cap_bytes:
                raise BotError(ErrorCode.FILE_TOO_LARGE)
            thumbnail = (
                self._load_audio_thumbnail(
                    workspace, soundtrack.thumbnail_path, soundtrack.thumbnail_size_bytes, job_id=job.id
                )
                if soundtrack.thumbnail_path is not None and soundtrack.thumbnail_size_bytes is not None
                else None
            )
            fd = self._ws.open_validated(workspace, soundtrack.local_path, expected_size=soundtrack.size_bytes)
            try:

                reply = ReplyParameters(message_id=job.origin_message_id, allow_sending_without_reply=True)

                async def send() -> Message:
                    return await self._bot.send_audio(
                        job.chat_id,
                        FdInputFile(fd, filename, soundtrack.size_bytes),
                        caption=caption,
                        title=title,
                        performer=soundtrack.performer,
                        thumbnail=thumbnail,
                        duration=round(soundtrack.duration_seconds),
                        reply_parameters=reply,
                        request_timeout=timeout,
                    )

                sent = await self._with_flood_wait(send) if requested else await send()
            finally:
                os.close(fd)
        except asyncio.CancelledError:
            await self._db.record_delivery(job.id, batch_index, positions, "unknown", [], ErrorCode.CANCELLED)
            raise
        except BotError as err:
            return StepResult("failed", code=err.code)
        except Exception as exc:
            return classify_send_error(exc)
        return StepResult.from_messages([sent] if sent.audio is not None else [], 1)

    async def _send_link_text(self, job: JobRecord, link_text: str, with_button: bool, acc: _Accumulator) -> None:
        """The separate source-link message under an album. The media is already delivered, so a failure
        here is logged and never changes the outcome."""
        keyboard = media_keyboard(job, original=with_button, lang=await self._db.get_language(job.owner_id))
        reply = ReplyParameters(message_id=job.origin_message_id, allow_sending_without_reply=True)
        try:
            msg = await self._bot.send_message(
                job.chat_id,
                link_text,
                reply_markup=keyboard,
                reply_parameters=reply,
                request_timeout=self._s.upload_timeout_seconds,
            )
            acc.message_ids.append(msg.message_id)
        except Exception as exc:
            log_event(log, logging.WARNING, "could not send the source-link message", job_id=job.id,
                      error_type=type(exc).__name__)  # fmt: skip

    @staticmethod
    def _quote_entities(quote: QuoteSpan | None) -> list[MessageEntity] | None:
        if quote is None:
            return None
        offset, length = quote
        return [MessageEntity(type="expandable_blockquote", offset=offset, length=length)]

    async def _send_overflow_quote(self, job: JobRecord, description: str, acc: _Accumulator) -> None:
        """Keep creator text that exceeds the media caption limit available as an expandable quote."""
        # 2,000 Unicode code points fit in Telegram's 4,096-unit message limit even if all are emoji.
        reply = ReplyParameters(message_id=job.origin_message_id, allow_sending_without_reply=True)
        try:
            for start in range(0, len(description), 2_000):
                text = description[start : start + 2_000].strip()
                if not text:
                    continue
                sent = await self._bot.send_message(
                    job.chat_id, text, entities=self._quote_entities((0, utf16_length(text))),
                    reply_parameters=reply,
                    request_timeout=self._s.upload_timeout_seconds,
                )  # fmt: skip
                acc.message_ids.append(sent.message_id)
        except Exception as exc:
            log_event(log, logging.WARNING, "could not send creator caption text", job_id=job.id,
                      error_type=type(exc).__name__)  # fmt: skip

    @staticmethod
    def _outcome(acc: _Accumulator, total: int) -> DeliveryOutcome:
        if acc.confirmed and not acc.failed and not acc.unknown and len(acc.confirmed) == total:
            completeness = Completeness.COMPLETE
        elif acc.confirmed:
            completeness = Completeness.PARTIAL
        else:
            completeness = Completeness.FAILED
        return DeliveryOutcome(
            confirmed_positions=sorted(acc.confirmed),
            telegram_message_ids=acc.message_ids,
            failed_positions=sorted(acc.failed),
            unknown_positions=sorted(acc.unknown),
            completeness=completeness,
            failure_codes=dict(sorted(acc.failed.items())),
        )
