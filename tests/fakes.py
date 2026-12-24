"""Offline fakes for Grabbit unit and integration tests (no live PostgreSQL or Telegram required)."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from app.core.contracts import (
    ACTIVE_STATES,
    ALLOWED_TRANSITIONS,
    TERMINAL_STATES,
    Access,
    CaptionExpansion,
    DeliveryMode,
    ExtractionRequest,
    ExtractionResult,
    ItemDescriptor,
    ItemKind,
    JobRecord,
    JobState,
    MediaAsset,
    Platform,
    PostDetails,
    PostManifest,
    PostType,
    PostView,
    Soundtrack,
)
from app.core.deadline import Deadline
from app.core.errors import ErrorCode, IllegalTransitionError
from app.core.url_validator import ValidatedUrl
from app.storage.db import (
    BotStats,
    CachedPost,
    CachedScreenshot,
    DeliveryRow,
    PurgeResult,
    ReserveOutcome,
    iso,
    parse_iso,
    utcnow,
)


class MemoryDatabase:
    """Async in-memory stand-in matching `app.storage.db.Database`'s public async API."""

    def __init__(self, *, clock: Callable[[], datetime] = utcnow) -> None:
        self._clock = clock
        self.jobs: dict[str, JobRecord] = {}
        self.deliveries: dict[str, dict[int, DeliveryRow]] = {}
        self.media_cache: dict[tuple[str, str, str, int], tuple[CachedPost, datetime]] = {}
        self.screenshots: dict[tuple[str, str], tuple[CachedScreenshot, datetime]] = {}
        self.caption_expansions: dict[tuple[str, int], tuple[CaptionExpansion, bool]] = {}
        self.delivery_modes: dict[int, DeliveryMode] = {}
        self.inline_photos: dict[int, bool] = {}
        self.post_views: dict[int, PostView] = {}
        self.video_caps: dict[int, int] = {}
        self.orig_buttons: dict[tuple[int, str], bool] = {}
        self.languages: dict[int, str] = {}
        self.users: dict[int, dict[str, Any]] = {}

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def migrate(self) -> list[str]:
        return []

    async def check_writable(self) -> bool:
        return True

    async def touch_user(self, user_id: int, username: str | None = None) -> bool:
        now = self._clock()
        u = self.users.get(user_id)
        if u is None:
            u = {"username": username, "first_seen": now, "last_seen": now, "downloads": 0, "banned": False}
            self.users[user_id] = u
        else:
            if username is not None:
                u["username"] = username
            u["last_seen"] = now
        return bool(u["banned"])

    async def is_user_banned(self, user_id: int) -> bool:
        return bool(self.users.get(user_id, {}).get("banned", False))

    async def set_user_banned(self, user_id: int, banned: bool) -> None:
        await self.touch_user(user_id)
        self.users[user_id]["banned"] = banned

    async def increment_user_downloads(self, user_id: int) -> None:
        await self.touch_user(user_id)
        self.users[user_id]["downloads"] += 1

    async def get_stats(self) -> BotStats:
        now = self._clock()
        s24 = now - timedelta(hours=24)
        s30 = now - timedelta(days=30)
        jobs24 = [j for j in self.jobs.values() if parse_iso(j.created_at) >= s24]
        return BotStats(
            total_users=len(self.users),
            dau_24h=sum(1 for u in self.users.values() if u["last_seen"] >= s24),
            mau_30d=sum(1 for u in self.users.values() if u["last_seen"] >= s30),
            jobs_24h=len(jobs24),
            completed_24h=sum(1 for j in jobs24 if j.state is JobState.COMPLETED),
            failed_24h=sum(1 for j in jobs24 if j.state is JobState.FAILED),
            cached_posts=sum(1 for _e, exp in self.media_cache.values() if exp > now),
            banned_users=sum(1 for u in self.users.values() if u["banned"]),
        )

    def new_job_record(
        self,
        *,
        job_id: str,
        owner_id: int,
        chat_id: int,
        origin_message_id: int,
        original_url: str,
        platform: Platform,
        delivery_mode: DeliveryMode,
        ttl_hours: int,
        request_key: str = "",
        parent_job_id: str | None = None,
        video_cap_bytes: int | None = None,
        inline_photos: bool = True,
        audio_only: bool = False,
        caption_only: bool = False,
        post_view: PostView = PostView.DETAIL,
    ) -> JobRecord:
        now = self._clock()
        return JobRecord(
            id=job_id,
            owner_id=owner_id,
            chat_id=chat_id,
            origin_message_id=origin_message_id,
            original_url=original_url,
            platform=platform,
            delivery_mode=delivery_mode,
            state=JobState.QUEUED,
            request_key=request_key,
            parent_job_id=parent_job_id,
            created_at=iso(now),
            updated_at=iso(now),
            expires_at=iso(now + timedelta(hours=ttl_hours)),
            video_cap_bytes=video_cap_bytes,
            inline_photos=inline_photos,
            audio_only=audio_only,
            caption_only=caption_only,
            post_view=post_view,
        )

    async def has_batch(self, job: JobRecord) -> bool:
        return any(
            j.chat_id == job.chat_id
            and j.origin_message_id == job.origin_message_id
            and j.request_key.startswith("batch:")
            and j.parent_job_id is None
            for j in self.jobs.values()
        )

    async def reserve_job(self, job: JobRecord, *, max_active_per_user: int | None) -> ReserveOutcome:
        return await self._reserve_jobs((job,), max_active_per_user=max_active_per_user)

    async def reserve_batch(self, jobs: Sequence[JobRecord]) -> ReserveOutcome:
        return await self._reserve_jobs(jobs, max_active_per_user=None, batch=True)

    async def _reserve_jobs(
        self, jobs: Sequence[JobRecord], *, max_active_per_user: int | None, batch: bool = False
    ) -> ReserveOutcome:
        first = jobs[0]
        if batch:
            dup = await self.has_batch(first)
        else:
            dup = any(
                j.chat_id == first.chat_id
                and j.origin_message_id == first.origin_message_id
                and j.delivery_mode == first.delivery_mode
                and j.request_key == first.request_key
                for j in self.jobs.values()
            )
        if dup:
            return ReserveOutcome.DUPLICATE
        if max_active_per_user is not None:
            active = sum(1 for j in self.jobs.values() if j.owner_id == first.owner_id and j.state in ACTIVE_STATES)
            if active >= max_active_per_user:
                return ReserveOutcome.USER_BUSY
        for job in jobs:
            self.jobs[job.id] = job
        return ReserveOutcome.ACCEPTED

    async def cancel_queued_jobs(self, job_ids: Sequence[str]) -> None:
        ids = list(dict.fromkeys(job_ids))
        for jid in ids:
            job = self.jobs.get(jid)
            if job is None or job.state is not JobState.QUEUED:
                raise IllegalTransitionError("one or more jobs are no longer queued")
        now = iso(self._clock())
        for jid in ids:
            self.jobs[jid] = self.jobs[jid].model_copy(update={"state": JobState.CANCELLED, "updated_at": now})

    async def get_job(self, job_id: str) -> JobRecord | None:
        return self.jobs.get(job_id)

    async def transition(
        self,
        job_id: str,
        new_state: JobState,
        *,
        error_code: ErrorCode | str | None = None,
        expected_count: int | None = None,
    ) -> JobRecord:
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if new_state not in ALLOWED_TRANSITIONS.get(job.state, frozenset()):
            raise IllegalTransitionError(f"{job.state.value} -> {new_state.value}")
        updated = job.model_copy(
            update={
                "state": new_state,
                "updated_at": iso(self._clock()),
                "error_code": str(error_code) if error_code is not None else job.error_code,
                "expected_count": expected_count if expected_count is not None else job.expected_count,
            }
        )
        self.jobs[job_id] = updated
        return updated

    async def set_status_message(self, job_id: str, message_id: int) -> None:
        if job_id in self.jobs:
            self.jobs[job_id] = self.jobs[job_id].model_copy(update={"status_message_id": message_id})

    async def record_delivery(
        self,
        job_id: str,
        batch_index: int,
        positions: list[int],
        outcome: str,
        message_ids: list[int],
        error_code: ErrorCode | str | None = None,
    ) -> None:
        self.deliveries.setdefault(job_id, {})[batch_index] = DeliveryRow(
            batch_index, list(positions), outcome, list(message_ids), str(error_code) if error_code else None
        )
        if outcome == "sent" and job_id in self.jobs:
            j = self.jobs[job_id]
            self.jobs[job_id] = j.model_copy(
                update={
                    "delivered_count": j.delivered_count + len(positions),
                    "result_message_ids": j.result_message_ids + list(message_ids),
                }
            )

    async def list_deliveries(self, job_id: str) -> list[DeliveryRow]:
        return [row for _, row in sorted(self.deliveries.get(job_id, {}).items())]

    async def get_caption_expansion(self, job_id: str, message_id: int) -> tuple[CaptionExpansion, bool] | None:
        return self.caption_expansions.get((job_id, message_id))

    async def active_jobs(self, owner_id: int | None = None) -> list[JobRecord]:
        return [
            j for j in self.jobs.values() if j.state in ACTIVE_STATES and (owner_id is None or j.owner_id == owner_id)
        ]

    async def interrupt_nonterminal(self) -> list[JobRecord]:
        out = []
        now = iso(self._clock())
        for jid, j in list(self.jobs.items()):
            if j.state in ACTIVE_STATES:
                upd = j.model_copy(
                    update={"state": JobState.INTERRUPTED, "error_code": ErrorCode.INTERRUPTED.value, "updated_at": now}
                )
                self.jobs[jid] = upd
                out.append(upd)
        return out

    async def purge_expired(self) -> PurgeResult:
        now = self._clock()
        del_jobs = [
            jid for jid, j in self.jobs.items() if j.state in TERMINAL_STATES and parse_iso(j.expires_at) <= now
        ]
        del_deliv = sum(len(self.deliveries.pop(jid, {})) for jid in del_jobs)
        for jid in del_jobs:
            del self.jobs[jid]
            for k in [k for k in self.caption_expansions if k[0] == jid]:
                del self.caption_expansions[k]
        for k in [k for k, (_e, exp) in self.media_cache.items() if exp <= now]:
            del self.media_cache[k]
        for k in [k for k, (_e, exp) in self.screenshots.items() if exp <= now]:
            del self.screenshots[k]
        return PurgeResult(jobs=len(del_jobs), deliveries=del_deliv)

    async def get_media_cache(
        self, platform: Platform, post_id: str, delivery_mode: DeliveryMode, video_cap_bytes: int | None = None
    ) -> CachedPost | None:
        key = (platform.value, post_id, delivery_mode.value, video_cap_bytes or 0)
        hit = self.media_cache.get(key)
        if hit and hit[1] > self._clock():
            return hit[0]
        return None

    async def put_media_cache(self, entry: CachedPost, *, ttl_seconds: int) -> None:
        if ttl_seconds > 0 and entry.items:
            key = (entry.platform.value, entry.post_id, entry.delivery_mode.value, entry.video_cap_bytes or 0)
            self.media_cache[key] = (entry, self._clock() + timedelta(seconds=ttl_seconds))

    async def delete_media_cache(
        self, platform: Platform, post_id: str, delivery_mode: DeliveryMode, video_cap_bytes: int | None = None
    ) -> None:
        self.media_cache.pop((platform.value, post_id, delivery_mode.value, video_cap_bytes or 0), None)

    async def get_post_screenshot(self, platform: Platform, post_id: str) -> CachedScreenshot | None:
        hit = self.screenshots.get((platform.value, post_id))
        return hit[0] if (hit and hit[1] > self._clock()) else None

    async def put_post_screenshot(
        self, platform: Platform, post_id: str, shot: CachedScreenshot, *, ttl_seconds: int
    ) -> None:
        if ttl_seconds > 0:
            self.screenshots[(platform.value, post_id)] = (shot, self._clock() + timedelta(seconds=ttl_seconds))

    async def delete_post_screenshot(self, platform: Platform, post_id: str) -> None:
        self.screenshots.pop((platform.value, post_id), None)

    async def get_language(self, owner_id: int) -> str | None:
        return self.languages.get(owner_id)

    async def set_language(self, owner_id: int, language: str) -> None:
        self.languages[owner_id] = language

    async def inline_photos_enabled(self, owner_id: int) -> bool:
        return self.inline_photos.get(owner_id, True)

    async def set_inline_photos_enabled(self, owner_id: int, enabled: bool) -> None:
        self.inline_photos[owner_id] = enabled

    async def get_post_view(self, owner_id: int) -> PostView:
        return self.post_views.get(owner_id, PostView.DETAIL)

    async def set_post_view(self, owner_id: int, view: PostView) -> None:
        self.post_views[owner_id] = view

    async def get_video_cap(self, owner_id: int) -> int | None:
        return self.video_caps.get(owner_id)

    async def set_video_cap(self, owner_id: int, max_bytes: int | None) -> None:
        if max_bytes is None:
            self.video_caps.pop(owner_id, None)
        else:
            self.video_caps[owner_id] = max_bytes

    async def get_delivery_mode(self, owner_id: int, default: DeliveryMode) -> DeliveryMode:
        return self.delivery_modes.get(owner_id, default)

    async def set_delivery_mode(self, owner_id: int, mode: DeliveryMode) -> None:
        self.delivery_modes[owner_id] = mode

    async def original_button_enabled(self, owner_id: int, platform: Platform) -> bool:
        return self.orig_buttons.get((owner_id, platform.value), platform is Platform.X)

    async def set_original_button_enabled(self, owner_id: int, platform: Platform, enabled: bool) -> None:
        self.orig_buttons[(owner_id, platform.value)] = enabled


# ------------------------------------------------------------------ mock asyncpg Pool for SQL contract tests
class FakeAsyncpgConn:
    def __init__(self, responses: dict[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, str, tuple[Any, ...]]] = []
        self.responses = responses or {}

    @contextlib.asynccontextmanager
    async def transaction(self):
        self.calls.append(("transaction", "BEGIN", ()))
        yield self
        self.calls.append(("transaction", "COMMIT", ()))

    def _lookup(self, sql: str, default: Any) -> Any:
        for key, val in self.responses.items():
            if key in sql:
                return val() if callable(val) else val
        return default

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append(("execute", sql, args))
        return "OK"

    async def executemany(self, sql: str, args_seq: Any) -> None:
        self.calls.append(("executemany", sql, tuple(args_seq)))

    async def fetchval(self, sql: str, *args: Any) -> Any:
        self.calls.append(("fetchval", sql, args))
        return self._lookup(sql, None)

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        self.calls.append(("fetchrow", sql, args))
        return self._lookup(sql, None)

    async def fetch(self, sql: str, *args: Any) -> list[Any]:
        self.calls.append(("fetch", sql, args))
        return self._lookup(sql, [])


class FakeAsyncpgPool:
    def __init__(self, conn: FakeAsyncpgConn) -> None:
        self.conn = conn
        self.closed = False

    @contextlib.asynccontextmanager
    async def acquire(self):
        yield self.conn

    async def close(self) -> None:
        self.closed = True


# ------------------------------------------------------------------ fake Bot & Extractor for pipeline tests
@dataclass
class _FakeMediaObj:
    file_id: str
    width: int = 720
    height: int = 1280
    duration: int = 12
    file_size: int = 4_200_000


@dataclass
class FakeSentMessage:
    message_id: int
    video: _FakeMediaObj | None = None
    animation: _FakeMediaObj | None = None
    photo: list[_FakeMediaObj] | None = None
    document: _FakeMediaObj | None = None
    audio: _FakeMediaObj | None = None


class FakeBot:
    id = 999_000

    def __init__(self) -> None:
        self._next_id = 100
        self.actions: list[tuple[int, Any]] = []
        self.sent_messages: list[dict[str, Any]] = []
        self.edited_messages: list[dict[str, Any]] = []
        self.edited_media: list[dict[str, Any]] = []
        self.deleted_messages: list[tuple[int, int]] = []
        self.sent_videos: list[dict[str, Any]] = []
        self.sent_animations: list[dict[str, Any]] = []
        self.sent_photos: list[dict[str, Any]] = []
        self.sent_documents: list[dict[str, Any]] = []
        self.sent_audios: list[dict[str, Any]] = []
        self.sent_media_groups: list[dict[str, Any]] = []

    def _id(self) -> int:
        self._next_id += 1
        return self._next_id

    async def _drain(self, media: Any) -> None:
        if hasattr(media, "read"):
            async for _ in media.read(self):
                pass

    async def send_chat_action(self, chat_id: int, action: Any) -> bool:
        self.actions.append((chat_id, action))
        return True

    async def send_message(self, chat_id: int, text: str, **kwargs: Any) -> FakeSentMessage:
        mid = self._id()
        self.sent_messages.append({"chat_id": chat_id, "text": text, "message_id": mid, **kwargs})
        return FakeSentMessage(message_id=mid)

    async def edit_message_text(self, text: str, **kwargs: Any) -> FakeSentMessage:
        self.edited_messages.append({"text": text, **kwargs})
        return FakeSentMessage(message_id=kwargs.get("message_id", 0))

    async def edit_message_media(self, *, media: Any, **kwargs: Any) -> bool:
        self.edited_media.append({"media": media, **kwargs})
        return True

    async def delete_message(self, chat_id: int, message_id: int) -> bool:
        self.deleted_messages.append((chat_id, message_id))
        return True

    async def send_video(
        self, *, chat_id: int, video: Any, caption: str | None = None, **kwargs: Any
    ) -> FakeSentMessage:
        mid = self._id()
        await self._drain(video)
        self.sent_videos.append({"chat_id": chat_id, "video": video, "caption": caption, **kwargs})
        return FakeSentMessage(message_id=mid, video=_FakeMediaObj(file_id=f"fid_vid_{mid}"))

    async def send_animation(
        self, *, chat_id: int, animation: Any, caption: str | None = None, **kwargs: Any
    ) -> FakeSentMessage:
        mid = self._id()
        await self._drain(animation)
        self.sent_animations.append({"chat_id": chat_id, "animation": animation, "caption": caption, **kwargs})
        return FakeSentMessage(message_id=mid, animation=_FakeMediaObj(file_id=f"fid_anim_{mid}"))

    async def send_photo(
        self, chat_id: int, photo: Any, *, caption: str | None = None, **kwargs: Any
    ) -> FakeSentMessage:
        mid = self._id()
        await self._drain(photo)
        self.sent_photos.append({"chat_id": chat_id, "photo": photo, "caption": caption, **kwargs})
        return FakeSentMessage(message_id=mid, photo=[_FakeMediaObj(file_id=f"fid_photo_{mid}")])

    async def send_document(
        self, chat_id: int, document: Any, *, caption: str | None = None, **kwargs: Any
    ) -> FakeSentMessage:
        mid = self._id()
        await self._drain(document)
        self.sent_documents.append({"chat_id": chat_id, "document": document, "caption": caption, **kwargs})
        return FakeSentMessage(message_id=mid, document=_FakeMediaObj(file_id=f"fid_doc_{mid}"))

    async def send_audio(
        self, chat_id: int, audio: Any, *, caption: str | None = None, **kwargs: Any
    ) -> FakeSentMessage:
        mid = self._id()
        await self._drain(audio)
        self.sent_audios.append({"chat_id": chat_id, "audio": audio, "caption": caption, **kwargs})
        return FakeSentMessage(message_id=mid, audio=_FakeMediaObj(file_id=f"fid_audio_{mid}"))

    async def send_media_group(self, *, chat_id: int, media: list[Any], **kwargs: Any) -> list[FakeSentMessage]:
        out: list[FakeSentMessage] = []
        for item in media:
            await self._drain(item.media)
            mid = self._id()
            mtype = getattr(item, "type", "")
            if mtype == "video":
                out.append(FakeSentMessage(message_id=mid, video=_FakeMediaObj(file_id=f"fid_vid_{mid}")))
            elif mtype == "photo":
                out.append(FakeSentMessage(message_id=mid, photo=[_FakeMediaObj(file_id=f"fid_photo_{mid}")]))
            else:
                out.append(FakeSentMessage(message_id=mid, document=_FakeMediaObj(file_id=f"fid_doc_{mid}")))
        self.sent_media_groups.append({"chat_id": chat_id, "media": media, **kwargs})
        return out


@dataclass
class FakeVideoExtractor:
    calls: int = 0
    audio_calls: int = 0
    payload: bytes = field(default_factory=lambda: b"fake-mp4-video-bytes" * 1024)
    audio_payload: bytes = field(default_factory=lambda: b"ID3fake-mp3-audio" * 256)
    post_details: PostDetails | None = None

    async def resolve(self, validated: ValidatedUrl, deadline: Deadline) -> ValidatedUrl:
        return validated

    async def discover(self, request: ExtractionRequest, workspace: Path, deadline: Deadline) -> PostManifest:
        self.calls += 1
        post_id = "1234567890" if request.platform is Platform.X else "reel_abc123"
        return PostManifest(
            platform=request.platform,
            post_id=post_id,
            post_type=PostType.VIDEO,
            access=Access.PERMITTED_PUBLIC,
            expected_count=1,
            count_verified=True,
            post_details=self.post_details,
            items=[ItemDescriptor(source_item_id="v1", position=0, kind=ItemKind.VIDEO)],
        )

    async def fetch(
        self, request: ExtractionRequest, manifest: PostManifest, workspace: Path, deadline: Deadline
    ) -> ExtractionResult:
        out = (workspace / "clip.mp4").resolve()
        out.write_bytes(self.payload)
        asset = MediaAsset(
            position=0,
            source_item_id="v1",
            kind=ItemKind.VIDEO,
            mime_type="video/mp4",
            local_path=out,
            size_bytes=len(self.payload),
            sha256=hashlib.sha256(self.payload).hexdigest(),
            container="mp4",
            video_codec="h264",
            audio_codec="aac",
            pix_fmt="yuv420p",
            width=720,
            height=1280,
            duration_seconds=12.0,
        )
        return ExtractionResult(
            expected_count=1,
            assets=[asset],
            completeness="complete",
            post_details=manifest.post_details,
        )

    async def fetch_soundtrack(
        self,
        request: ExtractionRequest,
        workspace: Path,
        deadline: Deadline,
        *,
        max_bytes: int,
        from_video: bool = False,
    ) -> Soundtrack | None:
        self.audio_calls += 1
        out = (workspace / "audio.mp3").resolve()
        out.write_bytes(self.audio_payload)
        return Soundtrack(local_path=out, size_bytes=len(self.audio_payload), duration_seconds=12.0)

    async def health(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None
