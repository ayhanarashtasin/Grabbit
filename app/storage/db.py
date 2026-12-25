"""Async PostgreSQL metadata, cache, preferences, and user-analytics store (asyncpg)."""

from __future__ import annotations

import contextlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import asyncpg

from app.core.contracts import (
    ACTIVE_STATES,
    ALLOWED_TRANSITIONS,
    TERMINAL_STATES,
    CaptionExpansion,
    DeliveryMode,
    ItemKind,
    JobRecord,
    JobState,
    Platform,
    PostDetails,
    PostView,
)
from app.core.errors import ErrorCode, IllegalTransitionError

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
ACTIVITY_MIGRATION = "004_user_activity.sql"
ACTIVITY_RETENTION = timedelta(days=90)
DEFAULT_MEDIA_CACHE_MEM_LIMIT = 10_000
TOUCH_DEBOUNCE_SECONDS = 60.0
TOUCH_CACHE_LIMIT = 50_000
PREF_CACHE_LIMIT = 50_000


def utcnow() -> datetime:
    return datetime.now(UTC)


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_iso(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=UTC)


def _to_iso(value: str | datetime) -> str:
    return iso(parse_iso(value))


class ReserveOutcome(StrEnum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    USER_BUSY = "user_busy"


@dataclass(frozen=True)
class PurgeResult:
    jobs: int
    deliveries: int


@dataclass(frozen=True)
class DeliveryRow:
    batch_index: int
    positions: list[int]
    outcome: str
    message_ids: list[int]
    error_code: str | None


@dataclass(frozen=True)
class CachedMediaItem:
    position: int
    kind: ItemKind
    send_as: str  # "photo" | "video" | "animation" | "document"
    file_id: str
    width: int | None = None
    height: int | None = None
    duration_seconds: float | None = None
    size_bytes: int | None = None


@dataclass(frozen=True)
class CachedPost:
    platform: Platform
    post_id: str
    delivery_mode: DeliveryMode
    expected_count: int | None
    items: list[CachedMediaItem]
    video_cap_bytes: int | None = None
    post_details: PostDetails | None = None

    def fits_video_cap(self, cap: int | None) -> bool:
        return cap is None or all(
            item.kind is not ItemKind.VIDEO or (type(item.size_bytes) is int and 0 < item.size_bytes <= cap)
            for item in self.items
        )


@dataclass(frozen=True)
class CachedScreenshot:
    """A post's caption image that Telegram already holds: resend it by `file_id`, the same way (photo/document)."""

    file_id: str
    send_as: str  # "photo" | "document"


@dataclass
class _UserPrefs:
    delivery_mode: DeliveryMode | None = None
    video_cap: int | None = None
    inline_photos: bool = True
    post_view: PostView = PostView.DETAIL
    orig_buttons: dict[str, bool] = field(default_factory=dict)
    language: str | None = None


@dataclass(frozen=True)
class BotStats:
    total_users: int
    dau_24h: int
    mau_30d: int
    jobs_24h: int
    completed_24h: int
    failed_24h: int
    cached_posts: int
    banned_users: int


@dataclass(frozen=True)
class ActivityTotals:
    starts: int = 0
    start_users: int = 0
    links: int = 0
    link_users: int = 0


@dataclass(frozen=True)
class ActivityReport:
    totals: ActivityTotals
    by_day: dict[date, ActivityTotals]
    by_platform: dict[Platform, ActivityTotals]
    tracking_since: datetime | None


class Database:
    """Async PostgreSQL store backed by an `asyncpg` connection pool."""

    def __init__(
        self,
        dsn: str,
        *,
        min_size: int = 2,
        max_size: int = 20,
        mem_cache_limit: int = DEFAULT_MEDIA_CACHE_MEM_LIMIT,
        clock: Callable[[], datetime] = utcnow,
        monotonic: Callable[[], float] = time.monotonic,
        pool: Any = None,
    ) -> None:
        self._dsn = dsn
        self._min_size = min_size
        self._max_size = max_size
        self._mem_cache_limit = max(0, mem_cache_limit)
        self._clock = clock
        self._monotonic = monotonic
        self._pool: Any = pool
        self._media_mem: OrderedDict[tuple[str, str, str, int], tuple[CachedPost, datetime]] = OrderedDict()
        self._touch_mem: OrderedDict[int, float] = OrderedDict()
        self._prefs_mem: OrderedDict[int, _UserPrefs] = OrderedDict()
        self._banned_cache: set[int] = set()
        self._bans_loaded = False

    def _require_pool(self) -> Any:
        if self._pool is None:
            raise RuntimeError("Database.connect() must be awaited before executing queries")
        return self._pool

    async def connect(self) -> None:
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                dsn=self._dsn,
                min_size=self._min_size,
                max_size=self._max_size,
            )

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    # ------------------------------------------------------------------ migrations & health
    async def migrate(self) -> list[str]:
        """Apply pending SQL migrations in order and hydrate the in-memory ban cache."""
        pool = self._require_pool()
        applied: list[str] = []
        async with pool.acquire() as conn:
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL)"
            )
            done_rows = await conn.fetch("SELECT name FROM schema_migrations")
            done = {r["name"] for r in done_rows}
            for sql_file in sorted(MIGRATIONS_DIR.glob("*.sql")):
                if sql_file.name in done:
                    continue
                script = sql_file.read_text(encoding="utf-8")
                async with conn.transaction():
                    await conn.execute(script)
                    await conn.execute(
                        "INSERT INTO schema_migrations (name, applied_at) VALUES ($1, $2)",
                        sql_file.name,
                        self._clock(),
                    )
                applied.append(sql_file.name)
            ban_rows = await conn.fetch("SELECT user_id FROM users WHERE is_banned = TRUE")
            self._banned_cache = {int(r["user_id"]) for r in ban_rows}
            self._bans_loaded = True
        return applied

    async def check_writable(self) -> bool:
        """Health probe: verify PostgreSQL is reachable and not in read-only recovery."""
        try:
            pool = self._require_pool()
            async with pool.acquire() as conn:
                ok = await conn.fetchval("SELECT NOT pg_is_in_recovery()")
                return bool(ok)
        except Exception:
            return False

    # ------------------------------------------------------------------ users & analytics
    async def touch_user(self, user_id: int, username: str | None = None) -> bool:
        """Record user activity (debounced in memory for 60s) and return whether the user is banned."""
        now_m = self._monotonic()
        last = self._touch_mem.get(user_id)
        if last is not None and (now_m - last) < TOUCH_DEBOUNCE_SECONDS:
            self._touch_mem.move_to_end(user_id)
            return user_id in self._banned_cache

        pool = self._require_pool()
        now_dt = self._clock()
        async with pool.acquire() as conn:
            banned = await conn.fetchval(
                "INSERT INTO users (user_id, username, first_seen_at, last_seen_at) "
                "VALUES ($1, $2, $3, $3) "
                "ON CONFLICT (user_id) DO UPDATE "
                "SET username = COALESCE(EXCLUDED.username, users.username), "
                "    last_seen_at = EXCLUDED.last_seen_at "
                "RETURNING is_banned",
                user_id,
                username,
                now_dt,
            )
        is_banned = bool(banned)
        if is_banned:
            self._banned_cache.add(user_id)
        else:
            self._banned_cache.discard(user_id)
        self._touch_mem[user_id] = now_m
        self._touch_mem.move_to_end(user_id)
        while len(self._touch_mem) > TOUCH_CACHE_LIMIT:
            self._touch_mem.popitem(last=False)
        return is_banned

    async def is_user_banned(self, user_id: int) -> bool:
        if user_id in self._banned_cache:
            return True
        if self._bans_loaded:
            return False
        pool = self._require_pool()
        async with pool.acquire() as conn:
            banned = await conn.fetchval("SELECT is_banned FROM users WHERE user_id = $1", user_id)
        if banned:
            self._banned_cache.add(user_id)
            return True
        return False

    async def set_user_banned(self, user_id: int, banned: bool) -> None:
        pool = self._require_pool()
        now_dt = self._clock()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO users (user_id, first_seen_at, last_seen_at, is_banned) "
                "VALUES ($1, $2, $2, $3) "
                "ON CONFLICT (user_id) DO UPDATE SET is_banned = EXCLUDED.is_banned",
                user_id,
                now_dt,
                banned,
            )
        if banned:
            self._banned_cache.add(user_id)
        else:
            self._banned_cache.discard(user_id)
        self._touch_mem.pop(user_id, None)

    async def increment_user_downloads(self, user_id: int) -> None:
        pool = self._require_pool()
        now_dt = self._clock()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO users (user_id, first_seen_at, last_seen_at, downloads_count) "
                "VALUES ($1, $2, $2, 1) "
                "ON CONFLICT (user_id) DO UPDATE "
                "SET downloads_count = users.downloads_count + 1, last_seen_at = EXCLUDED.last_seen_at",
                user_id,
                now_dt,
            )

    async def get_stats(self) -> BotStats:
        pool = self._require_pool()
        now_dt = self._clock()
        since_24h = now_dt - timedelta(hours=24)
        since_30d = now_dt - timedelta(days=30)
        async with pool.acquire() as conn:
            u = await conn.fetchrow(
                "SELECT "
                "  COUNT(*) AS total_users, "
                "  COUNT(*) FILTER (WHERE last_seen_at >= $1) AS dau_24h, "
                "  COUNT(*) FILTER (WHERE last_seen_at >= $2) AS mau_30d, "
                "  COUNT(*) FILTER (WHERE is_banned = TRUE) AS banned_users "
                "FROM users",
                since_24h,
                since_30d,
            )
            j = await conn.fetchrow(
                "SELECT "
                "  COUNT(*) AS jobs_24h, "
                "  COUNT(*) FILTER (WHERE state = 'COMPLETED') AS completed_24h, "
                "  COUNT(*) FILTER (WHERE state = 'FAILED') AS failed_24h "
                "FROM jobs WHERE created_at >= $1",
                since_24h,
            )
            cached = await conn.fetchval("SELECT COUNT(*) FROM media_cache WHERE expires_at > $1", now_dt)
        return BotStats(
            total_users=int(u["total_users"]) if u else 0,
            dau_24h=int(u["dau_24h"]) if u else 0,
            mau_30d=int(u["mau_30d"]) if u else 0,
            jobs_24h=int(j["jobs_24h"]) if j else 0,
            completed_24h=int(j["completed_24h"]) if j else 0,
            failed_24h=int(j["failed_24h"]) if j else 0,
            cached_posts=int(cached or 0),
            banned_users=int(u["banned_users"]) if u else 0,
        )

    async def list_usernames(self, *, limit: int, offset: int) -> list[str]:
        """List distinct last-known Telegram usernames, excluding channel accounts."""
        async with self._require_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT MIN(username) AS username
                FROM users
                WHERE user_id > 0 AND username <> ''
                GROUP BY LOWER(username)
                ORDER BY LOWER(username)
                LIMIT $1 OFFSET $2
                """,
                limit,
                offset,
            )
        return [row["username"] for row in rows]

    async def record_activity(
        self,
        *,
        chat_id: int,
        message_id: int,
        user_id: int,
        occurred_at: datetime,
        counts: Mapping[str, int],
    ) -> None:
        """Record one Telegram message atomically; repeated delivery does not inflate counts."""
        async with self._require_pool().acquire() as conn:
            await conn.execute(
                """
                INSERT INTO user_activity (chat_id, message_id, user_id, occurred_at, event_type, quantity)
                SELECT $1, $2, $3, $4, event_type, quantity
                FROM unnest($5::text[], $6::int[]) AS events(event_type, quantity)
                ON CONFLICT (chat_id, message_id, event_type) DO NOTHING
                """,
                chat_id,
                message_id,
                user_id,
                occurred_at,
                list(counts),
                list(counts.values()),
            )

    async def get_activity(self, *, start: datetime, end: datetime) -> ActivityReport:
        async with self._require_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                WITH events AS (
                    SELECT (occurred_at AT TIME ZONE 'UTC')::date AS day,
                           user_id, event_type, quantity
                    FROM user_activity
                    WHERE occurred_at >= $1 AND occurred_at < $2
                )
                SELECT day, event_type,
                       COUNT(*) FILTER (WHERE event_type = 'start') AS starts,
                       COUNT(DISTINCT user_id) FILTER (WHERE event_type = 'start') AS start_users,
                       COALESCE(SUM(quantity) FILTER (WHERE event_type <> 'start'), 0) AS links,
                       COUNT(DISTINCT user_id) FILTER (WHERE event_type <> 'start') AS link_users
                FROM events
                GROUP BY GROUPING SETS ((), (day), (event_type))
                """,
                start,
                end,
            )
            tracking_since = await conn.fetchval(
                "SELECT applied_at FROM schema_migrations WHERE name = $1", ACTIVITY_MIGRATION
            )
        totals = ActivityTotals()
        by_day: dict[date, ActivityTotals] = {}
        by_platform: dict[Platform, ActivityTotals] = {}
        for row in rows:
            counts = ActivityTotals(row["starts"], row["start_users"], row["links"], row["link_users"])
            if row["day"] is not None:
                by_day[row["day"]] = counts
            elif row["event_type"] is None:
                totals = counts
            elif row["event_type"] != "start":
                by_platform[Platform(row["event_type"])] = counts
        return ActivityReport(totals, by_day, by_platform, tracking_since)

    # ------------------------------------------------------------------ jobs
    @staticmethod
    def _row_to_job(row: Mapping[str, Any]) -> JobRecord:
        return JobRecord(
            id=row["id"],
            owner_id=int(row["owner_id"]),
            chat_id=int(row["chat_id"]),
            origin_message_id=int(row["origin_message_id"]),
            original_url=row["original_url"],
            platform=Platform(row["platform"]),
            delivery_mode=DeliveryMode(row["delivery_mode"]),
            state=JobState(row["state"]),
            request_key=row["request_key"],
            expected_count=row["expected_count"],
            delivered_count=int(row["delivered_count"]),
            result_message_ids=json.loads(row["result_message_ids"]),
            error_code=row["error_code"],
            parent_job_id=row["parent_job_id"],
            status_message_id=int(row["status_message_id"]) if row["status_message_id"] is not None else None,
            created_at=_to_iso(row["created_at"]),
            updated_at=_to_iso(row["updated_at"]),
            expires_at=_to_iso(row["expires_at"]),
            video_cap_bytes=int(row["video_cap_bytes"]) if row["video_cap_bytes"] is not None else None,
            inline_photos=bool(row["photo_sd"]),
            audio_only=bool(row["audio_only"]),
            caption_only=bool(row["caption_only"]),
            post_view=PostView(row["post_view"]),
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
        inline_photos: bool = False,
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

    async def reserve_job(self, job: JobRecord, *, max_active_per_user: int | None) -> ReserveOutcome:
        return await self._reserve_jobs((job,), max_active_per_user=max_active_per_user)

    async def has_batch(self, job: JobRecord) -> bool:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            return await self._has_batch_conn(conn, job)

    @staticmethod
    async def _has_batch_conn(conn: Any, job: JobRecord) -> bool:
        existing = await conn.fetchval(
            "SELECT 1 FROM jobs WHERE chat_id = $1 AND origin_message_id = $2 "
            "AND request_key LIKE 'batch:%' AND parent_job_id IS NULL LIMIT 1",
            job.chat_id,
            job.origin_message_id,
        )
        return existing is not None

    async def reserve_batch(self, jobs: Sequence[JobRecord]) -> ReserveOutcome:
        """Reserve all jobs from one message together."""
        return await self._reserve_jobs(jobs, max_active_per_user=None, batch=True)

    async def _reserve_jobs(
        self, jobs: Sequence[JobRecord], *, max_active_per_user: int | None, batch: bool = False
    ) -> ReserveOutcome:
        first = jobs[0]
        active_states = [s.value for s in ACTIVE_STATES]
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            # Serialize reservations per owner across all workers/processes.
            await conn.execute("SELECT pg_advisory_xact_lock($1)", first.owner_id)
            if batch:
                duplicate = await self._has_batch_conn(conn, first)
            else:
                existing = await conn.fetchval(
                    "SELECT 1 FROM jobs WHERE chat_id = $1 AND origin_message_id = $2 "
                    "AND delivery_mode = $3 AND request_key = $4 LIMIT 1",
                    first.chat_id,
                    first.origin_message_id,
                    first.delivery_mode.value,
                    first.request_key,
                )
                duplicate = existing is not None
            if duplicate:
                return ReserveOutcome.DUPLICATE
            if max_active_per_user is not None:
                active = await conn.fetchval(
                    "SELECT COUNT(*) FROM jobs WHERE owner_id = $1 AND state = ANY($2::text[])",
                    first.owner_id,
                    active_states,
                )
                if int(active or 0) >= max_active_per_user:
                    return ReserveOutcome.USER_BUSY
            await conn.executemany(
                "INSERT INTO jobs (id, owner_id, chat_id, origin_message_id, original_url, platform, "
                "delivery_mode, state, request_key, expected_count, delivered_count, result_message_ids, "
                "error_code, parent_job_id, status_message_id, created_at, updated_at, expires_at, "
                "video_cap_bytes, photo_sd, audio_only, caption_only, post_view) "
                "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23)",
                [
                    (
                        job.id,
                        job.owner_id,
                        job.chat_id,
                        job.origin_message_id,
                        job.original_url,
                        job.platform.value,
                        job.delivery_mode.value,
                        job.state.value,
                        job.request_key,
                        job.expected_count,
                        job.delivered_count,
                        json.dumps(job.result_message_ids),
                        job.error_code,
                        job.parent_job_id,
                        job.status_message_id,
                        parse_iso(job.created_at),
                        parse_iso(job.updated_at),
                        parse_iso(job.expires_at),
                        job.video_cap_bytes,
                        bool(job.inline_photos),
                        bool(job.audio_only),
                        bool(job.caption_only),
                        job.post_view.value,
                    )
                    for job in jobs
                ],
            )
        return ReserveOutcome.ACCEPTED

    async def cancel_queued_jobs(self, job_ids: Sequence[str]) -> None:
        if not job_ids:
            return
        ids = list(dict.fromkeys(job_ids))
        now = self._clock()
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            rows = await conn.fetch(
                "UPDATE jobs SET state = $1, updated_at = $2 WHERE id = ANY($3::text[]) AND state = $4 RETURNING id",
                JobState.CANCELLED.value,
                now,
                ids,
                JobState.QUEUED.value,
            )
            if len(rows) != len(ids):
                raise IllegalTransitionError("one or more jobs are no longer queued")

    async def get_job(self, job_id: str) -> JobRecord | None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM jobs WHERE id = $1", job_id)
        return self._row_to_job(row) if row else None

    async def transition(
        self,
        job_id: str,
        new_state: JobState,
        *,
        error_code: ErrorCode | str | None = None,
        expected_count: int | None = None,
    ) -> JobRecord:
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow("SELECT * FROM jobs WHERE id = $1 FOR UPDATE", job_id)
            if row is None:
                raise KeyError(job_id)
            current = JobState(row["state"])
            if new_state not in ALLOWED_TRANSITIONS.get(current, frozenset()):
                raise IllegalTransitionError(f"{current.value} -> {new_state.value}")
            updated = await conn.fetchrow(
                "UPDATE jobs SET state = $1, updated_at = $2, "
                "error_code = COALESCE($3, error_code), expected_count = COALESCE($4, expected_count) "
                "WHERE id = $5 RETURNING *",
                new_state.value,
                self._clock(),
                str(error_code) if error_code is not None else None,
                expected_count,
                job_id,
            )
        return self._row_to_job(updated)

    async def set_status_message(self, job_id: str, message_id: int) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE jobs SET status_message_id = $1, updated_at = $2 WHERE id = $3",
                message_id,
                self._clock(),
                job_id,
            )

    async def record_delivery(
        self,
        job_id: str,
        batch_index: int,
        positions: list[int],
        outcome: str,
        message_ids: list[int],
        error_code: ErrorCode | str | None = None,
    ) -> None:
        now = self._clock()
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(
                "INSERT INTO job_deliveries (job_id, batch_index, positions, outcome, "
                "message_ids, error_code, created_at) VALUES ($1,$2,$3,$4,$5,$6,$7) "
                "ON CONFLICT (job_id, batch_index) DO UPDATE SET "
                "positions = EXCLUDED.positions, outcome = EXCLUDED.outcome, "
                "message_ids = EXCLUDED.message_ids, error_code = EXCLUDED.error_code, "
                "created_at = EXCLUDED.created_at",
                job_id,
                batch_index,
                json.dumps(positions),
                outcome,
                json.dumps(message_ids),
                str(error_code) if error_code is not None else None,
                now,
            )
            if outcome == "sent":
                row = await conn.fetchrow(
                    "SELECT delivered_count, result_message_ids FROM jobs WHERE id = $1 FOR UPDATE",
                    job_id,
                )
                if row:
                    ids = json.loads(row["result_message_ids"]) + message_ids
                    await conn.execute(
                        "UPDATE jobs SET delivered_count = $1, result_message_ids = $2, updated_at = $3 WHERE id = $4",
                        int(row["delivered_count"]) + len(positions),
                        json.dumps(ids),
                        now,
                        job_id,
                    )

    async def list_deliveries(self, job_id: str) -> list[DeliveryRow]:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM job_deliveries WHERE job_id = $1 ORDER BY batch_index",
                job_id,
            )
        return [
            DeliveryRow(
                int(r["batch_index"]),
                json.loads(r["positions"]),
                r["outcome"],
                json.loads(r["message_ids"]),
                r["error_code"],
            )
            for r in rows
        ]

    async def get_caption_expansion(self, job_id: str, message_id: int) -> tuple[CaptionExpansion, bool] | None:
        """Read captions from older messages that already have a toggle button."""
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT caption_json, original_button FROM caption_expansions WHERE job_id = $1 AND message_id = $2",
                job_id,
                message_id,
            )
        if row:
            with contextlib.suppress(ValueError):
                return CaptionExpansion.model_validate_json(row["caption_json"]), bool(row["original_button"])
        return None

    async def active_jobs(self, owner_id: int | None = None) -> list[JobRecord]:
        active_states = [s.value for s in ACTIVE_STATES]
        pool = self._require_pool()
        async with pool.acquire() as conn:
            if owner_id is not None:
                rows = await conn.fetch(
                    "SELECT * FROM jobs WHERE state = ANY($1::text[]) AND owner_id = $2 ORDER BY created_at",
                    active_states,
                    owner_id,
                )
            else:
                rows = await conn.fetch(
                    "SELECT * FROM jobs WHERE state = ANY($1::text[]) ORDER BY created_at",
                    active_states,
                )
        return [self._row_to_job(r) for r in rows]

    # ------------------------------------------------------------------ recovery / retention
    async def interrupt_nonterminal(self) -> list[JobRecord]:
        active_states = [s.value for s in ACTIVE_STATES]
        now = self._clock()
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            rows = await conn.fetch(
                "UPDATE jobs SET state = $1, error_code = $2, updated_at = $3 "
                "WHERE state = ANY($4::text[]) RETURNING *",
                JobState.INTERRUPTED.value,
                ErrorCode.INTERRUPTED.value,
                now,
                active_states,
            )
        return [self._row_to_job(r) for r in rows]

    async def purge_expired(self) -> PurgeResult:
        now = self._clock()
        terminal_states = [s.value for s in TERMINAL_STATES]
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            deliveries = await conn.fetchval(
                "SELECT COUNT(*) FROM job_deliveries WHERE job_id IN "
                "(SELECT id FROM jobs WHERE expires_at <= $1 AND state = ANY($2::text[]))",
                now,
                terminal_states,
            )
            deleted_jobs = await conn.fetch(
                "DELETE FROM jobs WHERE expires_at <= $1 AND state = ANY($2::text[]) RETURNING id",
                now,
                terminal_states,
            )
            await conn.execute("DELETE FROM media_cache WHERE expires_at <= $1", now)
            await conn.execute("DELETE FROM post_screenshots WHERE expires_at <= $1", now)
            await conn.execute("DELETE FROM user_activity WHERE occurred_at < $1", now - ACTIVITY_RETENTION)
        expired_keys = [k for k, (_entry, exp) in self._media_mem.items() if exp <= now]
        for k in expired_keys:
            self._media_mem.pop(k, None)
        return PurgeResult(jobs=len(deleted_jobs), deliveries=int(deliveries or 0))

    # ------------------------------------------------------------------ media file_id cache
    def _cache_put_mem(self, key: tuple[str, str, str, int], entry: CachedPost, expires_at: datetime) -> None:
        if self._mem_cache_limit <= 0:
            return
        self._media_mem[key] = (entry, expires_at)
        self._media_mem.move_to_end(key)
        while len(self._media_mem) > self._mem_cache_limit:
            self._media_mem.popitem(last=False)

    async def get_media_cache(
        self, platform: Platform, post_id: str, delivery_mode: DeliveryMode, video_cap_bytes: int | None = None
    ) -> CachedPost | None:
        key = (platform.value, post_id, delivery_mode.value, video_cap_bytes or 0)
        now = self._clock()
        mem = self._media_mem.get(key)
        if mem is not None:
            entry, expires_at = mem
            if expires_at > now:
                self._media_mem.move_to_end(key)
                return entry
            self._media_mem.pop(key, None)

        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT expected_count, items_json, expires_at, post_details_json FROM media_cache "
                "WHERE platform = $1 AND post_id = $2 AND delivery_mode = $3 AND video_cap_bytes = $4 "
                "AND expires_at > $5",
                *key,
                now,
            )
        if row is None:
            return None
        try:
            raw_items = json.loads(row["items_json"])
            items = [
                CachedMediaItem(
                    position=int(i["position"]),
                    kind=ItemKind(i["kind"]),
                    send_as=str(i["send_as"]),
                    file_id=str(i["file_id"]),
                    width=i.get("width"),
                    height=i.get("height"),
                    duration_seconds=i.get("duration_seconds"),
                    size_bytes=i.get("size_bytes"),
                )
                for i in raw_items
            ]
        except (ValueError, KeyError, TypeError):
            return None
        if not items:
            return None
        post_details = None
        if row["post_details_json"] is not None:
            with contextlib.suppress(ValueError):
                raw_stats = json.loads(row["post_details_json"])
                if isinstance(raw_stats, dict):
                    raw_stats.pop("article", None)  # Older cache entries included extra TikTok page text.
                    post_details = PostDetails.model_validate(raw_stats)
        entry = CachedPost(
            platform=platform,
            post_id=post_id,
            delivery_mode=delivery_mode,
            expected_count=row["expected_count"],
            items=items,
            video_cap_bytes=video_cap_bytes,
            post_details=post_details,
        )
        self._cache_put_mem(key, entry, parse_iso(row["expires_at"]))
        return entry

    async def put_media_cache(self, entry: CachedPost, *, ttl_seconds: int) -> None:
        if ttl_seconds <= 0 or not entry.items:
            return
        now = self._clock()
        expires_at = now + timedelta(seconds=ttl_seconds)
        payload = json.dumps([asdict(item) for item in entry.items])
        details_json = entry.post_details.model_dump_json() if entry.post_details is not None else None
        key = (entry.platform.value, entry.post_id, entry.delivery_mode.value, entry.video_cap_bytes or 0)
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO media_cache "
                "(platform, post_id, delivery_mode, video_cap_bytes, expected_count, items_json, "
                "created_at, expires_at, post_details_json) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) "
                "ON CONFLICT (platform, post_id, delivery_mode, video_cap_bytes) DO UPDATE SET "
                "expected_count = EXCLUDED.expected_count, items_json = EXCLUDED.items_json, "
                "created_at = EXCLUDED.created_at, expires_at = EXCLUDED.expires_at, "
                "post_details_json = EXCLUDED.post_details_json",
                *key,
                entry.expected_count,
                payload,
                now,
                expires_at,
                details_json,
            )
        self._cache_put_mem(key, entry, expires_at)

    async def delete_media_cache(
        self, platform: Platform, post_id: str, delivery_mode: DeliveryMode, video_cap_bytes: int | None = None
    ) -> None:
        key = (platform.value, post_id, delivery_mode.value, video_cap_bytes or 0)
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM media_cache "
                "WHERE platform = $1 AND post_id = $2 AND delivery_mode = $3 AND video_cap_bytes = $4",
                *key,
            )
        self._media_mem.pop(key, None)

    # ------------------------------------------------------------------ caption image file_id cache
    async def get_post_screenshot(self, platform: Platform, post_id: str) -> CachedScreenshot | None:
        now = self._clock()
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT file_id, send_as FROM post_screenshots "
                "WHERE platform = $1 AND post_id = $2 AND expires_at > $3",
                platform.value,
                post_id,
                now,
            )
        if row is None or not row["file_id"] or row["send_as"] not in ("photo", "document"):
            return None
        return CachedScreenshot(file_id=str(row["file_id"]), send_as=str(row["send_as"]))

    async def put_post_screenshot(
        self, platform: Platform, post_id: str, shot: CachedScreenshot, *, ttl_seconds: int
    ) -> None:
        if ttl_seconds <= 0 or not shot.file_id or shot.send_as not in ("photo", "document"):
            return
        now = self._clock()
        expires_at = now + timedelta(seconds=ttl_seconds)
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO post_screenshots (platform, post_id, file_id, send_as, created_at, expires_at) "
                "VALUES ($1,$2,$3,$4,$5,$6) "
                "ON CONFLICT (platform, post_id) DO UPDATE SET "
                "file_id = EXCLUDED.file_id, send_as = EXCLUDED.send_as, "
                "created_at = EXCLUDED.created_at, expires_at = EXCLUDED.expires_at",
                platform.value,
                post_id,
                shot.file_id,
                shot.send_as,
                now,
                expires_at,
            )

    async def delete_post_screenshot(self, platform: Platform, post_id: str) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM post_screenshots WHERE platform = $1 AND post_id = $2",
                platform.value,
                post_id,
            )

    # ------------------------------------------------------------------ preferences
    async def _load_prefs(self, owner_id: int) -> _UserPrefs:
        cached = self._prefs_mem.get(owner_id)
        if cached is not None:
            self._prefs_mem.move_to_end(owner_id)
            return cached
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT "
                "  (SELECT delivery_mode FROM preferences WHERE owner_id = $1) AS delivery_mode, "
                "  (SELECT max_bytes FROM video_cap_preferences WHERE owner_id = $1) AS video_cap, "
                "  (SELECT photo_sd FROM photo_quality_preferences WHERE owner_id = $1) AS photo_sd, "
                "  (SELECT post_view FROM post_view_preferences WHERE owner_id = $1) AS post_view, "
                "  (SELECT language FROM language_preferences WHERE owner_id = $1) AS language",
                owner_id,
            )
            btn_rows = await conn.fetch(
                "SELECT platform, enabled FROM original_button_preferences WHERE owner_id = $1",
                owner_id,
            )
        if row is not None:
            raw_mode = row["delivery_mode"]
            raw_cap = row["video_cap"]
            raw_sd = row["photo_sd"]
            raw_view = row["post_view"]
            raw_lang = row["language"]
            prefs = _UserPrefs(
                delivery_mode=DeliveryMode(raw_mode) if raw_mode is not None else None,
                video_cap=int(raw_cap) if raw_cap is not None else None,
                inline_photos=True if raw_sd is None else bool(raw_sd),
                post_view=PostView(raw_view) if raw_view is not None else PostView.DETAIL,
                orig_buttons={str(r["platform"]): bool(r["enabled"]) for r in btn_rows},
                language=str(raw_lang) if raw_lang is not None else None,
            )
        else:
            prefs = _UserPrefs(orig_buttons={str(r["platform"]): bool(r["enabled"]) for r in btn_rows})
        self._prefs_mem[owner_id] = prefs
        self._prefs_mem.move_to_end(owner_id)
        while len(self._prefs_mem) > PREF_CACHE_LIMIT:
            self._prefs_mem.popitem(last=False)
        return prefs

    async def get_language(self, owner_id: int) -> str | None:
        return (await self._load_prefs(owner_id)).language

    async def set_language(self, owner_id: int, language: str) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO language_preferences (owner_id, language) VALUES ($1, $2) "
                "ON CONFLICT (owner_id) DO UPDATE SET language = EXCLUDED.language",
                owner_id,
                language,
            )
        if owner_id in self._prefs_mem:
            self._prefs_mem[owner_id].language = language

    async def get_post_view(self, owner_id: int) -> PostView:
        return (await self._load_prefs(owner_id)).post_view

    async def set_post_view(self, owner_id: int, view: PostView) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO post_view_preferences (owner_id, post_view) VALUES ($1, $2) "
                "ON CONFLICT (owner_id) DO UPDATE SET post_view = EXCLUDED.post_view",
                owner_id,
                view.value,
            )
        if owner_id in self._prefs_mem:
            self._prefs_mem[owner_id].post_view = view

    async def inline_photos_enabled(self, owner_id: int) -> bool:
        return (await self._load_prefs(owner_id)).inline_photos

    async def set_inline_photos_enabled(self, owner_id: int, enabled: bool) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO photo_quality_preferences (owner_id, photo_sd) VALUES ($1, $2) "
                "ON CONFLICT (owner_id) DO UPDATE SET photo_sd = EXCLUDED.photo_sd",
                owner_id,
                bool(enabled),
            )
        if owner_id in self._prefs_mem:
            self._prefs_mem[owner_id].inline_photos = bool(enabled)

    async def get_video_cap(self, owner_id: int) -> int | None:
        return (await self._load_prefs(owner_id)).video_cap

    async def set_video_cap(self, owner_id: int, max_bytes: int | None) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            if max_bytes is None:
                await conn.execute("DELETE FROM video_cap_preferences WHERE owner_id = $1", owner_id)
            else:
                await conn.execute(
                    "INSERT INTO video_cap_preferences (owner_id, max_bytes) VALUES ($1, $2) "
                    "ON CONFLICT (owner_id) DO UPDATE SET max_bytes = EXCLUDED.max_bytes",
                    owner_id,
                    max_bytes,
                )
        if owner_id in self._prefs_mem:
            self._prefs_mem[owner_id].video_cap = max_bytes

    async def get_delivery_mode(self, owner_id: int, default: DeliveryMode) -> DeliveryMode:
        mode = (await self._load_prefs(owner_id)).delivery_mode
        return mode if mode is not None else default

    async def set_delivery_mode(self, owner_id: int, mode: DeliveryMode) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO preferences (owner_id, delivery_mode) VALUES ($1, $2) "
                "ON CONFLICT (owner_id) DO UPDATE SET delivery_mode = EXCLUDED.delivery_mode",
                owner_id,
                mode.value,
            )
        if owner_id in self._prefs_mem:
            self._prefs_mem[owner_id].delivery_mode = mode

    async def original_button_enabled(self, owner_id: int, platform: Platform) -> bool:
        val = (await self._load_prefs(owner_id)).orig_buttons.get(platform.value)
        return (platform is Platform.X) if val is None else val

    async def set_original_button_enabled(self, owner_id: int, platform: Platform, enabled: bool) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO original_button_preferences (owner_id, platform, enabled) VALUES ($1, $2, $3) "
                "ON CONFLICT (owner_id, platform) DO UPDATE SET enabled = EXCLUDED.enabled",
                owner_id,
                platform.value,
                bool(enabled),
            )
        if owner_id in self._prefs_mem:
            self._prefs_mem[owner_id].orig_buttons[platform.value] = bool(enabled)
