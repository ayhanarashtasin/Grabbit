"""Grabbit entry point: PostgreSQL connect/migrate, startup recovery, long polling, and graceful shutdown.

uv run python -m app.main
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.exceptions import TelegramUnauthorizedError
from aiogram.methods import GetUpdates, TelegramMethod
from aiogram.types import BotCommand, ReplyParameters
from aiohttp import TCPConnector

from app.bot import callbacks, handlers, inline, messages
from app.bot.auth import AuthMiddleware
from app.bot.context import AppContext, InlineTarget
from app.bot.keyboards import retry_keyboard
from app.bot.middleware import ErrorBoundaryMiddleware
from app.bot.notifier import TelegramNotifier
from app.config import Settings
from app.core.contracts import JobRecord
from app.core.errors import ConfigError
from app.core.job_queue import JobQueue
from app.core.net_guard import tuned_socket_factory
from app.core.ports import ExtractionBackend
from app.core.rate_limit import RateLimiter
from app.core.url_validator import parse_hosts_config
from app.core.worker import JobRunner
from app.logging_setup import log_event, setup_logging
from app.services.alerts import AlertMonitor
from app.services.cleanup import WorkspaceManager
from app.services.health import Heartbeat, write_heartbeat
from app.storage.db import Database, PurgeResult

log = logging.getLogger("app.main")

HOUSEKEEPING_INTERVAL = 30.0
POLL_WATCHDOG_SECONDS = 300.0

BOT_COMMANDS = [
    BotCommand(command="start", description="How to use the bot"),
    BotCommand(command="audio", description="Extract audio as MP3 from a video link"),
    BotCommand(command="settings", description="Video, photo, and view settings"),
    BotCommand(command="language", description="Choose bot language"),
    BotCommand(command="maxcap", description="Set max video size (e.g. /maxcap 5MB)"),
    BotCommand(command="cancel", description="Stop the current download"),
    BotCommand(command="help", description="Supported links & commands"),
]


HOSTED_API_RPS = 26.0  # Stay safely below Telegram's ~30 req/s global hosted Bot API limit.


class TrackingSession(AiohttpSession):
    """Tracks `getUpdates` liveness, keeps warm TCP_NODELAY sockets, and paces hosted Bot API traffic."""

    last_poll_ok: float | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pace_rate = HOSTED_API_RPS
        self._pace_tokens = HOSTED_API_RPS
        self._pace_last = time.monotonic()
        self._pace_lock: asyncio.Lock | None = None
        if self._connector_type is TCPConnector:
            self._connector_init["keepalive_timeout"] = 60.0
            self._connector_init["socket_factory"] = tuned_socket_factory

    async def _pace_hosted_request(self) -> None:
        if self.api.is_local:
            return
        if self._pace_lock is None:
            self._pace_lock = asyncio.Lock()
        async with self._pace_lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self._pace_last)
            self._pace_last = now
            self._pace_tokens = min(self._pace_rate, self._pace_tokens + elapsed * self._pace_rate)
            self._pace_tokens -= 1.0
            wait = 0.0 if self._pace_tokens >= 0.0 else (-self._pace_tokens / self._pace_rate)
        if wait > 0:
            await asyncio.sleep(wait)

    async def make_request(
        self,
        bot: Bot,
        method: TelegramMethod,
        timeout: int | None = None,
    ):  # type: ignore[override]
        if not isinstance(method, GetUpdates):
            await self._pace_hosted_request()
        result = await super().make_request(bot, method, timeout)
        if isinstance(method, GetUpdates):
            self.last_poll_ok = time.monotonic()
        return result


def build_bot(settings: Settings) -> Bot:
    api = (
        TelegramAPIServer.from_base(settings.local_bot_api_url.rstrip("/"), is_local=True)
        if settings.bot_api_mode == "local"
        else None
    )
    session = TrackingSession(api=api) if api else TrackingSession()
    return Bot(
        token=settings.resolved_token(),
        session=session,
        # Plain text only (no parse_mode) so untrusted creator captions cannot inject markup
        # and explicit MessageEntity ranges (expandable_blockquote, text_link) apply cleanly.
        default=DefaultBotProperties(link_preview_is_disabled=True),
    )


def build_dispatcher(settings: Settings, ctx: AppContext) -> Dispatcher:
    dp = Dispatcher()
    dp.update.outer_middleware(
        AuthMiddleware(
            settings.allowed_user_ids,
            admin_user_ids=settings.effective_admin_ids(),
            private_only=settings.private_chat_only,
            public_access=settings.public_access,
            db=ctx.db,
        )
    )
    dp.update.outer_middleware(ErrorBoundaryMiddleware())
    dp["ctx"] = ctx
    dp.include_router(callbacks.create_router())
    dp.include_router(inline.create_router())
    dp.include_router(handlers.create_router())
    return dp


@dataclass
class RecoveryReport:
    interrupted: list[JobRecord]
    removed_workspaces: list[str]
    purged: PurgeResult


async def recover_on_startup(db: Database, workspaces: WorkspaceManager) -> RecoveryReport:
    """Make the world consistent after a (possibly crashed) previous run."""
    interrupted = await db.interrupt_nonterminal()
    removed = workspaces.sweep(startup=True)
    purged = await db.purge_expired()
    return RecoveryReport(interrupted, removed, purged)


async def notify_interrupted(bot: Bot, jobs: list[JobRecord]) -> None:
    """Tell affected users about jobs interrupted by a restart. Best effort."""
    for job in jobs:
        if job.origin_message_id <= 0:
            continue  # Inline staging job; no user message in the staging channel to reply to.
        text = messages.final_text(
            messages.FinalReport(state=job.state, original_url=job.original_url, delivered=job.delivered_count)
        )
        if not text:
            continue
        try:
            await bot.send_message(
                job.chat_id,
                text,
                reply_markup=retry_keyboard(job.id),
                reply_parameters=ReplyParameters(message_id=job.origin_message_id, allow_sending_without_reply=True),
            )
        except Exception as exc:
            log_event(log, logging.WARNING, "could not notify about interrupted job", error_type=type(exc).__name__)


async def housekeeping(
    settings: Settings,
    db: Database,
    workspaces: WorkspaceManager,
    extractor,
    session: TrackingSession,
    started: float,
    *,
    alerts: AlertMonitor | None = None,
    failures: Callable[[], int] = lambda: 0,
) -> None:
    """Periodic: heartbeat, expiry purge, orphan sweep, disk/worker/poll watchdogs."""
    while True:
        try:
            purged = await db.purge_expired()
            swept = workspaces.sweep()
            if purged.jobs or swept:
                log_event(log, logging.INFO, "housekeeping", purged_jobs=purged.jobs, swept_workspaces=len(swept))
            worker_ok = await extractor.health()
            free = workspaces.free_bytes()
            if alerts is not None:
                await alerts.check(consecutive_failures=failures(), free_bytes=free)
            poll_age = None if session.last_poll_ok is None else time.monotonic() - session.last_poll_ok
            db_ok = await db.check_writable()
            write_heartbeat(
                settings.heartbeat_file,
                Heartbeat(
                    ts=time.time(),
                    poll_age=poll_age,
                    db_ok=db_ok,
                    worker_ok=worker_ok,
                    disk_free=free,
                    started=started,
                ),
            )
            if free < settings.min_free_disk_bytes:
                log_event(log, logging.WARNING, "low disk space", free_mb=free // 1_000_000)
            if poll_age is not None and poll_age > POLL_WATCHDOG_SECONDS:
                log_event(log, logging.CRITICAL, "polling stalled; exiting for restart", poll_age=round(poll_age))
                os._exit(1)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_event(log, logging.ERROR, "housekeeping error", error_type=type(exc).__name__)
        await asyncio.sleep(min(HOUSEKEEPING_INTERVAL, float(settings.heartbeat_interval_seconds)))


def warn_missing_media_tools(which: Callable[[str], str | None] = shutil.which) -> list[str]:
    """Log an actionable warning if ffmpeg or ffprobe is missing on PATH."""
    missing = [tool for tool in ("ffmpeg", "ffprobe") if which(tool) is None]
    if missing:
        log_event(
            log,
            logging.WARNING,
            "required media tool(s) not found on PATH: video probing/merging/remuxing will fail "
            "(Windows: `winget install Gyan.FFmpeg`; Ubuntu/Debian: `sudo apt install ffmpeg`)",
            missing=",".join(missing),
        )
    return missing


def _ensure_local_postgres(dsn: str) -> None:
    """Start the user-local Windows PostgreSQL cluster if configured for localhost:5432."""
    if os.name != "nt":
        return
    parsed = urlparse(dsn)
    if parsed.hostname not in ("127.0.0.1", "localhost") or (parsed.port or 5432) != 5432:
        return
    local_app = os.environ.get("LOCALAPPDATA")
    if not local_app:
        return
    pg_root = Path(local_app) / "GrabbitPostgres"
    pg_ctl = pg_root / "pgsql" / "bin" / "pg_ctl.exe"
    data_dir = pg_root / "data"
    if not pg_ctl.is_file() or not (data_dir / "PG_VERSION").is_file():
        return
    try:
        with socket.create_connection(("127.0.0.1", 5432), timeout=0.5):
            return
    except OSError:
        pass
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    subprocess.run(
        [str(pg_ctl), "-D", str(data_dir), "-l", str(pg_root / "postgres.log"), "-w", "-t", "15", "start"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
        check=False,
        timeout=20,
    )
    log_event(log, logging.INFO, "started local PostgreSQL")


async def amain() -> None:
    settings = Settings()
    setup_logging(settings.log_level)
    try:
        settings.validate_for_startup()
    except ConfigError as exc:
        log_event(log, logging.CRITICAL, "refusing to start: invalid configuration", problems=str(exc))
        raise SystemExit(2) from exc
    try:
        await run(settings)
    except TelegramUnauthorizedError:
        log_event(
            log, logging.CRITICAL, "Telegram rejected the bot token (wrong or revoked): fix the secret and restart"
        )
        raise SystemExit(3) from None
    except Exception:
        log.critical("fatal error", exc_info=True)
        raise SystemExit(1) from None


async def run(
    settings: Settings,
    *,
    extractor: ExtractionBackend | None = None,
    db: Database | None = None,
    handle_signals: bool = True,
) -> None:
    """Wire everything together and poll until stopped."""
    if settings.public_access:
        log_event(log, logging.INFO, "public access enabled", private_chat_only=settings.private_chat_only)
    elif not settings.allowed_user_ids:
        log_event(log, logging.WARNING, "ALLOWED_USER_IDS is empty: every request will be rejected")
    if settings.worker_mode == "inprocess":
        warn_missing_media_tools()

    from app.extractors.factory import build_extraction_backend
    from app.services.telegram_sender import TelegramDeliverer

    owns_db = db is None
    if db is None:
        dsn = settings.resolved_database_url()
        await asyncio.to_thread(_ensure_local_postgres, dsn)
        db = Database(
            dsn,
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
            mem_cache_limit=settings.media_cache_mem_limit,
        )
        await db.connect()
    await db.migrate()

    workspaces = WorkspaceManager(
        settings.work_dir,
        orphan_ttl=timedelta(minutes=settings.orphan_ttl_minutes),
        shared_group=settings.worker_mode == "remote",
    )
    report = await recover_on_startup(db, workspaces)
    log_event(
        log,
        logging.INFO,
        "startup recovery",
        interrupted=len(report.interrupted),
        removed_workspaces=len(report.removed_workspaces),
        purged_jobs=report.purged.jobs,
    )

    bot = build_bot(settings)
    session = bot.session
    assert isinstance(session, TrackingSession)
    extractor = extractor or build_extraction_backend(settings)
    inline_targets: dict[str, InlineTarget] = {}
    notifier = TelegramNotifier(
        bot, db, min_interval=settings.status_edit_min_interval_seconds, inline_targets=inline_targets
    )
    deliverer = TelegramDeliverer(bot, db, settings, workspaces, inline_targets=inline_targets)
    queue = JobQueue(
        db,
        max_queue_size=settings.max_queue_size,
        max_active_per_user=settings.max_active_jobs_per_user,
        max_concurrent=settings.max_concurrent_jobs,
    )
    runner = JobRunner(
        settings=settings, db=db, extractor=extractor, deliverer=deliverer, notifier=notifier, workspaces=workspaces
    )
    rate_limiter = RateLimiter(settings.rate_limit_per_minute, settings.rate_limit_per_day)
    ctx = AppContext(
        settings=settings,
        db=db,
        queue=queue,
        notifier=notifier,
        rate_limiter=rate_limiter,
        workspaces=workspaces,
        extra_hosts=parse_hosts_config(settings.extra_allowed_hosts),
        inline_targets=inline_targets,
    )
    dp = build_dispatcher(settings, ctx)

    started = time.time()
    admin_ids = settings.effective_admin_ids()
    alerts = (
        AlertMonitor(
            bot,
            admin_ids,
            failure_threshold=settings.alert_failure_threshold,
            min_free_bytes=settings.min_free_disk_bytes,
        )
        if (settings.alerts_enabled and admin_ids)
        else None
    )
    hk = asyncio.create_task(
        housekeeping(
            settings,
            db,
            workspaces,
            extractor,
            session,
            started,
            alerts=alerts,
            failures=lambda: runner.consecutive_extraction_failures,
        ),
        name="housekeeping",
    )
    queue.start(runner)
    try:
        try:
            await bot.set_my_commands(BOT_COMMANDS)
        except Exception as exc:
            log_event(log, logging.WARNING, "could not register bot commands", error_type=type(exc).__name__)
        await notify_interrupted(bot, report.interrupted)
        log_event(
            log,
            logging.INFO,
            "Grabbit started",
            mode=settings.bot_api_mode,
            worker=settings.worker_mode,
            env=settings.app_env,
            max_concurrent=settings.max_concurrent_jobs,
        )
        await dp.start_polling(
            bot,
            allowed_updates=["message", "channel_post", "callback_query", "inline_query", "chosen_inline_result"],
            handle_signals=handle_signals,
            polling_timeout=settings.polling_timeout_seconds,
        )
    finally:
        log_event(log, logging.INFO, "shutting down")
        hk.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await hk
        leftover = await queue.stop()
        interrupted_jobs = [await db.get_job(h.job.id) or h.job for h in leftover]
        await notify_interrupted(bot, interrupted_jobs)
        await deliverer.aclose()
        await extractor.aclose()
        await bot.session.close()
        if owns_db:
            await db.close()


def main() -> None:
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(amain())


if __name__ == "__main__":
    main()
