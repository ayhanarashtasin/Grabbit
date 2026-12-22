"""Comprehensive verification suite for Grabbit (message design system, backend parity, PostgreSQL SQL)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from aiogram.filters import CommandObject
from aiogram.types import Message

from app.bot import auth, callbacks, handlers, keyboards, messages
from app.bot.context import AppContext
from app.bot.notifier import TelegramNotifier
from app.config import Settings
from app.core.contracts import (
    Access,
    CaptionExpansion,
    DeliveryMode,
    ExtractionRequest,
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
)
from app.core.errors import BotError, ConfigError, ErrorCode
from app.core.job_queue import MAX_BATCH_LINKS, BatchPosition, CancelKind, JobHandle, JobQueue, SubmitStatus
from app.core.rate_limit import RateLimiter
from app.core.url_validator import validate_url
from app.core.worker import JobRunner
from app.extractors.fast_api import parse_instagram_html, parse_tiktok_rehydration
from app.logging_setup import redact
from app.main import build_bot
from app.media.delivery_plan import Caps, SendAs, plan_attribution, plan_delivery, utf16_length
from app.services.cleanup import WorkspaceManager
from app.services.telegram_sender import TelegramDeliverer
from app.storage.db import (
    MIGRATIONS_DIR,
    BotStats,
    CachedMediaItem,
    CachedPost,
    Database,
    ReserveOutcome,
)
from tests.fakes import FakeAsyncpgConn, FakeAsyncpgPool, FakeBot, FakeVideoExtractor, MemoryDatabase


# ------------------------------------------------------------------ 1. Config, Bot Properties & Redaction
def test_config_production_validation_reel_owners_and_legacy_env_compat(tmp_path: Path) -> None:
    cookies = tmp_path / "reel.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

    s = Settings(
        _env_file=None,
        app_env="production",
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567",
        database_url="postgresql://grabbit:super_secret_pw@127.0.0.1:5432/grabbit",
        admin_user_ids="111,222",
        allowed_user_ids="333",
        instagram_reel_cookies_file=cookies,
        max_concurrent_jobs=32,
        max_queue_size=2000,
        media_cache_ttl_seconds=2_592_000,
        # Legacy Grabbit env keys must be silently ignored via extra="ignore".
        welcome_logo_enabled=True,  # type: ignore[call-arg]
        show_source_link=False,  # type: ignore[call-arg]
        x_screenshot_enabled=False,  # type: ignore[call-arg]
        max_batch_links=5,  # type: ignore[call-arg]
    )
    s.validate_for_startup()
    assert s.public_access is True
    assert s.effective_admin_ids() == [111, 222]
    assert s.instagram_reel_owner_ids == frozenset({111, 222, 333})

    bot = build_bot(s)
    assert bot.default.parse_mode is None
    assert bot.default.link_preview_is_disabled is True

    bad_dsn = Settings(
        _env_file=None,
        app_env="production",
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567",
        database_url="postgresql://grabbit:replace_me@127.0.0.1:5432/grabbit",
    )
    with pytest.raises(ConfigError, match="placeholder password"):
        bad_dsn.validate_for_startup()

    bad_pool = Settings(
        _env_file=None,
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567",
        database_url="postgresql://grabbit:ok@127.0.0.1:5432/grabbit",
        db_pool_min_size=10,
        db_pool_max_size=5,
    )
    with pytest.raises(ConfigError, match="DB_POOL_MIN_SIZE"):
        bad_pool.validate_for_startup()


def test_logging_redacts_postgres_dsn() -> None:
    leaked = "connect failed: postgresql://grabbit:MySecretPass123@10.0.0.5:5432/grabbit"
    cleaned = redact(leaked)
    assert "MySecretPass123" not in cleaned
    assert "<url>" in cleaned


# ------------------------------------------------------------------ 2. Message Design System & Keyboards
def test_plain_text_message_design_system() -> None:
    assert MAX_BATCH_LINKS == 20
    assert messages.FETCHING == "🐇 Grabbing your media..."
    assert messages.FETCHING_AUDIO == "🎧 Grabbing the audio..."
    assert messages.FETCHING_CAPTION == "📝 Grabbing the caption..."
    assert messages.LINK_QUEUED == "📋 Added to my queue."
    assert messages.SENDING == "📤 Bringing it back to you..."
    assert messages.CAPTION_BUTTON == "Download Caption"
    assert f"up to {MAX_BATCH_LINKS} links" in messages.START_TEXT
    assert "/audio Followed by a video link" in messages.HELP_TEXT
    assert "Download Caption" in messages.HELP_TEXT

    # No HTML tags anywhere in plain-text messages or admin helpers.
    stats_out = messages.stats_text(
        BotStats(
            total_users=10,
            dau_24h=5,
            mau_30d=9,
            jobs_24h=20,
            completed_24h=19,
            failed_24h=1,
            cached_posts=7,
            banned_users=1,
        ),
        running=2,
        waiting=3,
        free_bytes=5_000_000_000,
    )
    for text in (
        messages.START_TEXT,
        messages.HELP_TEXT,
        messages.SETTINGS_TEXT,
        *messages.SETTINGS_SECTION_TEXT.values(),
        stats_out,
        messages.ban_text(42, True),
        messages.rate_limited_text(30),
        messages.original_link_line("https://x.com/u/status/1"),
    ):
        assert "<b>" not in text and "<code>" not in text and "<i>" not in text

    # Error reason coverage from TiktokVideoGenerationBot.
    assert "HTTP 401" in messages.error_text(BotError(ErrorCode.ACCESS_RESTRICTED, reason="http_unauthorized"))
    assert "single video" in messages.error_text(BotError(ErrorCode.UNSUPPORTED_POST, reason="audio_requires_video"))
    assert "any audio" in messages.error_text(BotError(ErrorCode.UNSUPPORTED_POST, reason="no_audio_stream"))
    assert "platform" in messages.error_text(BotError(ErrorCode.INVALID_URL, reason="host_not_allowed"))
    assert "any media" in messages.error_text(BotError(ErrorCode.UNSUPPORTED_POST, reason="no_media"))
    assert "expired" in messages.error_text(BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, reason="story_expired"))
    assert "MP3" in messages.error_text(BotError(ErrorCode.MEDIA_INVALID, reason="audio_conversion_failed"))
    assert "upload limit" in messages.error_text(BotError(ErrorCode.FILE_TOO_LARGE, reason="audio_too_large"))
    assert "caption image" in messages.error_text(
        BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, reason="caption_unavailable")
    )
    assert "sign-in" in messages.error_text(BotError(ErrorCode.AUTH_REQUIRED, reason="reel_login"))


def test_delivery_plan_details_quotes_links_and_mixed_albums(tmp_path: Path) -> None:
    # Hashtag-only TikTok description collapses away cleanly while stats stay intact.
    tags_only = plan_attribution(
        "https://www.tiktok.com/@u/video/1234567890",
        [1],
        platform=Platform.TIKTOK,
        mode=DeliveryMode.MEDIA,
        has_photo=False,
        original_button_enabled=False,
        post_details=PostDetails(likes=10, description="#fyp #viral"),
        post_view=PostView.DETAIL,
    )
    assert tags_only.quote is None
    assert tags_only.captions[0] is not None and "#fyp" not in tags_only.captions[0]

    # Detailed TikTok video with emoji caption -> stats line, expandable quote UTF-16 span, clean URL at bottom.
    details = PostDetails(comments=12, shares=34, likes=1_500, views=2_300_000, description="🔥 Fire clip #fyp")
    attr = plan_attribution(
        "https://www.tiktok.com/@u/video/1234567890",
        [1],
        platform=Platform.TIKTOK,
        mode=DeliveryMode.MEDIA,
        has_photo=False,
        original_button_enabled=False,
        post_details=details,
        post_view=PostView.DETAIL,
    )
    caption = attr.captions[0]
    assert caption is not None
    assert "💬 12  🔁 34  ❤️ 1.5k  👁️ 2.3M" in caption
    assert "🔥 Fire clip" in caption
    assert "#fyp" not in caption
    assert caption.endswith("\nhttps://www.tiktok.com/@u/video/1234567890")
    assert attr.quote is not None
    assert attr.caption_link is None
    assert attr.overflow_quote is None

    # Tight Detailed TikTok caption where full URL doesn't fit -> switches to "TikTok" text_link entity.
    tight_desc = "x" * 990
    tight = plan_attribution(
        "https://www.tiktok.com/@user/video/1234567890123456789",
        [1],
        platform=Platform.TIKTOK,
        mode=DeliveryMode.MEDIA,
        has_photo=False,
        original_button_enabled=False,
        post_details=PostDetails(likes=10, description=tight_desc),
        post_view=PostView.DETAIL,
    )
    assert tight.caption_link is not None
    assert tight.caption_link.label == "TikTok"
    assert tight.caption_link.offset is not None
    assert tight.captions[0] is not None
    assert tight.caption_link.offset == utf16_length(tight.captions[0][: tight.captions[0].rfind("TikTok")])

    # Maxed-out Detailed TikTok caption where even "\nTikTok" doesn't fit -> falls back to Open TikTok button (offset=None).
    maxed = plan_attribution(
        "https://www.tiktok.com/@user/video/1234567890123456789",
        [1],
        platform=Platform.TIKTOK,
        mode=DeliveryMode.MEDIA,
        has_photo=False,
        original_button_enabled=False,
        post_details=PostDetails(description="z" * 1022),
        post_view=PostView.DETAIL,
    )
    assert maxed.caption_link is not None
    assert maxed.caption_link.label == "TikTok"
    assert maxed.caption_link.offset is None

    # Simple view on single Instagram video -> clean source URL only (no stats/description).
    simple = plan_attribution(
        "https://www.instagram.com/reel/abc/?igsh=xyz",
        [1],
        platform=Platform.INSTAGRAM,
        mode=DeliveryMode.MEDIA,
        has_photo=False,
        original_button_enabled=False,
        post_details=details,
        post_view=PostView.SIMPLE,
    )
    assert simple.captions == ("https://www.instagram.com/reel/abc/",)
    assert simple.quote is None
    assert simple.caption_link is None

    # Overflow caption (> 1024 UTF-16 units) moves creator text into overflow_quote.
    huge = PostDetails(likes=99, description="A" * 1200)
    ov = plan_attribution(
        "https://www.instagram.com/p/abc/",
        [1],
        platform=Platform.INSTAGRAM,
        mode=DeliveryMode.MEDIA,
        has_photo=True,
        original_button_enabled=False,
        post_details=huge,
        post_view=PostView.DETAIL,
    )
    assert ov.overflow_quote == "A" * 1200
    assert ov.quote is None
    assert ov.captions[0] is not None and utf16_length(ov.captions[0]) <= 1024

    # Mixed inline photo + video album stays in ONE step in Media mode.
    p1 = tmp_path / "1.jpg"
    v1 = tmp_path / "2.mp4"
    p1.write_bytes(b"img")
    v1.write_bytes(b"vid")
    assets = [
        MediaAsset(
            position=0,
            source_item_id="1",
            kind=ItemKind.PHOTO,
            mime_type="image/jpeg",
            local_path=p1,
            size_bytes=3,
            sha256="0" * 64,
            width=800,
            height=600,
        ),
        MediaAsset(
            position=1,
            source_item_id="2",
            kind=ItemKind.VIDEO,
            mime_type="video/mp4",
            local_path=v1,
            size_bytes=3,
            sha256="1" * 64,
            container="mp4",
            video_codec="h264",
            audio_codec="aac",
            pix_fmt="yuv420p",
            width=720,
            height=1280,
            duration_seconds=5.0,
        ),
    ]
    plan = plan_delivery(
        assets,
        mode=DeliveryMode.MEDIA,
        caps=Caps(file_bytes=49_000_000, photo_bytes=9_500_000),
        url="https://www.instagram.com/p/mix/",
        platform=Platform.INSTAGRAM,
        original_button_enabled=False,
        expected_count=2,
        post_view=PostView.SIMPLE,
    )
    assert len(plan.steps) == 1
    assert [i.send_as for i in plan.steps[0].items] == [SendAs.PHOTO, SendAs.VIDEO]


# ------------------------------------------------------------------ 3. Handlers, Hierarchical Settings, /audio, Admin
class _DummyMessage:
    def __init__(self, *, user_id: int = 42, message_id: int = 10, text: str = "") -> None:
        self.chat = SimpleNamespace(id=user_id, type="private")
        self.from_user = SimpleNamespace(id=user_id, is_bot=False, username="tester")
        self.message_id = message_id
        self.text = text
        self.caption = None
        self.entities = None
        self.caption_entities = None
        self.answers: list[tuple[str, Any]] = []
        self.edits: list[tuple[str, Any]] = []

    async def answer(self, text: str, reply_markup: Any = None, **kwargs: Any) -> Any:
        self.answers.append((text, reply_markup))
        return SimpleNamespace(message_id=self.message_id + 1)

    async def reply(self, text: str, reply_markup: Any = None, **kwargs: Any) -> Any:
        self.answers.append((text, reply_markup))
        return SimpleNamespace(message_id=self.message_id + 2)

    async def edit_text(self, text: str, reply_markup: Any = None, **kwargs: Any) -> Any:
        self.edits.append((text, reply_markup))
        return self


class _DummyCallback:
    def __init__(self, *, user_id: int, data: str, message: Any, cq_id: str = "cq1") -> None:
        self.id = cq_id
        self.data = data
        self.from_user = SimpleNamespace(id=user_id, is_bot=False)
        self.message = message
        self.answered: list[tuple[str | None, bool]] = []

    async def answer(self, text: str | None = None, show_alert: bool = False, **kwargs: Any) -> None:
        self.answered.append((text, show_alert))


async def test_handlers_settings_hierarchy_audio_queueing_and_admin() -> None:
    db = MemoryDatabase()
    settings = Settings(_env_file=None, admin_user_ids="100")
    bot = FakeBot()
    notifier = TelegramNotifier(bot, db)  # type: ignore[arg-type]
    queue = JobQueue(db, max_queue_size=40, max_active_per_user=1, max_concurrent=1)  # type: ignore[arg-type]
    ctx = AppContext(settings=settings, db=db, queue=queue, notifier=notifier)  # type: ignore[arg-type]

    # /start & /help send exact plain text.
    m = _DummyMessage(user_id=500)
    await handlers.cmd_start(m, lang="en")  # type: ignore[arg-type]
    assert m.answers[-1][0] == messages.START_TEXT
    await handlers.cmd_help(m)  # type: ignore[arg-type]
    assert m.answers[-1][0] == messages.HELP_TEXT

    # Hierarchical /settings -> section:view -> view:simple -> section:photo -> photo:source -> menu.
    await handlers.cmd_settings(m, ctx, owner_id=500)  # type: ignore[arg-type]
    assert m.answers[-1][0] == messages.SETTINGS_TEXT
    root_kb = m.answers[-1][1]
    assert len(root_kb.inline_keyboard) == 4

    cq_sec = _DummyCallback(user_id=500, data="set:section:view", message=m)
    await callbacks.on_settings(cq_sec, ctx, owner_id=500)  # type: ignore[arg-type]
    assert m.edits[-1][0] == messages.SETTINGS_SECTION_TEXT["view"]

    cq_simple = _DummyCallback(user_id=500, data="set:view:simple", message=m)
    await callbacks.on_settings(cq_simple, ctx, owner_id=500)  # type: ignore[arg-type]
    assert await db.get_post_view(500) is PostView.SIMPLE
    assert cq_simple.answered[-1][0] == messages.SETTINGS_SAVED
    assert m.edits[-1][0] == messages.SETTINGS_TEXT  # returns to main menu showing updated choice

    cq_photo = _DummyCallback(user_id=500, data="set:photo:source", message=m)
    await callbacks.on_settings(cq_photo, ctx, owner_id=500)  # type: ignore[arg-type]
    assert await db.inline_photos_enabled(500) is False

    # /audio usage error vs valid video link submission.
    bad_audio = _DummyMessage(user_id=500, message_id=20, text="/audio")
    await handlers.cmd_audio(bad_audio, ctx, owner_id=500)  # type: ignore[arg-type]
    assert bad_audio.answers[-1][0] == messages.AUDIO_USAGE

    good_audio = _DummyMessage(user_id=500, message_id=21, text="/audio https://www.tiktok.com/@u/video/7123456789")
    await handlers.cmd_audio(good_audio, ctx, owner_id=500)  # type: ignore[arg-type]
    assert queue.waiting_count == 1
    assert bot.sent_messages[-1]["text"] == messages.FETCHING_AUDIO
    first_job = next(iter(db.jobs.values()))
    assert first_job.audio_only is True
    assert first_job.delivery_mode is DeliveryMode.ORIGINAL
    assert first_job.inline_photos is False

    # Sending a second link while the first is still queued queues cleanly with LINK_QUEUED!
    second = _DummyMessage(user_id=500, message_id=22, text="https://www.instagram.com/reel/C1234567890/")
    await handlers.on_text(second, ctx, owner_id=500)  # type: ignore[arg-type]
    assert queue.waiting_count == 2
    assert bot.sent_messages[-1]["text"] == messages.LINK_QUEUED

    # Batch > 20 links rejected with BATCH_TOO_LARGE.
    too_many = _DummyMessage(
        user_id=500,
        message_id=23,
        text="\n".join(f"https://x.com/u/status/{1000 + i}" for i in range(MAX_BATCH_LINKS + 1)),
    )
    await handlers.on_text(too_many, ctx, owner_id=500)  # type: ignore[arg-type]
    assert too_many.answers[-1][0] == messages.BATCH_TOO_LARGE

    # Admin /ban, /stats, and AuthMiddleware ban enforcement.
    non_admin = _DummyMessage(user_id=500)
    await handlers.cmd_stats(non_admin, ctx, is_admin=False)  # type: ignore[arg-type]
    assert non_admin.answers == []

    admin_msg = _DummyMessage(user_id=100)
    await handlers.cmd_ban(admin_msg, CommandObject(prefix="/", command="ban", args="500"), ctx, is_admin=True)  # type: ignore[arg-type]
    assert await db.is_user_banned(500) is True
    await handlers.cmd_ban(admin_msg, CommandObject(prefix="/", command="ban", args="bad"), ctx, is_admin=True)  # type: ignore[arg-type]
    assert admin_msg.answers[-1][0] == "Usage: /ban <user_id>"
    await handlers.cmd_stats(admin_msg, ctx, is_admin=True)  # type: ignore[arg-type]
    assert admin_msg.answers[-1][0].startswith("Bot stats\n")

    mw = auth.AuthMiddleware([], admin_user_ids=[100], public_access=True, db=db)  # type: ignore[arg-type]
    called: list[int] = []

    async def nxt(event: Any, data: dict[str, Any]) -> str:
        called.append(data["owner_id"])
        return "ok"

    assert await mw(nxt, SimpleNamespace(message=_DummyMessage(user_id=500), callback_query=None), {}) is None  # type: ignore[arg-type]
    assert await mw(nxt, SimpleNamespace(message=_DummyMessage(user_id=100), callback_query=None), {}) == "ok"  # type: ignore[arg-type]
    assert called == [100]


async def test_caption_callback_and_expand_collapse_callback() -> None:
    db = MemoryDatabase()
    settings = Settings(_env_file=None)
    bot = FakeBot()
    notifier = TelegramNotifier(bot, db)  # type: ignore[arg-type]
    queue = JobQueue(db, max_queue_size=10, max_active_per_user=1, max_concurrent=1)  # type: ignore[arg-type]
    ctx = AppContext(settings=settings, db=db, queue=queue, notifier=notifier)  # type: ignore[arg-type]

    # Seed a completed X job with 1 delivered item.
    x_job = db.new_job_record(
        job_id="a" * 32,
        owner_id=42,
        chat_id=42,
        origin_message_id=7,
        original_url="https://x.com/user/status/1234567890",
        platform=Platform.X,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
    )
    assert await db.reserve_job(x_job, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    await db.transition(x_job.id, JobState.RUNNING)
    await db.transition(x_job.id, JobState.PREPARING, expected_count=1)
    await db.transition(x_job.id, JobState.UPLOADING)
    await db.record_delivery(x_job.id, 0, [0], "sent", [501])
    await db.transition(x_job.id, JobState.COMPLETED)

    cq = _DummyCallback(
        user_id=42, data=keyboards.CAPTION_PREFIX + x_job.id, message=_DummyMessage(user_id=42), cq_id="cap-1"
    )
    await callbacks.on_caption(cq, ctx, owner_id=42)  # type: ignore[arg-type]
    assert cq.answered[-1] == (messages.FETCHING_CAPTION, False)
    assert queue.waiting_count == 1
    cap_handle = queue.active_for(42)
    assert cap_handle is not None and cap_handle.job.caption_only is True

    # Test expand-caption / collapse-caption callback against stored CaptionExpansion.
    tt_job = db.new_job_record(
        job_id="b" * 32,
        owner_id=42,
        chat_id=42,
        origin_message_id=8,
        original_url="https://www.tiktok.com/@u/video/9876543210",
        platform=Platform.TIKTOK,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
    )
    assert await db.reserve_job(tt_job, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    db.caption_expansions[(tt_job.id, 888)] = (
        CaptionExpansion(
            preview="short...", full="full caption text", on_media=True, source_button_url=tt_job.original_url
        ),
        False,
    )
    msg_mock = SimpleNamespace(
        chat=SimpleNamespace(id=42),
        message_id=888,
        edit_caption=AsyncMock(),
        edit_text=AsyncMock(),
    )
    # Build a real Message subclass check bypass using MagicMock/spec=Message or actual Message?
    # Use unittest.mock.MagicMock(spec=Message) so isinstance(..., Message) is True!
    from unittest.mock import MagicMock

    tg_msg = MagicMock(spec=Message)
    tg_msg.chat = SimpleNamespace(id=42)
    tg_msg.message_id = 888
    tg_msg.edit_caption = AsyncMock()
    cq_exp = _DummyCallback(user_id=42, data=keyboards.EXPAND_CAPTION_PREFIX + tt_job.id, message=tg_msg)
    await callbacks.on_caption_view(cq_exp, ctx, owner_id=42)  # type: ignore[arg-type]
    tg_msg.edit_caption.assert_awaited_once()
    assert tg_msg.edit_caption.call_args.kwargs["caption"] == "full caption text"
    del msg_mock


# ------------------------------------------------------------------ 4. Fast Extractors (TikTok + Instagram Polaris/DASH)
def test_fast_tiktok_and_instagram_parsers() -> None:
    # TikTok video rehydration with statsV2, desc, bitrateInfo, and downloadAddr.
    tt_payload = {
        "__DEFAULT_SCOPE__": {
            "webapp.video-detail": {
                "statusCode": 0,
                "itemInfo": {
                    "itemStruct": {
                        "id": "7123456789012345678",
                        "desc": "Sunset walk #fyp",
                        "statsV2": {
                            "commentCount": "14",
                            "shareCount": "22",
                            "diggCount": "1200",
                            "playCount": "55000",
                        },
                        "video": {
                            "width": 720,
                            "height": 1280,
                            "duration": 15,
                            "downloadAddr": "https://v16.tiktokcdn.com/download.mp4",
                            "bitrateInfo": [
                                {
                                    "GearName": "normal_720_0",
                                    "CodecType": "h264",
                                    "Bitrate": 1_500_000,
                                    "PlayAddr": {
                                        "Width": 720,
                                        "Height": 1280,
                                        "DataSize": 2_000_000,
                                        "UrlList": ["https://v16.tiktokcdn.com/play.mp4"],
                                    },
                                }
                            ],
                        },
                    }
                },
            }
        }
    }
    res = parse_tiktok_rehydration(tt_payload, "7123456789012345678", cookie_header="ttwid=abc")
    assert res is not None and not res.is_photo
    assert res.download_source is not None and res.download_source.url == "https://v16.tiktokcdn.com/download.mp4"
    assert res.stats is not None
    assert res.stats.likes == 1200 and res.stats.views == 55000 and res.stats.description == "Sunset walk #fyp"

    # TikTok statusCode 10204 -> ACCESS_RESTRICTED/tiktok_post_unavailable.
    with pytest.raises(BotError) as exc_info:
        parse_tiktok_rehydration(
            {"__DEFAULT_SCOPE__": {"webapp.video-detail": {"statusCode": 10204}}}, "7123456789012345678"
        )
    assert exc_info.value.code is ErrorCode.ACCESS_RESTRICTED
    assert exc_info.value.reason == "tiktok_post_unavailable"

    # TikTok long videos come as DASH: those renditions hold the picture only and the sound is listed
    # separately. The pick must merge the two - never send the silent rendition on its own.
    from copy import deepcopy

    from app.media.quality import exact_choice_bytes, select_format

    long_payload = deepcopy(tt_payload)
    long_video = long_payload["__DEFAULT_SCOPE__"]["webapp.video-detail"]["itemInfo"]["itemStruct"]["video"]
    long_video["bitrateInfo"] = [
        {
            "GearName": "adapt_lowest_1080_1",
            "CodecType": "h265_hvc1",
            "Format": "dash",
            "Bitrate": 1_571_350,
            "PlayAddr": {
                "Width": 1080,
                "Height": 1920,
                "DataSize": "18485775",
                "UrlList": ["https://v16.tiktokcdn.com/v1080.mp4"],
            },
        },
        {
            "GearName": "normal_540_0",
            "CodecType": "h264",
            "Format": "mp4",
            "Bitrate": 1_176_307,
            "PlayAddr": {
                "Width": 576,
                "Height": 1024,
                "DataSize": "27833044",
                "UrlList": ["https://v16.tiktokcdn.com/v540.mp4"],
            },
        },
    ]
    long_video["bitrateAudioInfo"] = [
        {
            "Bitrate": 33_044,
            "AudioDataSize": "779001",
            "AudioQualityString": "adapt",
            "UrlList": {
                "MainUrl": "https://v16.tiktokcdn.com/a33.m4a",
                "BackupUrl": "https://v19.tiktokcdn.com/a33.m4a",
            },
        },
        {
            "Bitrate": 64_892,
            "AudioDataSize": "1536900",
            "AudioQualityString": "adapt_lower",
            "UrlList": {"MainUrl": "https://v16.tiktokcdn.com/a64.m4a"},
        },
    ]
    long_res = parse_tiktok_rehydration(long_payload, "7123456789012345678")
    assert long_res is not None
    tracks = {f.format_id: f for f in long_res.formats}
    assert tracks["adapt_lowest_1080_1-0"].has_audio is False and tracks["normal_540_0-0"].has_audio is True
    pick = select_format(long_res.formats)
    assert pick.merge and pick.video is not None and pick.audio is not None
    assert (pick.video.format_id, pick.audio.format_id) == ("adapt_lowest_1080_1-0", "audio_adapt_lower")
    assert exact_choice_bytes(pick) == 18_485_775 + 1_536_900
    sound = long_res.sources["audio_adapt_lower"]
    assert (sound.url, sound.ext) == ("https://v16.tiktokcdn.com/a64.m4a", "m4a")
    # No audio track listed: the silent renditions are left out, so the pick is one that has sound.
    del long_video["bitrateAudioInfo"]
    muxed_only = parse_tiktok_rehydration(long_payload, "7123456789012345678")
    assert muxed_only is not None and [f.format_id for f in muxed_only.formats] == ["normal_540_0-0"]
    assert select_format(muxed_only.formats).merge is False

    # Instagram HTML with xig_polaris_media mixed carousel + DASH XML.
    dash_xml = (
        '<MPD mediaPresentationDuration="PT12.5S">'
        "<Period>"
        '<AdaptationSet contentType="video">'
        '<Representation id="v1" mimeType="video/mp4" codecs="avc1.64001f" width="720" height="1280" bandwidth="1800000">'
        "<BaseURL>https://scontent.cdninstagram.com/v.mp4</BaseURL>"
        "</Representation>"
        "</AdaptationSet>"
        '<AdaptationSet contentType="audio">'
        '<Representation id="a1" mimeType="audio/mp4" codecs="mp4a.40.2" bandwidth="128000">'
        "<BaseURL>https://scontent.cdninstagram.com/a.m4a</BaseURL>"
        "</Representation>"
        "</AdaptationSet>"
        "</Period>"
        "</MPD>"
    )
    polaris_doc = {
        "require": [
            {
                "xig_polaris_media": {
                    "code": "CAbc12345",
                    "if_not_gated_logged_out": {
                        "code": "CAbc12345",
                        "caption": {"text": "Hello from IG"},
                        "like_count": 432,
                        "comment_count": 19,
                        "carousel_media_count": 2,
                        "carousel_media": [
                            {
                                "pk": "101",
                                "media_type": 1,
                                "original_width": 1080,
                                "original_height": 1350,
                                "image_versions2": {
                                    "candidates": [
                                        {
                                            "url": "https://scontent.cdninstagram.com/p1.jpg",
                                            "width": 1080,
                                            "height": 1350,
                                        }
                                    ]
                                },
                            },
                            {
                                "pk": "102",
                                "media_type": 2,
                                "has_audio": True,
                                "video_dash_manifest": dash_xml,
                                "original_width": 720,
                                "original_height": 1280,
                            },
                        ],
                    },
                }
            }
        ]
    }
    html = f'<html><script type="application/json" data-sjs>{json.dumps(polaris_doc)}</script></html>'
    ig = parse_instagram_html(html, "CAbc12345")
    assert ig is not None and ig.count_verified is True and ig.expected_count == 2
    assert [i.kind for i in ig.items] == [ItemKind.PHOTO, ItemKind.VIDEO]
    assert ig.stats is not None and ig.stats.description == "Hello from IG" and ig.stats.likes == 432
    assert any(f.has_video for f in ig.items[1].formats) and any(f.has_audio for f in ig.items[1].formats)


def _mp4_head(width: int, height: int, fourcc: bytes = b"avc1", *, sideways: bool = False, audio_first: bool = False):
    """The start of a fast-start MP4: `ftyp`, then `moov` whose tracks keep their sample tables at the end."""

    def box(kind: bytes, body: bytes) -> bytes:
        return (8 + len(body)).to_bytes(4, "big") + kind + body

    one, zero, turn = (0x10000).to_bytes(4, "big"), bytes(4), (-0x10000).to_bytes(4, "big", signed=True)
    rotation = zero + one + zero + turn + zero + zero if sideways else one + zero + zero + zero + one + zero
    tkhd = box(b"tkhd", bytes(40) + rotation + zero + zero + (0x40000000).to_bytes(4, "big") + bytes(8))

    def trak(handler: bytes, entry: bytes) -> bytes:
        stbl = box(b"stbl", box(b"stsd", bytes(4) + (1).to_bytes(4, "big") + entry) + box(b"stsz", bytes(4000)))
        hdlr = box(b"hdlr", bytes(8) + handler + bytes(13))
        return box(b"trak", tkhd + box(b"mdia", box(b"mdhd", bytes(24)) + hdlr + box(b"minf", stbl)))

    video = (86).to_bytes(4, "big") + fourcc + bytes(24) + width.to_bytes(2, "big") + height.to_bytes(2, "big")
    tracks = [trak(b"soun", (36).to_bytes(4, "big") + b"mp4a" + bytes(28))] if audio_first else []
    tracks.append(trak(b"vide", video + bytes(50)))
    return box(b"ftyp", b"isom" + bytes(12)) + box(b"moov", box(b"mvhd", bytes(100)) + b"".join(tracks))


async def test_instagram_ready_made_h264_outranks_same_size_vp9(tmp_path: Path) -> None:
    from app.core.contracts import FormatDescriptor
    from app.core.deadline import Deadline
    from app.extractors.base import ExtractionContext
    from app.extractors.fast_api import FastInstagramItem, FastInstagramResult
    from app.extractors.instagram import InstagramAdapter
    from app.extractors.ytdlp_runner import YtFormatSource
    from app.media.probe import mp4_video_track
    from app.media.quality import ranked_choices

    # 1. The size and codec of the video track are read from the first bytes of a fast-start MP4.
    head = _mp4_head(720, 1280)
    assert mp4_video_track(head) == (720, 1280, "avc1")
    assert mp4_video_track(head[:600]) == (720, 1280, "avc1")  # sample tables cut off: still enough
    assert mp4_video_track(_mp4_head(1280, 720, b"hvc1", sideways=True)) == (720, 1280, "hvc1")
    assert mp4_video_track(_mp4_head(1080, 1920, b"vp09", audio_first=True)) == (1080, 1920, "vp09")
    assert mp4_video_track(_mp4_head(1080, 1920, audio_first=True)[:2048]) is None  # video track not reached
    for unreadable in (b"", b"\xff\xd8\xff\xe0" + bytes(64), head[:200], _mp4_head(0, 1280)):
        assert mp4_video_track(unreadable) is None

    # 2. Instagram as it answers today: VP9-only DASH tracks plus one H.264 progressive file of unstated size.
    def dash(fid: str, width: int, height: int, kbps: float) -> FormatDescriptor:
        return FormatDescriptor(
            format_id=fid, has_video=True, has_audio=False, width=width, height=height, tbr=kbps, ext="mp4",
            vcodec="vp09.00.31.08", acodec="none",
        )  # fmt: skip

    audio = FormatDescriptor(
        format_id="dash_a", has_video=False, has_audio=True, vcodec="none", acodec="mp4a.40.5", tbr=68.0, ext="m4a"
    )
    progressive = FormatDescriptor(format_id="prog_101", has_video=True, has_audio=True, ext="mp4")
    sources = {
        fid: YtFormatSource(url=f"https://scontent.cdninstagram.com/{fid}.mp4", protocol="https", ext="mp4")
        for fid in ("v720", "v720low", "v1080", "dash_a", "prog_101")
    }

    def reel(*tracks: FormatDescriptor) -> FastInstagramItem:
        return FastInstagramItem(
            num=1, kind=ItemKind.VIDEO, source_item_id="1", extension="mp4", width=720, height=1280, duration=20.0,
            formats=(*tracks, audio, progressive), sources=sources,
        )  # fmt: skip

    class _Heads:
        def __init__(self, data: bytes, total_bytes: int | None) -> None:
            self.reply, self.urls = (data, total_bytes), []

        async def read_head(self, url: str, deadline: Deadline, **_kwargs: Any):
            self.urls.append(url)
            return self.reply

    class _Fast:
        def __init__(self, item: FastInstagramItem) -> None:
            self.item = item

        async def discover_instagram(self, shortcode: str, deadline: Deadline) -> FastInstagramResult:
            return FastInstagramResult(shortcode=shortcode, items=[self.item], expected_count=1, count_verified=True)

    def adapter(
        item: FastInstagramItem,
        heads: _Heads,
        *,
        prefer_native_h264: bool = False,
        file_cap_bytes: int | None = None,
    ) -> InstagramAdapter:
        ctx = ExtractionContext(
            ytdlp=None,  # type: ignore[arg-type]
            gallerydl=None,  # type: ignore[arg-type]
            downloader=heads,  # type: ignore[arg-type]
            fast_api=_Fast(item),  # type: ignore[arg-type]
            native_hevc=True,
            instagram_prefer_native_h264=prefer_native_h264,
            file_cap_bytes=file_cap_bytes,
        )
        return InstagramAdapter(ctx)

    def request(mode: DeliveryMode, job: int) -> ExtractionRequest:
        return ExtractionRequest(
            job_id=f"00000000-0000-0000-0000-{job:012d}",  # type: ignore[arg-type]
            owner_id=1, chat_id=1, origin_message_id=1, platform=Platform.INSTAGRAM, delivery_mode=mode,
            original_url="https://www.instagram.com/reel/CAbc12345/", post_hint="reel",
            extraction_url="https://www.instagram.com/reel/CAbc12345/",
        )  # fmt: skip

    same_size = reel(dash("v720low", 720, 1280, 900.0), dash("v720", 720, 1280, 1400.0))
    taller = reel(dash("v720", 720, 1280, 1400.0), dash("v1080", 1080, 1920, 2400.0))
    cropped = reel(dash("v720", 1276, 718, 888.0), dash("v1080", 1916, 1078, 1193.0))
    rich = 2_100 * 1000 // 8 * 20  # a 20 s file at 2100 kbps: more bits than the 1400 kbps VP9 track
    close = 1_200 * 1000 // 8 * 20  # 1200 kbps: 86% of the 1400 kbps VP9 track (beats a CRF 25 re-encode)
    starved = 1_000 * 1000 // 8 * 20  # 1000 kbps: 71% of the 1400 kbps VP9 track (below the 80% floor)

    # Default Media mode (instagram_prefer_native_h264=False): keeps 1080p resolution first, while allowing
    # same-resolution ready-made H.264 (>=80% of VP9 bitrate) to skip merge/re-encode and enable direct URL.
    for idx, size_bytes in ((1, rich), (2, close)):
        heads = _Heads(head, size_bytes)
        media = adapter(same_size, heads)
        manifest = await media.discover(request(DeliveryMode.MEDIA, idx), tmp_path, Deadline(5))
        found = media.cache.peek(request(DeliveryMode.MEDIA, idx).job_id)
        assert found is not None and heads.urls == [sources["prog_101"].url]
        assert found.direct_telegram_ok is True and found.urls[0] == (sources["prog_101"].url, "mp4")
        assert (manifest.items[0].width, manifest.items[0].height) == (720, 1280)
        best = ranked_choices(manifest.items[0].candidate_formats)[0]
        assert best.merge is False and best.video is not None and best.video.format_id == "prog_101"
        assert best.video.vcodec == "avc1" and best.video.filesize == size_bytes

    # Default Media mode keeps 1080p VP9 above 720p H.264, placing ready-made H.264 as the first fallback below it.
    order = ranked_choices(await adapter(taller, _Heads(head, rich))._size_progressive(taller, Deadline(5)))
    assert [(c.video.format_id, c.merge) for c in order[:3]] == [  # type: ignore[union-attr]
        ("v1080", True),
        ("prog_101", False),
        ("v720", True),
    ]

    # Starved (<80% bitrate), unreadable head, unknown codec, or missing size keeps VP9 in default mode.
    for reply in ((head, starved), (head, None), (_mp4_head(720, 1280, b"xvid"), rich), (b"junk", rich)):
        heads = _Heads(*reply)
        formats = await adapter(same_size, heads)._size_progressive(same_size, Deadline(5))
        assert formats == list(same_size.formats) and len(heads.urls) == 1
    heads.reply = None  # type: ignore[assignment]
    assert await adapter(same_size, heads)._size_progressive(same_size, Deadline(5)) == list(same_size.formats)

    # Opt-in speed mode (instagram_prefer_native_h264=True): 720p-class H.264 wins over 1080p VP9 in Media mode.
    for idx, (item, head_bytes, size_bytes, expected_dims) in enumerate(
        (
            (taller, head, starved, (720, 1280)),
            (cropped, _mp4_head(1276, 718), rich, (1276, 718)),  # slight non-16:9 crop of 720p
        ),
        start=10,
    ):
        heads = _Heads(head_bytes, size_bytes)
        media = adapter(item, heads, prefer_native_h264=True)
        manifest = await media.discover(request(DeliveryMode.MEDIA, idx), tmp_path, Deadline(5))
        found = media.cache.peek(request(DeliveryMode.MEDIA, idx).job_id)
        assert found is not None and found.direct_telegram_ok is True
        assert (manifest.items[0].width, manifest.items[0].height) == expected_dims
        order = ranked_choices(manifest.items[0].candidate_formats)
        assert order[0].merge is False and order[0].video is not None and order[0].video.format_id == "prog_101"
        assert any(c.video is not None and c.video.format_id == "v720" for c in order[1:])

    # Even in opt-in speed mode, sub-720p or oversized (> file_cap_bytes) progressive files do not drop 1080p.
    small_head = _mp4_head(480, 854)
    order = ranked_choices(
        await adapter(taller, _Heads(small_head, rich), prefer_native_h264=True)._size_progressive(taller, Deadline(5))
    )
    assert order[0].video is not None and order[0].video.format_id == "v1080"
    capped = adapter(taller, _Heads(head, rich), prefer_native_h264=True, file_cap_bytes=rich - 1)
    order = ranked_choices(await capped._size_progressive(taller, Deadline(5)))
    assert order[0].video is not None and order[0].video.format_id == "v1080"

    # Original mode has no re-encode to avoid: no extra request, the VP9 source tracks stay the pick.
    heads = _Heads(head, rich)
    original = adapter(taller, heads, prefer_native_h264=True)
    manifest = await original.discover(request(DeliveryMode.ORIGINAL, 20), tmp_path, Deadline(5))
    assert heads.urls == [] and ranked_choices(manifest.items[0].candidate_formats)[0].video.format_id == "v1080"  # type: ignore[union-attr]

    # A pick that already plays natively is left alone without any request.
    h264 = dash("v720", 720, 1280, 1400.0).model_copy(update={"vcodec": "avc1.64001f"})
    heads = _Heads(head, rich)
    native = reel(h264)
    assert await adapter(native, heads)._size_progressive(native, Deadline(5)) == list(native.formats)
    assert heads.urls == []

    # VP9 transcode VBV guard caps low-bitrate clips so fallback re-encodes cannot bloat 3-4x.
    from app.media.prepare import _transcode_encode_args

    vp9_args = _transcode_encode_args(
        video_codec="vp9",
        audio_codec="aac",
        duration_seconds=13.6,
        max_file_bytes=49_000_000,
        source_video_bytes=2_023_197,
        width=1916,
        height=1078,
    )
    maxrate = vp9_args[vp9_args.index("-maxrate") + 1]
    assert maxrate == "2618k"
    assert Settings(_env_file=None).instagram_prefer_native_h264 is False
    assert Settings(_env_file=None, instagram_prefer_native_h264=True).instagram_prefer_native_h264 is True


async def test_tiktok_alternate_audio_is_judged_by_its_header_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from uuid import uuid4

    from app.core.contracts import FormatDescriptor, Processing
    from app.core.deadline import Deadline
    from app.extractors import tiktok as tiktok_module
    from app.extractors.base import Discovered, ExtractionContext
    from app.extractors.tiktok import TikTokAdapter
    from app.extractors.ytdlp_runner import YtFormatSource
    from app.media.probe import AudioProbeInfo, ProbeInfo
    from app.media.tiktok_audio import audio_cannot_be_better

    def audio(kbps: int, codec: str = "aac") -> AudioProbeInfo:
        return AudioProbeInfo(
            "mov,mp4", codec, 20.0, bit_rate=kbps * 1000, sample_rate=44100, channels=2, start_seconds=0.0
        )

    # 1. Codec and bitrate are stated in the MP4 header, so they can rule an alternate out before it is fetched.
    assert audio_cannot_be_better(audio(32), audio(64)) and audio_cannot_be_better(audio(70), audio(64))
    assert audio_cannot_be_better(audio(128, "opus"), audio(64)) and audio_cannot_be_better(audio(0), audio(64))
    assert not audio_cannot_be_better(audio(71), audio(64)) and not audio_cannot_be_better(audio(128), audio(97))

    play, download = "https://v16.tiktokcdn.com/play.mp4", "https://v16.tiktokcdn.com/download.mp4"
    post = "7123456789012345678"
    stream = FormatDescriptor(
        format_id="normal_720_0-0", has_video=True, has_audio=True, width=720, height=1280, vcodec="h264",
        acodec="aac", ext="mp4",
    )  # fmt: skip
    chosen = ProbeInfo(
        kind=ItemKind.VIDEO, container="mp4", mime_type="video/mp4", size_bytes=64, width=720, height=1280,
        duration_seconds=20.0, video_codec="h264", audio_codec="aac", pix_fmt="yuv420p", has_audio=True, sha256=None,
    )  # fmt: skip

    class _Cdn:
        def __init__(self, head: tuple[bytes, int] | None) -> None:
            self.head, self.heads, self.files, self.caps = head, [], [], []

        async def read_head(self, url: str, deadline: Deadline, **_kwargs: Any):
            self.heads.append(url)
            return self.head

        async def download_many(self, targets: Any, workspace: Path, deadline: Deadline, *, max_file_bytes=None):
            for target in targets:
                self.files.append(target.url)
                self.caps.append(max_file_bytes)
                target.dest.write_bytes(bytes(64))
            return {target.key: target.dest for target in targets}

    async def fetch(
        header: AudioProbeInfo | BotError | None,
        *,
        upgrade: bool = False,
        alternate_url: str = download,
        max_temp: int | None = None,
    ):
        """One video through the adapter; `header` is what the alternate's first bytes say about its audio."""
        workspace = tmp_path / uuid4().hex
        workspace.mkdir()
        cdn = _Cdn(None if header is None else (b"mp4 header", 1_000_000))
        merged: list[str] = []

        async def probe_chosen(path: Path, **_kwargs: Any):
            return chosen, audio(64)

        async def probe_head(path: Path, **_kwargs: Any):
            assert path.name == "tiktok-audio-alternate-head.mp4"
            assert await asyncio.to_thread(path.read_bytes) == b"mp4 header"
            if isinstance(header, BotError):
                raise header
            return header

        async def merge(
            original: Path, alternate: Path, dest: Path, original_audio: AudioProbeInfo, *_a: Any, **_k: Any
        ):
            merged.append(alternate.name)
            if upgrade:
                await asyncio.to_thread(dest.write_bytes, bytes(80))
            return (dest, chosen) if upgrade else None

        monkeypatch.setattr(tiktok_module, "probe_video_and_audio", probe_chosen)
        monkeypatch.setattr(tiktok_module, "probe_audio_file", probe_head)
        monkeypatch.setattr(tiktok_module, "copy_better_tiktok_audio_with_probe", merge)
        ctx = ExtractionContext(
            ytdlp=None, gallerydl=None, downloader=cdn, runner=object(), native_hevc=True, max_temp_bytes=max_temp,
        )  # type: ignore[arg-type]  # fmt: skip
        manifest = PostManifest(
            platform=Platform.TIKTOK, post_id=post, post_type=PostType.VIDEO, access=Access.PERMITTED_PUBLIC,
            expected_count=1, count_verified=True,
            items=[
                ItemDescriptor(
                    source_item_id=post, position=0, kind=ItemKind.VIDEO, width=720, height=1280,
                    candidate_formats=[stream],
                )
            ],
        )  # fmt: skip
        found = Discovered(
            manifest, "fast_tiktok", nums={0: 1}, yt_duration=20.0, hint="video",
            yt_sources={stream.format_id: YtFormatSource(url=play, protocol="https", ext="mp4")},
            tiktok_download_source=YtFormatSource(url=alternate_url, protocol="https", ext="mp4"),
        )  # fmt: skip
        request = ExtractionRequest(
            job_id=uuid4(), owner_id=1, chat_id=1, origin_message_id=1, platform=Platform.TIKTOK, post_hint="video",
            original_url=f"https://www.tiktok.com/@u/video/{post}",
            extraction_url=f"https://www.tiktok.com/@u/video/{post}",
        )  # fmt: skip
        outcome = await TikTokAdapter(ctx)._fetch_ytdlp(request, found, workspace, Deadline(30))
        return outcome.items[0], cdn, merged, sorted(p.name for p in workspace.iterdir())

    # 2. The usual case: the alternate's audio is worse. Only its first bytes are read; the file is never fetched.
    item, cdn, merged, left = await fetch(audio(32))
    assert (cdn.heads, cdn.files, merged) == ([download], [play], [])
    assert item.processing is Processing.UNCHANGED and left == ["yt_1_direct.mp4"]

    # 3. Clearly better audio: the whole file is fetched right away (alongside the chosen stream) and merged in.
    item, cdn, merged, left = await fetch(audio(128), upgrade=True)
    assert (cdn.files, cdn.caps[1], merged) == ([play, download], 32_000_000, ["tiktok-audio-alternate.mp4"])
    assert item.processing is Processing.MERGED and item.path.name == "tiktok-better-audio.mp4"
    assert left == ["tiktok-better-audio.mp4"]

    # 4. Possibly better: it is fetched once the chosen stream's own audio is known, and the full check decides.
    item, cdn, merged, left = await fetch(audio(80))
    assert (cdn.files, merged, item.processing) == (
        [play, download],
        ["tiktok-audio-alternate.mp4"],
        Processing.UNCHANGED,
    )
    assert left == ["yt_1_direct.mp4"]

    # 5. A header that cannot be read from the first bytes changes nothing: the whole file is judged as before.
    item, cdn, merged, _left = await fetch(BotError(ErrorCode.MEDIA_INVALID, "moov atom not found"))
    assert (cdn.files, merged) == ([play, download], ["tiktok-audio-alternate.mp4"])

    # 6. An alternate that cannot be fetched is not tried again, and one that IS the chosen stream is not looked at.
    _item, cdn, merged, _left = await fetch(None)
    assert (cdn.heads, cdn.files, merged) == ([download], [play], [])
    _item, cdn, merged, _left = await fetch(audio(128), alternate_url=play)
    assert (cdn.heads, cdn.files, merged) == ([], [play], [])

    # 7. A small workspace budget still gets the upgrade, but only after the chosen stream, within what is left.
    _item, cdn, merged, _left = await fetch(audio(128), upgrade=True, max_temp=20_000_000)
    assert cdn.files == [play, download] and cdn.caps[1] == 20_000_000 - 64 - 64 and merged


# ------------------------------------------------------------------ 5. Rate Limiter & Fair Multi-Owner JobQueue
def test_rate_limiter_minute_day_and_lru() -> None:
    now = [1000.0]
    rl = RateLimiter(per_minute=2, per_day=3, max_tracked_users=2, clock=lambda: now[0])

    assert rl.check(1) == (True, 0)
    assert rl.check(1) == (True, 0)
    ok, retry = rl.check(1)
    assert ok is False and retry > 0

    now[0] += 61.0
    assert rl.check(1) == (True, 0)
    ok_day, retry_day = rl.check(1)
    assert ok_day is False and retry_day > 3600

    rl.check(2)
    rl.check(3)
    assert rl.tracked_users == 2


async def test_job_queue_fair_scheduling_and_batch_cancel() -> None:
    db = MemoryDatabase()
    q = JobQueue(db, max_queue_size=20, max_active_per_user=1, max_concurrent=2)  # type: ignore[arg-type]
    v = validate_url("https://www.instagram.com/reel/C1234567890/")

    def make_handle(job_hex: str, owner_id: int, msg_id: int, req_key: str = "", batch: BatchPosition | None = None):
        job = db.new_job_record(
            job_id=job_hex,
            owner_id=owner_id,
            chat_id=owner_id,
            origin_message_id=msg_id,
            original_url=v.original_url,
            platform=v.platform,
            delivery_mode=DeliveryMode.MEDIA,
            ttl_hours=24,
            request_key=req_key,
        )
        req = ExtractionRequest(
            job_id=f"{job_hex[:8]}-{job_hex[8:12]}-{job_hex[12:16]}-{job_hex[16:20]}-{job_hex[20:]}",  # type: ignore[arg-type]
            owner_id=owner_id,
            chat_id=owner_id,
            origin_message_id=msg_id,
            original_url=v.original_url,
            extraction_url=v.extraction_url,
            platform=v.platform,
            delivery_mode=DeliveryMode.MEDIA,
        )
        return JobHandle(job=job, request=req, validated=v, batch=batch)

    # Owner 1 submits a 2-link batch; Owner 2 submits 1 link.
    b1 = make_handle("1" * 32, 1, 10, "batch:1", BatchPosition(1, 2))
    b2 = make_handle("2" * 32, 1, 10, "batch:2", BatchPosition(2, 2))
    assert (await q.submit_batch([b1, b2])).status is SubmitStatus.ACCEPTED

    other = make_handle("3" * 32, 2, 20)
    assert (await q.submit(other.job, other.request, v)).status is SubmitStatus.ACCEPTED

    # First dequeue gives Owner 1's b1; second dequeue skips Owner 1's b2 and serves Owner 2 immediately!
    got1 = await asyncio.wait_for(q.next_job(), timeout=1.0)
    got2 = await asyncio.wait_for(q.next_job(), timeout=1.0)
    assert got1.job.id == b1.job.id
    assert got2.job.id == other.job.id

    # Cancelling Owner 1 cancels b1 (starting) + b2 (queued).
    res = await q.cancel_for_owner(1)
    assert res.kind is CancelKind.QUEUED
    assert res.queued_cancelled == 2
    q.finish(got1)
    q.finish(got2)
    assert q.waiting_count == 0 and q.running_count == 0


# ------------------------------------------------------------------ 6. End-to-End Pipelines (Video + Cache, /audio, X Caption)
async def test_end_to_end_video_details_cache_audio_and_x_caption(tmp_path: Path) -> None:
    db = MemoryDatabase()
    settings = Settings(
        _env_file=None,
        work_dir=tmp_path / "jobs",
        data_dir=tmp_path / "data",
        media_cache_ttl_seconds=3600,
        x_screenshot_warm=False,
    )
    bot = FakeBot()
    workspaces = WorkspaceManager(settings.work_dir)
    notifier = TelegramNotifier(bot, db)  # type: ignore[arg-type]
    deliverer = TelegramDeliverer(bot, db, settings, workspaces)  # type: ignore[arg-type]
    extractor = FakeVideoExtractor(
        post_details=PostDetails(comments=5, likes=120, views=4500, description="Check this out")
    )
    runner = JobRunner(
        settings=settings,
        db=db,  # type: ignore[arg-type]
        extractor=extractor,
        deliverer=deliverer,
        notifier=notifier,
        workspaces=workspaces,
    )

    def _req(job_hex: str, v, msg_id: int, mode: DeliveryMode = DeliveryMode.MEDIA) -> ExtractionRequest:
        return ExtractionRequest(
            job_id=f"{job_hex[:8]}-{job_hex[8:12]}-{job_hex[12:16]}-{job_hex[16:20]}-{job_hex[20:]}",  # type: ignore[arg-type]
            owner_id=42,
            chat_id=42,
            origin_message_id=msg_id,
            original_url=v.original_url,
            extraction_url=v.extraction_url,
            platform=v.platform,
            delivery_mode=mode,
            post_hint=v.post_hint,
        )

    # A) Instagram Reel with Detailed view + reply-to-origin + entities + file_id cache hit on 2nd run.
    v_ig = validate_url("https://www.instagram.com/reel/reel_abc123/")
    j1 = db.new_job_record(
        job_id="1" * 32,
        owner_id=42,
        chat_id=42,
        origin_message_id=100,
        original_url=v_ig.original_url,
        platform=v_ig.platform,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
    )
    assert await db.reserve_job(j1, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    await notifier.ack(j1)
    await runner.run(JobHandle(job=j1, request=_req(j1.id, v_ig, 100), validated=v_ig))
    done1 = await db.get_job(j1.id)
    assert done1 is not None and done1.state is JobState.COMPLETED
    assert extractor.calls == 1
    assert bot.sent_messages[0]["text"] == messages.FETCHING
    assert bot.sent_messages[0]["reply_parameters"].message_id == 100
    assert len(bot.deleted_messages) == 1
    v_sent = bot.sent_videos[0]
    assert v_sent["reply_parameters"].message_id == 100
    assert "💬 5" in (v_sent["caption"] or "")
    assert "Check this out" in (v_sent["caption"] or "")
    assert (v_sent["caption"] or "").endswith("\nhttps://www.instagram.com/reel/reel_abc123/")
    entity_types = {e.type for e in (v_sent["caption_entities"] or [])}
    assert entity_types == {"expandable_blockquote"}
    assert db.users[42]["downloads"] == 1

    # 2nd run hits Telegram file_id cache and preserves cached post_details!
    j2 = db.new_job_record(
        job_id="2" * 32,
        owner_id=42,
        chat_id=42,
        origin_message_id=101,
        original_url=v_ig.original_url,
        platform=v_ig.platform,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
    )
    assert await db.reserve_job(j2, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    await runner.run(JobHandle(job=j2, request=_req(j2.id, v_ig, 101), validated=v_ig))
    done2 = await db.get_job(j2.id)
    assert done2 is not None and done2.state is JobState.COMPLETED
    assert extractor.calls == 1  # served from cache!
    assert isinstance(bot.sent_videos[1]["video"], str)
    assert "Check this out" in (bot.sent_videos[1]["caption"] or "")

    # B) /audio job delivers MP3 via send_audio.
    j_aud = db.new_job_record(
        job_id="3" * 32,
        owner_id=42,
        chat_id=42,
        origin_message_id=102,
        original_url=v_ig.original_url,
        platform=v_ig.platform,
        delivery_mode=DeliveryMode.ORIGINAL,
        ttl_hours=24,
        inline_photos=False,
        audio_only=True,
    )
    assert await db.reserve_job(j_aud, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    await runner.run(JobHandle(job=j_aud, request=_req(j_aud.id, v_ig, 102, DeliveryMode.ORIGINAL), validated=v_ig))
    done_aud = await db.get_job(j_aud.id)
    assert done_aud is not None and done_aud.state is JobState.COMPLETED
    assert extractor.audio_calls == 1
    assert len(bot.sent_audios) == 1
    assert bot.sent_audios[0]["title"] == "Video audio"
    assert bot.sent_audios[0]["caption"] == f"Original link: {v_ig.original_url}"
    assert bot.sent_audios[0]["reply_parameters"].message_id == 102

    # C) X caption_only job captures screenshot, caches file_id, and reuses it on a 2nd request.
    captures = 0

    async def fake_prepare(job: JobRecord, post_id: str, workspace: Path) -> bytes:
        nonlocal captures
        captures += 1
        return b"\x89PNG\r\n\x1a\nfake-screenshot"

    deliverer.prepare_post_screenshot = fake_prepare  # type: ignore[method-assign]
    v_x = validate_url("https://x.com/user/status/1234567890")
    for idx, jid in enumerate(("4" * 32, "5" * 32), start=103):
        j_cap = db.new_job_record(
            job_id=jid,
            owner_id=42,
            chat_id=42,
            origin_message_id=idx,
            original_url=v_x.original_url,
            platform=Platform.X,
            delivery_mode=DeliveryMode.MEDIA,
            ttl_hours=24,
            caption_only=True,
        )
        assert await db.reserve_job(j_cap, max_active_per_user=None) is ReserveOutcome.ACCEPTED
        await runner.run(JobHandle(job=j_cap, request=_req(jid, v_x, idx), validated=v_x))
        finished = await db.get_job(jid)
        assert finished is not None and finished.state is JobState.COMPLETED
    assert captures == 1
    assert len(bot.sent_photos) == 2
    assert isinstance(bot.sent_photos[1]["photo"], str)  # reused cached Telegram file_id!


# ------------------------------------------------------------------ 7. Owner-only Reel Policy Check
def test_check_manifest_allows_owner_reel_only_for_permitted_dm(tmp_path: Path) -> None:
    cookies = tmp_path / "reel.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        admin_user_ids="100",
        instagram_reel_cookies_file=cookies,
    )
    runner = JobRunner(
        settings=settings,
        db=MemoryDatabase(),  # type: ignore[arg-type]
        extractor=FakeVideoExtractor(),
        deliverer=None,  # type: ignore[arg-type]
        notifier=None,  # type: ignore[arg-type]
        workspaces=WorkspaceManager(tmp_path / "jobs"),
    )
    manifest = PostManifest(
        platform=Platform.INSTAGRAM,
        post_id="C123",
        post_type=PostType.VIDEO,
        access=Access.PERMITTED_OWNER,
        expected_count=1,
        count_verified=True,
        items=[ItemDescriptor(source_item_id="C123", position=0, kind=ItemKind.VIDEO)],
    )
    ok_req = ExtractionRequest(
        job_id="00000000-0000-4000-8000-000000000001",  # type: ignore[arg-type]
        owner_id=100,
        chat_id=100,
        origin_message_id=1,
        original_url="https://www.instagram.com/reel/C123/",
        extraction_url="https://www.instagram.com/reel/C123/",
        platform=Platform.INSTAGRAM,
        delivery_mode=DeliveryMode.MEDIA,
        post_hint="reel",
    )
    runner._check_manifest(manifest, ok_req)  # allowed

    non_owner_req = ok_req.model_copy(update={"owner_id": 999, "chat_id": 999})
    with pytest.raises(BotError) as err:
        runner._check_manifest(manifest, non_owner_req)
    assert err.value.code is ErrorCode.ACCESS_RESTRICTED


# ------------------------------------------------------------------ 8. Real PostgreSQL Database & Migrations SQL Contracts
async def test_postgres_migrations_and_sql_contracts() -> None:
    sql_001 = (MIGRATIONS_DIR / "001_initial.sql").read_text(encoding="utf-8")
    sql_002 = (MIGRATIONS_DIR / "002_tiktok_bot_parity.sql").read_text(encoding="utf-8")
    assert "BIGINT" in sql_001 and "GLOB" not in sql_001
    for token in (
        "audio_only",
        "caption_only",
        "post_view",
        "post_details_json",
        "post_view_preferences",
        "caption_expansions",
        "SET DEFAULT TRUE",
    ):
        assert token in sql_002

    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    mono = [100.0]
    conn = FakeAsyncpgConn(
        responses={
            "SELECT name FROM schema_migrations": [],
            "SELECT user_id FROM users WHERE is_banned": [{"user_id": 999}],
            "SELECT NOT pg_is_in_recovery()": True,
            "RETURNING is_banned": False,
            "SELECT COUNT(*) FROM jobs WHERE owner_id": 0,
            "FROM users": {"total_users": 15000, "dau_24h": 12000, "mau_30d": 28000, "banned_users": 3},
            "FROM jobs WHERE created_at": {"jobs_24h": 45000, "completed_24h": 44000, "failed_24h": 1000},
            "FROM media_cache WHERE expires_at": 3200,
        }
    )
    pool = FakeAsyncpgPool(conn)
    db = Database("postgresql://grabbit:pw@127.0.0.1/grabbit", clock=lambda: now, monotonic=lambda: mono[0], pool=pool)

    applied = await db.migrate()
    assert applied == ["001_initial.sql", "002_tiktok_bot_parity.sql", "003_user_language.sql", "004_user_activity.sql"]
    assert await db.is_user_banned(999) is True
    assert await db.check_writable() is True

    # Defaults match TiktokVideoGenerationBot: inline_photos=True, original_button=(X), post_view=DETAIL.
    assert await db.inline_photos_enabled(555) is True
    assert await db.original_button_enabled(555, Platform.X) is True
    assert await db.original_button_enabled(555, Platform.TIKTOK) is False
    assert await db.original_button_enabled(555, Platform.INSTAGRAM) is False
    assert await db.get_post_view(555) is PostView.DETAIL

    # reserve_job with max_active_per_user=None inserts 23 columns including audio_only, caption_only, post_view.
    job = db.new_job_record(
        job_id="b" * 32,
        owner_id=555,
        chat_id=555,
        origin_message_id=9,
        original_url="https://x.com/u/status/1",
        platform=Platform.X,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
        audio_only=True,
        post_view=PostView.SIMPLE,
    )
    assert await db.reserve_job(job, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    assert any("pg_advisory_xact_lock($1)" in sql for _, sql, _ in conn.calls)
    insert_call = next(args for kind, sql, args in conn.calls if kind == "executemany" and "INSERT INTO jobs" in sql)
    assert len(insert_call[0]) == 23

    # media_cache persists & returns post_details_json.
    entry = CachedPost(
        platform=Platform.TIKTOK,
        post_id="7123456789",
        delivery_mode=DeliveryMode.MEDIA,
        expected_count=1,
        items=[CachedMediaItem(position=0, kind=ItemKind.VIDEO, send_as="video", file_id="fid_1", size_bytes=1000)],
        post_details=PostDetails(likes=100, views=5000, description="hello"),
    )
    await db.put_media_cache(entry, ttl_seconds=3600)
    assert any("post_details_json" in sql for _, sql, _ in conn.calls)
    hit = await db.get_media_cache(Platform.TIKTOK, "7123456789", DeliveryMode.MEDIA)
    assert hit is not None and hit.post_details is not None and hit.post_details.likes == 100

    # get_stats uses uppercase 'COMPLETED' and 'FAILED' matching JobState enum values.
    stats = await db.get_stats()
    assert stats.completed_24h == 44000 and stats.failed_24h == 1000
    stats_sql = next(sql for _, sql, _ in conn.calls if "FROM jobs WHERE created_at" in sql)
    assert "'COMPLETED'" in stats_sql and "'FAILED'" in stats_sql

    # purge_expired removes expired in-memory cache entries.
    db._clock = lambda: now + timedelta(hours=2)
    await db.purge_expired()
    assert len(db._media_mem) == 0


# ------------------------------------------------------------------ 9. 30k-User Scale & Reliability Hardening
async def test_scale_hardening_queue_caps_single_flight_cooldown_dns_and_fast_api(tmp_path: Path) -> None:
    import socket

    from app.core.deadline import Deadline
    from app.core.net_guard import resolve_public
    from app.extractors.base import DiscoveryCache
    from app.extractors.fast_api import FastApiClient, parse_syndication

    # 1. NATIVE_HEVC defaults to True and DiscoveryCache defaults to 128.
    assert Settings(_env_file=None).native_hevc is True
    assert DiscoveryCache()._capacity == 128

    # 2. Batch rate-limit charges daily cost + per-user queue cap stops queue DoS + caption dedup stops click spam.
    rl = RateLimiter(per_minute=6, per_day=30)
    assert rl.check(1, cost=20) == (True, 0)
    assert rl.check(1, cost=20)[0] is False  # 20 + 20 > 30 daily cap!
    assert rl.check(1, cost=10) == (True, 0)  # 20 + 10 == 30 fits!

    db = MemoryDatabase()
    settings = Settings(_env_file=None, max_queue_size=500, x_screenshot_warm=False)
    bot = FakeBot()
    notifier = TelegramNotifier(bot, db)  # type: ignore[arg-type]
    queue = JobQueue(db, max_queue_size=500, max_active_per_user=1, max_concurrent=16)  # type: ignore[arg-type]
    ctx = AppContext(settings=settings, db=db, queue=queue, notifier=notifier, rate_limiter=RateLimiter(6, 80))  # type: ignore[arg-type]

    batch_text = "\n".join(f"https://x.com/u/status/{20_000 + i}" for i in range(MAX_BATCH_LINKS))
    m1 = _DummyMessage(user_id=77, message_id=1, text=batch_text)
    await handlers.on_text(m1, ctx, owner_id=77)  # type: ignore[arg-type]
    assert queue.waiting_count == MAX_BATCH_LINKS

    # Second batch from same user is rejected by per-user waiting cap (20) rather than flooding global queue!
    m2 = _DummyMessage(user_id=77, message_id=2, text=batch_text)
    await handlers.on_text(m2, ctx, owner_id=77)  # type: ignore[arg-type]
    assert queue.waiting_count == MAX_BATCH_LINKS
    assert m2.answers[-1][0] == messages.ALREADY_RUNNING

    # Caption click spam: 10 clicks on same completed X job only queues 1 caption_only job and rate-limits after 6.
    x_job = db.new_job_record(
        job_id="c" * 32,
        owner_id=88,
        chat_id=88,
        origin_message_id=1,
        original_url="https://x.com/u/status/1234567890",
        platform=Platform.X,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
    )
    assert await db.reserve_job(x_job, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    await db.transition(x_job.id, JobState.RUNNING)
    await db.transition(x_job.id, JobState.PREPARING, expected_count=1)
    await db.transition(x_job.id, JobState.UPLOADING)
    await db.record_delivery(x_job.id, 0, [0], "sent", [900])
    await db.transition(x_job.id, JobState.COMPLETED)

    for i in range(10):
        cq = _DummyCallback(
            user_id=88, data=keyboards.CAPTION_PREFIX + x_job.id, message=_DummyMessage(user_id=88), cq_id=f"c-{i}"
        )
        await callbacks.on_caption(cq, ctx, owner_id=88)  # type: ignore[arg-type]
    assert sum(1 for h in queue._waiting.values() if h.job.owner_id == 88) == 1

    # 3. Single-flight coalescing + PostDetails(description="") sentinel: 20 concurrent users -> 1 extraction total!
    db_sf = MemoryDatabase()
    s_sf = Settings(
        _env_file=None,
        work_dir=tmp_path / "sf_jobs",
        data_dir=tmp_path / "sf_data",
        media_cache_ttl_seconds=3600,
        x_screenshot_warm=False,
    )
    bot_sf = FakeBot()
    ws_sf = WorkspaceManager(s_sf.work_dir)
    n_sf = TelegramNotifier(bot_sf, db_sf)  # type: ignore[arg-type]
    d_sf = TelegramDeliverer(bot_sf, db_sf, s_sf, ws_sf)  # type: ignore[arg-type]

    class _SlowViralExtractor(FakeVideoExtractor):
        async def discover(self, request, workspace, deadline):
            await asyncio.sleep(0.05)
            return await super().discover(request, workspace, deadline)

    ex_sf = _SlowViralExtractor(post_details=None)
    runner_sf = JobRunner(
        settings=s_sf,
        db=db_sf,  # type: ignore[arg-type]
        extractor=ex_sf,
        deliverer=d_sf,
        notifier=n_sf,
        workspaces=ws_sf,
    )
    v_ig = validate_url("https://www.instagram.com/reel/reel_abc123/")

    async def _run_viral(uid: int) -> JobState:
        jhex = f"{uid:032x}"
        job = db_sf.new_job_record(
            job_id=jhex,
            owner_id=uid,
            chat_id=uid,
            origin_message_id=1,
            original_url=v_ig.original_url,
            platform=v_ig.platform,
            delivery_mode=DeliveryMode.MEDIA,
            ttl_hours=24,
        )
        await db_sf.reserve_job(job, max_active_per_user=None)
        req = ExtractionRequest(
            job_id=f"{jhex[:8]}-{jhex[8:12]}-{jhex[12:16]}-{jhex[16:20]}-{jhex[20:]}",  # type: ignore[arg-type]
            owner_id=uid,
            chat_id=uid,
            origin_message_id=1,
            original_url=v_ig.original_url,
            extraction_url=v_ig.extraction_url,
            platform=v_ig.platform,
            delivery_mode=DeliveryMode.MEDIA,
            post_hint=v_ig.post_hint,
        )
        await runner_sf.run(JobHandle(job, req, v_ig))
        fin = await db_sf.get_job(job.id)
        assert fin is not None
        return fin.state

    states = await asyncio.gather(*(_run_viral(u) for u in range(1, 21)))
    assert all(st is JobState.COMPLETED for st in states)
    assert ex_sf.calls == 1  # Single-flight + sentinel prevented ALL 19 duplicate extractions & discover() calls!

    # 4. Smart TikTok cooldown: 1 solitary 429 does NOT trip global blackout.
    err_429 = BotError(ErrorCode.RATE_LIMITED, "429", reason="http_429", retry_after=60.0)
    first_out = runner_sf._pause_tiktok(err_429)
    assert first_out.reason == "http_429"
    assert runner_sf._tiktok_retry_at == 0.0
    second_out = runner_sf._pause_tiktok(err_429)
    assert second_out.reason == "tiktok_cooldown"
    assert runner_sf._tiktok_retry_at > 0.0

    # 5. Transient DNS failure maps to retryable DOWNLOAD_TIMEOUT, while private IP still raises INVALID_URL.
    async def _fail_dns(_host: str) -> list[str]:
        raise socket.gaierror("temporary dns failure")

    with pytest.raises(BotError) as dns_err:
        await resolve_public("example.com", resolver=_fail_dns)
    assert dns_err.value.code is ErrorCode.DOWNLOAD_TIMEOUT and dns_err.value.auto_retryable is True

    with pytest.raises(BotError) as ssrf_err:
        await resolve_public("127.0.0.1")
    assert ssrf_err.value.code is ErrorCode.INVALID_URL and ssrf_err.value.reason == "unsafe_destination"

    # 6. Fast-API exits: TikTok 10231, X Syndication Tombstone, and Syndication text-only when FxTwitter times out.
    with pytest.raises(BotError) as tt_10231:
        parse_tiktok_rehydration(
            {"__DEFAULT_SCOPE__": {"webapp.video-detail": {"statusCode": 10231}}}, "7123456789012345678"
        )
    assert tt_10231.value.code is ErrorCode.NOT_FOUND_OR_EXPIRED

    tomb_del = parse_syndication(
        {"__typename": "TweetTombstone", "tombstone": {"text": {"text": "This Post was deleted by the Post author."}}},
        "12345",
    )
    assert tomb_del is not None and tomb_del.not_found is True

    tomb_age = parse_syndication(
        {"__typename": "TweetTombstone", "tombstone": {"text": {"text": "Age-restricted adult content."}}},
        "12345",
    )
    assert tomb_age is None

    fc = FastApiClient()

    async def _fake_get_json(url: str, deadline: Deadline):
        if "fxtwitter" in url:
            return 0, None
        return 200, {"__typename": "Tweet", "id_str": "12345", "text": "just text"}

    fc._get_json = _fake_get_json  # type: ignore[method-assign]
    x_text = await fc.discover_x("12345", "user", Deadline(5), hedge_delay=0.01)
    assert x_text is not None and x_text.text_only is True

    # 7. Database preference LRU cache fetches once then serves subsequent preference reads with 0 acquires.
    conn_p = FakeAsyncpgConn()
    acquires = [0]

    class _CountPool(FakeAsyncpgPool):
        def acquire(self):
            acquires[0] += 1
            return super().acquire()

    pg_db = Database("postgresql://grabbit:pw@127.0.0.1/grabbit", pool=_CountPool(conn_p))
    assert await pg_db.get_delivery_mode(777, DeliveryMode.MEDIA) is DeliveryMode.MEDIA
    assert acquires[0] == 1
    assert await pg_db.get_video_cap(777) is None
    assert await pg_db.inline_photos_enabled(777) is True
    assert await pg_db.get_post_view(777) is PostView.DETAIL
    assert await pg_db.original_button_enabled(777, Platform.X) is True
    assert acquires[0] == 1  # Zero extra DB round-trips!
    await pg_db.set_post_view(777, PostView.SIMPLE)
    assert await pg_db.get_post_view(777) is PostView.SIMPLE
    assert acquires[0] == 2  # Write-through updated cache immediately!


async def test_group_auto_download_auth_and_silent_filtering() -> None:
    s = Settings(
        _env_file=None,
        app_env="production",
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567",
        database_url="postgresql://grabbit:super_secret_pw@127.0.0.1:5432/grabbit",
        public_access=True,
    )
    assert s.private_chat_only is False
    s.validate_for_startup()

    db = MemoryDatabase()
    await db.set_user_banned(999, True)

    def _upd(user_id: int, chat_id: int, chat_type: str, *, is_bot: bool = False) -> Any:
        m = _DummyMessage(user_id=user_id, message_id=1, text="hi")
        m.chat = SimpleNamespace(id=chat_id, type=chat_type)
        m.from_user = SimpleNamespace(id=user_id, is_bot=is_bot, username="u")
        return SimpleNamespace(message=m, callback_query=None)

    async def _nxt(event: Any, data: dict[str, Any]) -> str:
        return f"{data['owner_id']}:{event.message.chat.id}"

    mw_open = auth.AuthMiddleware([], admin_user_ids=[1], private_only=False, public_access=True, db=db)  # type: ignore[arg-type]
    assert await mw_open(_nxt, _upd(42, 42, "private"), {}) == "42:42"
    assert await mw_open(_nxt, _upd(42, -1001, "group"), {}) == "42:-1001"
    assert await mw_open(_nxt, _upd(42, -100200300, "supergroup"), {}) == "42:-100200300"
    assert await mw_open(_nxt, _upd(42, -100999, "channel"), {}) is None
    assert await mw_open(_nxt, _upd(42, -1001, "group", is_bot=True), {}) is None
    assert await mw_open(_nxt, _upd(999, -1001, "group"), {}) is None

    mw_dm = auth.AuthMiddleware([], admin_user_ids=[1], private_only=True, public_access=True, db=db)  # type: ignore[arg-type]
    assert await mw_dm(_nxt, _upd(42, -1001, "group"), {}) is None
    assert await mw_dm(_nxt, _upd(42, 42, "private"), {}) == "42:42"

    # Handlers stay silent on normal group chat, non-video links, unsupported paths, and non-text media.
    bot = FakeBot()
    notifier = TelegramNotifier(bot, db)  # type: ignore[arg-type]
    queue = JobQueue(db, max_queue_size=10, max_active_per_user=1, max_concurrent=1)  # type: ignore[arg-type]
    rl = RateLimiter(per_minute=2, per_day=10)
    ctx = AppContext(settings=s, db=db, queue=queue, notifier=notifier, rate_limiter=rl)  # type: ignore[arg-type]

    def _grp(msg_id: int, text: str, chat_type: str = "supergroup") -> _DummyMessage:
        m = _DummyMessage(user_id=50, message_id=msg_id, text=text)
        m.chat = SimpleNamespace(id=-100555, type=chat_type)
        return m

    for idx, noise in enumerate(
        ("hey everyone", "https://example.com", "https://www.instagram.com/someprofile/"),
        start=1,
    ):
        msg = _grp(idx, noise)
        await handlers.on_text(msg, ctx, owner_id=50)  # type: ignore[arg-type]
        assert msg.answers == []
    media_msg = _grp(4, "")
    await handlers.on_other(media_msg)  # type: ignore[arg-type]
    assert media_msg.answers == []
    assert queue.waiting_count == 0
    assert bot.sent_messages == []

    # Mixed message with an unrelated URL + 1 supported TikTok link downloads only the TikTok link (cost=1).
    tt_url = "https://www.tiktok.com/@u/video/7123456789"
    mixed = _grp(5, f"read https://example.com and watch {tt_url}", chat_type="group")
    await handlers.on_text(mixed, ctx, owner_id=50)  # type: ignore[arg-type]
    assert queue.waiting_count == 1
    assert mixed.answers == []
    job = next(iter(db.jobs.values()))
    assert job.chat_id == -100555
    assert job.owner_id == 50
    assert job.origin_message_id == 5
    assert job.original_url == tt_url
    assert bot.sent_messages[-1]["chat_id"] == -100555
    assert bot.sent_messages[-1]["reply_parameters"].message_id == 5

    # Confirm noise messages charged 0 rate-limit tokens and mixed charged only 1.
    assert rl.check(50)[0] is True
    assert rl.check(50)[0] is False

    # Two valid links in one group message skip the unrelated URL and queue as a 2-link batch.
    rl_batch = RateLimiter(per_minute=6, per_day=10)
    ctx_batch = AppContext(settings=s, db=db, queue=queue, notifier=notifier, rate_limiter=rl_batch)  # type: ignore[arg-type]
    multi = _grp(6, "https://x.com/u/status/111111 https://example.com https://x.com/u/status/222222")
    await handlers.on_text(multi, ctx_batch, owner_id=51)  # type: ignore[arg-type]
    assert queue.waiting_count == 3
    assert "Queued 2 links." in multi.answers[-1][0]

    # Private chat behavior stays unchanged.
    dm = _DummyMessage(user_id=50, message_id=7, text="hey")
    with pytest.raises(BotError) as exc_info:
        await handlers.on_text(dm, ctx, owner_id=50)  # type: ignore[arg-type]
    assert exc_info.value.code is ErrorCode.INVALID_URL
    await handlers.on_other(dm)  # type: ignore[arg-type]
    assert dm.answers[-1][0] == messages.UNSUPPORTED_MESSAGE_TYPE


async def test_language_picker_persistence_and_localization() -> None:
    from app.bot import i18n

    # All 30 screenshot languages exist, form 15x2 rows, have valid callback payloads, and define every key.
    assert len(i18n.LANGUAGES) == 30
    assert {code for code, _ in i18n.LANGUAGES} == set(i18n.LOCALES)
    kb = keyboards.language_keyboard(source="start", back=False)
    assert len(kb.inline_keyboard) == 15
    assert all(len(row) == 2 for row in kb.inline_keyboard)
    assert all(len(btn.callback_data.encode("utf-8")) <= 64 for row in kb.inline_keyboard for btn in row)

    kb_back = keyboards.language_keyboard(source="set", back=True, lang="ru")
    assert len(kb_back.inline_keyboard) == 16
    assert kb_back.inline_keyboard[-1][0].text == "← Назад"
    assert kb_back.inline_keyboard[-1][0].callback_data == "set:menu"

    db = MemoryDatabase()
    settings = Settings(_env_file=None)
    bot = FakeBot()
    notifier = TelegramNotifier(bot, db)  # type: ignore[arg-type]
    queue = JobQueue(db, max_queue_size=10, max_active_per_user=1, max_concurrent=1)  # type: ignore[arg-type]
    ctx = AppContext(settings=settings, db=db, queue=queue, notifier=notifier)  # type: ignore[arg-type]

    # First-time DM /start shows 🌐 Choose language without Back button.
    first_dm = _DummyMessage(user_id=321, message_id=1, text="/start")
    await handlers.cmd_start(first_dm, lang=None)  # type: ignore[arg-type]
    assert first_dm.answers[-1][0] == "🌐 Choose language"
    assert len(first_dm.answers[-1][1].inline_keyboard) == 15

    # Group /start never dumps the 15-row picker; it responds with start text directly.
    grp_start = _DummyMessage(user_id=321, message_id=2, text="/start")
    grp_start.chat = SimpleNamespace(id=-100888, type="supergroup")
    await handlers.cmd_start(grp_start, lang=None)  # type: ignore[arg-type]
    assert grp_start.answers[-1][0] == messages.START_TEXT
    assert grp_start.answers[-1][1] is None

    # Selecting Russian saves preference and edits the onboarding message into Russian start text.
    cq = _DummyCallback(user_id=321, data="lang:ru:start", message=first_dm, cq_id="lang1")
    await callbacks.on_language(cq, ctx, owner_id=321)  # type: ignore[arg-type]
    assert await db.get_language(321) == "ru"
    assert cq.answered[-1] == ("Сохранено.", False)
    assert first_dm.edits[-1] == (i18n.t("ru", "start"), None)

    # Returning /start goes straight to the localized welcome.
    ret_dm = _DummyMessage(user_id=321, message_id=3, text="/start")
    await handlers.cmd_start(ret_dm, lang="ru")  # type: ignore[arg-type]
    assert ret_dm.answers[-1][0] == i18n.t("ru", "start")

    # /settings -> section:language -> Back returns to localized settings.
    cq_lang_menu = _DummyCallback(user_id=321, data="set:section:language", message=ret_dm, cq_id="lang2")
    await callbacks.on_settings(cq_lang_menu, ctx, owner_id=321, lang="ru")  # type: ignore[arg-type]
    assert ret_dm.edits[-1][0] == "🌐 Выберите язык"
    assert len(ret_dm.edits[-1][1].inline_keyboard) == 16

    cq_pick = _DummyCallback(user_id=321, data="lang:es:set", message=ret_dm, cq_id="lang3")
    await callbacks.on_language(cq_pick, ctx, owner_id=321)  # type: ignore[arg-type]
    assert await db.get_language(321) == "es"
    assert ret_dm.edits[-1][0] == i18n.t("es", "settings_text")

    # AuthMiddleware injects the saved language; invalid callback codes are rejected safely.
    mw = auth.AuthMiddleware([], admin_user_ids=[1], private_only=False, public_access=True, db=db)  # type: ignore[arg-type]

    async def _nxt(event: Any, data: dict[str, Any]) -> str | None:
        return data["lang"]

    assert await mw(_nxt, SimpleNamespace(message=_DummyMessage(user_id=321), callback_query=None), {}) == "es"  # type: ignore[arg-type]
    cq_bad = _DummyCallback(user_id=321, data="lang:xx:start", message=ret_dm, cq_id="lang4")
    await callbacks.on_language(cq_bad, ctx, owner_id=321)  # type: ignore[arg-type]
    assert await db.get_language(321) == "es"

    # Notifier and error_text localize status and common errors cleanly.
    assert messages.localize_status(messages.FETCHING, "es") == i18n.t("es", "fetching")
    assert messages.localize_status(f"Processing 1 of 3: {messages.FETCHING}", "es") == (
        f"Processing 1 of 3: {i18n.t('es', 'fetching')}"
    )
    assert messages.error_text(BotError(ErrorCode.ACCESS_RESTRICTED), lang="es") == i18n.t("es", "err_access_restricted")
    job = db.new_job_record(
        job_id="d" * 32,
        owner_id=321,
        chat_id=321,
        origin_message_id=9,
        original_url="https://x.com/u/status/123",
        platform=Platform.X,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
    )
    await notifier.ack(job)
    assert bot.sent_messages[-1]["text"] == i18n.t("es", "fetching")


async def test_burst_forwards_queue_single_notice_dedup_and_daily_cap() -> None:
    from app.bot import i18n

    now = [100.0]
    db = MemoryDatabase()
    settings = Settings(_env_file=None)
    bot = FakeBot()
    notifier = TelegramNotifier(bot, db)  # type: ignore[arg-type]
    queue = JobQueue(db, max_queue_size=50, max_active_per_user=1, max_concurrent=1)  # type: ignore[arg-type]
    rl = RateLimiter(per_minute=6, per_day=11, clock=lambda: now[0])
    ctx = AppContext(settings=settings, db=db, queue=queue, notifier=notifier, rate_limiter=rl)  # type: ignore[arg-type]

    # Forward 10 distinct links rapidly (6 normal + 4 burst): all 10 are queued, only 1 burst notice is sent.
    msgs: list[_DummyMessage] = []
    for i in range(1, 11):
        m = _DummyMessage(user_id=700, message_id=i, text=f"https://www.instagram.com/reel/CODE{i:05d}/")
        msgs.append(m)
        await handlers.on_text(m, ctx, owner_id=700)  # type: ignore[arg-type]
    assert queue.waiting_count == 10
    burst_replies = [text for m in msgs for text, _ in m.answers if text == messages.BURST_QUEUED]
    assert burst_replies == [messages.BURST_QUEUED]
    assert msgs[6].answers == [(messages.BURST_QUEUED, None)]
    assert msgs[7].answers == [] and msgs[8].answers == [] and msgs[9].answers == []
    assert len(bot.sent_messages) == 6  # #1 Fetching media... + #2..#6 Link queued...

    # Duplicate URL (with different tracking query) is skipped silently without adding an 11th job.
    dup = _DummyMessage(user_id=700, message_id=11, text="https://www.instagram.com/reel/CODE00003/?igsh=xyz123")
    await handlers.on_text(dup, ctx, owner_id=700)  # type: ignore[arg-type]
    assert queue.waiting_count == 10
    assert dup.answers == []

    # Daily cap is enforced strictly and only warns once per 60s window.
    over1 = _DummyMessage(user_id=700, message_id=12, text="https://www.instagram.com/reel/CODE99991/")
    over2 = _DummyMessage(user_id=700, message_id=13, text="https://www.instagram.com/reel/CODE99992/")
    await handlers.on_text(over1, ctx, owner_id=700)  # type: ignore[arg-type]
    await handlers.on_text(over2, ctx, owner_id=700)  # type: ignore[arg-type]
    assert queue.waiting_count == 10
    assert over1.answers == [(messages.daily_limit_text(11), None)]
    assert over2.answers == []

    # After 60s cooldown, warning can fire again.
    now[0] += 61.0
    over3 = _DummyMessage(user_id=700, message_id=14, text="https://www.instagram.com/reel/CODE99993/")
    await handlers.on_text(over3, ctx, owner_id=700)  # type: ignore[arg-type]
    assert over3.answers == [(messages.daily_limit_text(11), None)]

    # Localized variants work for all 30 languages.
    assert messages.burst_queued_text(lang="es") == i18n.t("es", "burst_queued")
    assert "80" in messages.daily_limit_text(80, lang="es")


async def test_tiktok_single_photo_soundtrack_button_on_demand(tmp_path: Path) -> None:
    from app.bot import i18n
    from app.core.contracts import (
        Access,
        ExtractionRequest,
        ExtractionResult,
        ItemDescriptor,
        ItemKind,
        MediaAsset,
        PostManifest,
        PostType,
        Soundtrack,
    )

    payload = b"\xff\xd8\xff\xe0" + b"0" * 512
    audio_payload = b"ID3fake-soundtrack" * 128

    class _PhotoExtractor:
        def __init__(self) -> None:
            self.from_video_flags: list[bool] = []
            self.return_track = True

        async def resolve(self, validated: Any, deadline: Any) -> Any:
            return validated

        async def discover(self, request: ExtractionRequest, workspace: Path, deadline: Any) -> PostManifest:
            return PostManifest(
                platform=Platform.TIKTOK,
                post_id="777888999",
                post_type=PostType.PHOTO,
                access=Access.PERMITTED_PUBLIC,
                expected_count=1,
                count_verified=True,
                items=[ItemDescriptor(source_item_id="p1", position=0, kind=ItemKind.PHOTO)],
            )

        async def fetch(
            self, request: ExtractionRequest, manifest: PostManifest, workspace: Path, deadline: Any
        ) -> ExtractionResult:
            out = (workspace / "slide.jpg").resolve()
            out.write_bytes(payload)
            return ExtractionResult(
                expected_count=1,
                completeness="complete",
                assets=[
                    MediaAsset(
                        position=0,
                        source_item_id="p1",
                        kind=ItemKind.PHOTO,
                        mime_type="image/jpeg",
                        local_path=out,
                        size_bytes=len(payload),
                        sha256=__import__("hashlib").sha256(payload).hexdigest(),
                        container="jpeg",
                        width=1080,
                        height=1440,
                    )
                ],
            )

        async def fetch_soundtrack(
            self, request: ExtractionRequest, workspace: Path, deadline: Any, *, max_bytes: int, from_video: bool = False
        ) -> Soundtrack | None:
            self.from_video_flags.append(from_video)
            if not self.return_track:
                return None
            out = (workspace / "track.mp3").resolve()
            out.write_bytes(audio_payload)
            return Soundtrack(local_path=out, size_bytes=len(audio_payload), duration_seconds=15.0)

        async def health(self) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    db = MemoryDatabase()
    settings = Settings(
        _env_file=None, work_dir=tmp_path / "tt_jobs", data_dir=tmp_path / "tt_data", media_cache_ttl_seconds=3600
    )
    bot = FakeBot()
    ws = WorkspaceManager(settings.work_dir)
    ext = _PhotoExtractor()
    notifier = TelegramNotifier(bot, db)  # type: ignore[arg-type]
    deliverer = TelegramDeliverer(bot, db, settings, ws)  # type: ignore[arg-type]
    runner = JobRunner(settings=settings, db=db, extractor=ext, deliverer=deliverer, notifier=notifier, workspaces=ws)  # type: ignore[arg-type]
    queue = JobQueue(db, max_queue_size=10, max_active_per_user=1, max_concurrent=1)  # type: ignore[arg-type]
    ctx = AppContext(settings=settings, db=db, queue=queue, notifier=notifier)  # type: ignore[arg-type]

    v = validate_url("https://www.tiktok.com/@u/photo/777888999")
    j_photo = db.new_job_record(
        job_id="e" * 32,
        owner_id=42,
        chat_id=42,
        origin_message_id=50,
        original_url=v.original_url,
        platform=v.platform,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
    )
    req = ExtractionRequest(
        job_id=__import__("uuid").UUID(j_photo.id),
        owner_id=42,
        chat_id=42,
        origin_message_id=50,
        original_url=v.original_url,
        extraction_url=v.extraction_url,
        platform=v.platform,
        delivery_mode=DeliveryMode.MEDIA,
        post_hint=v.post_hint,
    )
    assert await db.reserve_job(j_photo, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    await runner.run(JobHandle(job=j_photo, request=req, validated=v))
    assert bot.sent_audios == []
    assert ext.from_video_flags == []
    kb = bot.sent_photos[-1]["reply_markup"]
    assert kb is not None
    assert kb.inline_keyboard[0][0].text == "Download Soundtrack"
    assert kb.inline_keyboard[0][0].callback_data == keyboards.SOUNDTRACK_PREFIX + j_photo.id

    # Cache hit also keeps the Download Soundtrack button.
    j_cached = db.new_job_record(
        job_id="f" * 32,
        owner_id=42,
        chat_id=42,
        origin_message_id=51,
        original_url=v.original_url,
        platform=v.platform,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
    )
    req_c = req.model_copy(update={"job_id": __import__("uuid").UUID(j_cached.id), "origin_message_id": 51})
    assert await db.reserve_job(j_cached, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    await runner.run(JobHandle(job=j_cached, request=req_c, validated=v))
    assert bot.sent_audios == []
    assert bot.sent_photos[-1]["reply_markup"].inline_keyboard[0][0].callback_data == (
        keyboards.SOUNDTRACK_PREFIX + j_cached.id
    )

    # Tapping the button enqueues an on-demand TikTok photo soundtrack job (from_video=False).
    cq = _DummyCallback(
        user_id=42, data=keyboards.SOUNDTRACK_PREFIX + j_photo.id, message=_DummyMessage(user_id=42), cq_id="snd1"
    )
    await callbacks.on_soundtrack(cq, ctx, owner_id=42)  # type: ignore[arg-type]
    assert cq.answered[-1] == (messages.FETCHING_AUDIO, False)
    handle = queue.active_for(42)
    assert handle is not None
    assert handle.job.audio_only is True
    assert handle.job.delivery_mode is DeliveryMode.MEDIA
    assert handle.job.parent_job_id == j_photo.id
    await runner.run(handle)
    assert ext.from_video_flags == [False]
    assert len(bot.sent_audios) == 1
    assert bot.sent_audios[0]["title"] == "TikTok soundtrack"
    assert bot.sent_audios[0]["caption"] is None

    # Missing soundtrack reports soundtrack_unavailable cleanly.
    ext.return_track = False
    j_none = db.new_job_record(
        job_id="9" * 32,
        owner_id=42,
        chat_id=42,
        origin_message_id=52,
        original_url=v.original_url,
        platform=v.platform,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
        audio_only=True,
        parent_job_id=j_photo.id,
    )
    req_n = req.model_copy(update={"job_id": __import__("uuid").UUID(j_none.id), "origin_message_id": 52})
    assert await db.reserve_job(j_none, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    await runner.run(JobHandle(job=j_none, request=req_n, validated=v))
    done_none = await db.get_job(j_none.id)
    assert done_none is not None and done_none.state is JobState.FAILED
    assert messages.error_text(BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, reason="soundtrack_unavailable")) == (
        "No soundtrack is available for this post."
    )
    assert i18n.t("es", "soundtrack_button") == "Descargar sonido"


# ------------------------------------------------------------------ 10. Critical Audit Hardening (C1, C2, C3)
async def test_direct_url_delivery_isolated_from_extraction_timeout_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import hashlib
    import uuid

    from app.core import worker as worker_mod
    from app.core.contracts import ExtractionResult
    from app.extractors.base import DirectUrlItem

    # Track whether asyncio.timeout(extraction_timeout_seconds + 5) is active during Telegram direct send.
    real_timeout = asyncio.timeout
    active_timeouts = 0

    @contextlib.asynccontextmanager
    async def tracked_timeout(delay: float | None):
        nonlocal active_timeouts
        active_timeouts += 1
        try:
            async with real_timeout(0.05 if delay and delay >= 5 else delay):
                yield
        finally:
            active_timeouts -= 1

    monkeypatch.setattr(worker_mod.asyncio, "timeout", tracked_timeout)

    class _DirectExtractor:
        def __init__(self, *, fail_first_fetch: bool = False) -> None:
            self.discover_calls = 0
            self.fetch_calls = 0
            self.fail_first_fetch = fail_first_fetch

        async def resolve(self, validated: Any, deadline: Any) -> Any:
            return validated

        async def discover(self, request: ExtractionRequest, workspace: Path, deadline: Any) -> PostManifest:
            self.discover_calls += 1
            return PostManifest(
                platform=Platform.X,
                post_id="999111222",
                post_type=PostType.VIDEO,
                access=Access.PERMITTED_PUBLIC,
                expected_count=1,
                count_verified=True,
                items=[ItemDescriptor(source_item_id="v1", position=0, kind=ItemKind.VIDEO)],
            )

        async def direct_url_candidates(self, job_id: object, manifest: PostManifest, deadline: Any):
            return [
                DirectUrlItem(
                    position=0,
                    kind=ItemKind.VIDEO,
                    url="https://video.twimg.com/ext_tw_video/1/pu/vid/720x1280/demo.mp4",
                    width=720,
                    height=1280,
                    duration=5.0,
                    size_bytes=1_000_000,
                )
            ]

        async def fetch(
            self, request: ExtractionRequest, manifest: PostManifest, workspace: Path, deadline: Any
        ) -> ExtractionResult:
            self.fetch_calls += 1
            if self.fail_first_fetch and self.fetch_calls == 1:
                raise BotError(ErrorCode.DOWNLOAD_TIMEOUT, "transient fetch failure")
            payload = b"\x00\x00\x00\x18ftypmp42" + b"0" * 256
            out = (workspace / "clip.mp4").resolve()
            out.write_bytes(payload)
            return ExtractionResult(
                expected_count=1,
                completeness="complete",
                assets=[
                    MediaAsset(
                        position=0,
                        source_item_id="v1",
                        kind=ItemKind.VIDEO,
                        mime_type="video/mp4",
                        local_path=out,
                        size_bytes=len(payload),
                        sha256=hashlib.sha256(payload).hexdigest(),
                        container="mp4",
                        video_codec="h264",
                        audio_codec="aac",
                        pix_fmt="yuv420p",
                        width=720,
                        height=1280,
                        duration_seconds=5.0,
                    )
                ],
            )

        async def health(self) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    v = validate_url("https://x.com/user/status/999111222")

    async def _run_case(
        job_hex: str,
        *,
        bot_send_behavior: str,
        fail_first_fetch: bool = False,
        raise_raw_timeout: bool = False,
    ) -> tuple[JobState, int, int, int, list[int]]:
        db = MemoryDatabase()
        settings = Settings(
            _env_file=None,
            work_dir=tmp_path / f"w_{job_hex[:6]}",
            data_dir=tmp_path / f"d_{job_hex[:6]}",
            extraction_timeout_seconds=5,
            retry_max_attempts=2,
            direct_telegram_url=True,
            media_cache_ttl_seconds=0,
            x_screenshot_warm=False,
        )
        ws = WorkspaceManager(settings.work_dir)
        bot = FakeBot()
        notifier = TelegramNotifier(bot, db)  # type: ignore[arg-type]
        deliverer = TelegramDeliverer(bot, db, settings, ws)  # type: ignore[arg-type]
        direct_calls = 0
        seen_active_timeouts: list[int] = []
        orig_send_video = bot.send_video

        async def fake_send_video(**kwargs: Any) -> Any:
            if isinstance(kwargs.get("video"), str):
                if bot_send_behavior == "slow_ok":
                    await asyncio.sleep(0.15)  # Longer than the 0.05s extraction timeout!
                elif bot_send_behavior == "timeout":
                    raise TimeoutError("telegram api timed out mid-send")
                elif bot_send_behavior == "bad_request":
                    from aiogram.exceptions import TelegramBadRequest
                    from aiogram.methods import SendVideo

                    raise TelegramBadRequest(
                        method=SendVideo(chat_id=1, video="x"), message="Bad Request: failed to get HTTP URL content"
                    )
            return await orig_send_video(**kwargs)

        bot.send_video = fake_send_video  # type: ignore[method-assign]
        orig_deliver_direct = deliverer.deliver_direct_urls

        async def spy_deliver_direct(*args: Any, **kwargs: Any):
            nonlocal direct_calls
            direct_calls += 1
            seen_active_timeouts.append(active_timeouts)
            if raise_raw_timeout:
                raise TimeoutError("direct deliverer raw timeout")
            return await orig_deliver_direct(*args, **kwargs)

        deliverer.deliver_direct_urls = spy_deliver_direct  # type: ignore[method-assign]
        ext = _DirectExtractor(fail_first_fetch=fail_first_fetch)

        async def _no_sleep(_d: float) -> None:
            return None

        runner = JobRunner(
            settings=settings,
            db=db,  # type: ignore[arg-type]
            extractor=ext,
            deliverer=deliverer,
            notifier=notifier,
            workspaces=ws,
            sleep=_no_sleep,
        )
        job = db.new_job_record(
            job_id=job_hex,
            owner_id=42,
            chat_id=42,
            origin_message_id=1,
            original_url=v.original_url,
            platform=v.platform,
            delivery_mode=DeliveryMode.MEDIA,
            ttl_hours=24,
        )
        assert await db.reserve_job(job, max_active_per_user=None) is ReserveOutcome.ACCEPTED
        req = ExtractionRequest(
            job_id=uuid.UUID(job_hex),
            owner_id=42,
            chat_id=42,
            origin_message_id=1,
            original_url=v.original_url,
            extraction_url=v.extraction_url,
            platform=v.platform,
            delivery_mode=DeliveryMode.MEDIA,
            post_hint=v.post_hint,
        )
        await runner.run(JobHandle(job=job, request=req, validated=v))
        final = await db.get_job(job.id)
        assert final is not None
        return final.state, direct_calls, ext.discover_calls, ext.fetch_calls, seen_active_timeouts

    # 1. Slow direct Telegram send (> extraction timeout) succeeds cleanly outside extraction timeout, never retried.
    st, direct_calls, discovers, fetches, timeouts = await _run_case("1" * 32, bot_send_behavior="slow_ok")
    assert st is JobState.COMPLETED
    assert (direct_calls, discovers, fetches, timeouts) == (1, 1, 0, [0])

    # 2. Ambiguous Telegram timeout during direct send ends in DELIVERY_UNKNOWN: NEVER retried, NEVER falls back!
    st, direct_calls, discovers, fetches, timeouts = await _run_case("2" * 32, bot_send_behavior="timeout")
    assert st is JobState.DELIVERY_UNKNOWN
    assert (direct_calls, discovers, fetches, timeouts) == (1, 1, 0, [0])

    # 3. Even a raw TimeoutError from a deliverer ends in DELIVERY_UNKNOWN without retrying.
    st, direct_calls, discovers, fetches, timeouts = await _run_case(
        "3" * 32, bot_send_behavior="slow_ok", raise_raw_timeout=True
    )
    assert st is JobState.DELIVERY_UNKNOWN
    assert (direct_calls, discovers, fetches, timeouts) == (1, 1, 0, [0])

    # 4. TelegramBadRequest (None) falls back to local fetch reusing the manifest (no extra discover).
    st, direct_calls, discovers, fetches, _ = await _run_case("4" * 32, bot_send_behavior="bad_request")
    assert st is JobState.COMPLETED
    assert (direct_calls, discovers, fetches) == (1, 1, 1)

    # 5. If fallback fetch fails with a retryable error, retry re-discovers & fetches without re-calling direct_url.
    st, direct_calls, discovers, fetches, _ = await _run_case(
        "5" * 32, bot_send_behavior="bad_request", fail_first_fetch=True
    )
    assert st is JobState.COMPLETED
    assert (direct_calls, discovers, fetches) == (1, 2, 2)


async def test_kill_process_tree_and_subprocess_runner_orphan_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import sys

    if sys.platform == "win32":
        pytest.skip("POSIX process-group test")

    from app.services import subprocess_runner
    from app.services.subprocess_runner import SubprocessRunner, kill_process_tree, sanitized_env

    monkeypatch.setattr(subprocess_runner, "KILL_GRACE_SECONDS", 0.3)

    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    # 1. Parent spawns a long-lived grandchild and calls os._exit(3) (mimicking XScreenshotWorker chrome crash).
    pid_file = tmp_path / "gc1.pid"
    child_code = (
        "import os, subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"f = open({str(pid_file)!r}, 'w'); f.write(str(p.pid)); f.close(); "
        "os._exit(3)"
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        child_code,
        start_new_session=True,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    rc = await proc.wait()
    assert rc == 3 and proc.returncode == 3
    gc_pid = int(pid_file.read_text().strip())
    assert _pid_alive(gc_pid)  # Still alive right after parent exited!

    await kill_process_tree(proc)
    assert not _pid_alive(gc_pid)
    # Repeated call is a safe idempotent no-op.
    await kill_process_tree(proc)

    # 2. SubprocessRunner.run(): parent exits 0 while a grandchild holds stdout open -> timed_out=True, grandchild dead.
    pid_file2 = tmp_path / "gc2.pid"
    hold_pipe_code = (
        "import subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"f = open({str(pid_file2)!r}, 'w'); f.write(str(p.pid)); f.close(); "
        "print('hello', flush=True)"
    )
    res = await SubprocessRunner().run(
        [sys.executable, "-c", hold_pipe_code],
        cwd=tmp_path,
        env=sanitized_env(tmp_path),
        timeout=1.5,
    )
    gc_pid2 = int(pid_file2.read_text().strip())
    assert res.returncode == 0
    assert res.timed_out is True
    assert b"hello" in res.stdout
    assert not _pid_alive(gc_pid2)

    # 3. SubprocessRunner.run(): parent exits 0 while a grandchild with closed stdio stays alive -> grandchild reaped.
    pid_file3 = tmp_path / "gc3.pid"
    detached_io_code = (
        "import subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"f = open({str(pid_file3)!r}, 'w'); f.write(str(p.pid)); f.close(); "
        "print('done', flush=True)"
    )
    res3 = await SubprocessRunner().run(
        [sys.executable, "-c", detached_io_code],
        cwd=tmp_path,
        env=sanitized_env(tmp_path),
        timeout=3.0,
    )
    gc_pid3 = int(pid_file3.read_text().strip())
    assert res3.returncode == 0 and res3.timed_out is False
    assert not _pid_alive(gc_pid3)


async def test_open_validated_and_capture_x_post_block_symlinks_and_fifos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import sys

    from app.media import x_screenshot
    from app.media.x_screenshot import _PNG_MAGIC, _read_capture, capture_x_post
    from app.services.cleanup import _open_beneath
    from app.services.subprocess_runner import ProcessResult, SubprocessRunner

    # --- A. WorkspaceManager.open_validated & _open_beneath ---
    ws_mgr = WorkspaceManager(tmp_path / "jobs")
    job_id = "a" * 32
    ws = ws_mgr.create(job_id)
    sub = ws / "nested"
    sub.mkdir()
    media = sub / "clip.mp4"
    media.write_bytes(b"0123456789")

    # Happy path: nested regular file opens cleanly and reads exact bytes.
    fd = ws_mgr.open_validated(ws, media, expected_size=10)
    try:
        assert os.pread(fd, 10, 0) == b"0123456789"
    finally:
        os.close(fd)

    # Size mismatch rejected cleanly.
    with pytest.raises(BotError) as size_err:
        ws_mgr.open_validated(ws, media, expected_size=99)
    assert size_err.value.code is ErrorCode.MEDIA_INVALID

    if sys.platform != "win32":
        outside = tmp_path / "secrets"
        outside.mkdir()
        secret = outside / "bot_token"
        secret.write_bytes(b"SECRET1234")

        # 1. Final-component symlink rejected.
        file_link = ws / "tok.mp4"
        file_link.symlink_to(secret)
        with pytest.raises(BotError) as err1:
            ws_mgr.open_validated(ws, file_link, expected_size=10)
        assert err1.value.code is ErrorCode.MEDIA_INVALID

        # 2. Intermediate-directory symlink rejected by BOTH resolve_inside and atomic _open_beneath (TOCTOU safe).
        dir_link = ws / "swap"
        dir_link.symlink_to(outside)
        with pytest.raises(BotError) as err2:
            ws_mgr.open_validated(ws, dir_link / "bot_token", expected_size=10)
        assert err2.value.code is ErrorCode.MEDIA_INVALID
        with pytest.raises(OSError):
            _open_beneath(ws, Path("swap/bot_token"))

        # 3. Workspace-root symlink itself rejected by BOTH resolve_inside and _open_beneath.
        ws_link = tmp_path / "jobs" / ("b" * 32)
        ws_link.symlink_to(outside)
        with pytest.raises(BotError) as err3:
            ws_mgr.open_validated(ws_link, ws_link / "bot_token", expected_size=10)
        assert err3.value.code is ErrorCode.MEDIA_INVALID
        with pytest.raises(OSError):
            _open_beneath(tmp_path / "jobs", Path(("b" * 32) + "/bot_token"))

        # 4. Planted FIFO is rejected immediately without hanging (O_NONBLOCK + S_ISREG).
        fifo = ws / "pipe.mp4"
        os.mkfifo(fifo)
        with pytest.raises(BotError) as err4:
            ws_mgr.open_validated(ws, fifo, expected_size=0)
        assert err4.value.code is ErrorCode.MEDIA_INVALID
        # Even direct _open_beneath on a FIFO does not block!
        fifo_fd = _open_beneath(ws, Path("pipe.mp4"))
        os.close(fifo_fd)

        # --- B. _read_capture & one-shot capture_x_post ---
        cap_dir = tmp_path / "cap"
        cap_dir.mkdir()
        real_png = cap_dir / "ok.png"
        png_bytes = _PNG_MAGIC + b"\x00\x00\x00\rIHDRfake"
        real_png.write_bytes(png_bytes)
        assert _read_capture(real_png, 1024) == png_bytes

        # Non-PNG regular file rejected (defense-in-depth).
        not_png = cap_dir / "plain.png"
        not_png.write_bytes(b"not a png file")
        assert _read_capture(not_png, 1024) is None

        # Symlink to a valid PNG rejected.
        ext_png = outside / "real.png"
        ext_png.write_bytes(png_bytes)
        png_link = cap_dir / "link.png"
        png_link.symlink_to(ext_png)
        assert _read_capture(png_link, 1024) is None

        # Symlinked parent directory rejected.
        dir_sym = tmp_path / "cap_link"
        dir_sym.symlink_to(outside)
        assert _read_capture(dir_sym / "real.png", 1024) is None

        # Planted FIFO rejected immediately without hanging.
        cap_fifo = cap_dir / "fifo.png"
        os.mkfifo(cap_fifo)
        assert _read_capture(cap_fifo, 1024) is None

        # One-shot capture_x_post() refuses a symlink x-post.png planted by the child process.
        async def fake_run(self: SubprocessRunner, args: Any, *, cwd: Path, **kwargs: Any) -> ProcessResult:
            (cwd / x_screenshot._FILE_NAME).symlink_to(ext_png)
            return ProcessResult(returncode=0, stdout=b"", stderr=b"")

        monkeypatch.setattr(SubprocessRunner, "run", fake_run)
        assert (
            await capture_x_post("1234567890", ws, max_bytes=1_000_000, min_free_bytes=0, proxy=None, worker=None)
            is None
        )

        # One-shot capture_x_post() accepts a genuine regular PNG written by the child process.
        async def fake_run_ok(self: SubprocessRunner, args: Any, *, cwd: Path, **kwargs: Any) -> ProcessResult:
            (cwd / x_screenshot._FILE_NAME).write_bytes(png_bytes)
            return ProcessResult(returncode=0, stdout=b"", stderr=b"")

        monkeypatch.setattr(SubprocessRunner, "run", fake_run_ok)
        assert (
            await capture_x_post("1234567890", ws, max_bytes=1_000_000, min_free_bytes=0, proxy=None, worker=None)
            == png_bytes
        )


async def test_channel_post_auto_download_commands_and_admin_callbacks() -> None:
    from aiogram.types import Chat, Update

    from app.bot.middleware import ErrorBoundaryMiddleware
    from app.main import build_dispatcher

    chan_id = -100777888999
    db = MemoryDatabase()
    settings = Settings(
        _env_file=None,
        admin_user_ids="1",
        public_access=True,
        private_chat_only=False,
    )
    bot = FakeBot()
    notifier = TelegramNotifier(bot, db)  # type: ignore[arg-type]
    queue = JobQueue(db, max_queue_size=20, max_active_per_user=1, max_concurrent=1)  # type: ignore[arg-type]
    rl = RateLimiter(per_minute=6, per_day=20)
    ctx = AppContext(settings=settings, db=db, queue=queue, notifier=notifier, rate_limiter=rl)  # type: ignore[arg-type]

    # 1. AuthMiddleware: channel_post allowed in open mode (owner_id=chan_id, is_admin=False), blocked in DM-only/private/banned.
    def _chan_upd(text: str, msg_id: int, cid: int = chan_id) -> Update:
        return Update(
            update_id=msg_id,
            channel_post=Message(
                message_id=msg_id,
                date=datetime.now(UTC),
                chat=Chat(id=cid, type="channel", title="News", username="newschan"),
                text=text,
            ),
        )

    async def _capture(event: Any, data: dict[str, Any]) -> tuple[int, bool]:
        return data["owner_id"], data["is_admin"]

    mw_open = auth.AuthMiddleware([], admin_user_ids=[1], private_only=False, public_access=True, db=db)  # type: ignore[arg-type]
    mw_dm = auth.AuthMiddleware([], admin_user_ids=[1], private_only=True, public_access=True, db=db)  # type: ignore[arg-type]
    mw_priv = auth.AuthMiddleware([42], admin_user_ids=[1], private_only=False, public_access=False, db=db)  # type: ignore[arg-type]

    assert await mw_open(_capture, _chan_upd("hi", 1), {}) == (chan_id, False)
    assert await mw_dm(_capture, _chan_upd("hi", 2), {}) is None
    assert await mw_priv(_capture, _chan_upd("hi", 3), {}) is None

    # Channel banning works cleanly via negative channel id.
    await db.set_user_banned(chan_id, True)
    assert await mw_open(_capture, _chan_upd("hi", 4), {}) is None
    await db.set_user_banned(chan_id, False)

    # 2. Full aiogram Dispatcher routing for real Update(channel_post=...)!
    dp = build_dispatcher(settings, ctx)
    # Normal channel posts, non-supported URLs, and admin-only /stats are silently ignored (zero sends, zero jobs).
    for idx, text in enumerate(("Breaking news!", "https://example.com/article", "/stats"), start=10):
        await dp.feed_update(bot, _chan_upd(text, idx))  # type: ignore[arg-type]
    assert queue.waiting_count == 0
    assert bot.sent_messages == []

    # Supported link in a channel post auto-downloads and sends a SILENT status message replying to the post.
    x_url = "https://x.com/user/status/1234567890"
    await dp.feed_update(bot, _chan_upd(f"Watch this {x_url}", 20))  # type: ignore[arg-type]
    assert queue.waiting_count == 1
    job = next(iter(db.jobs.values()))
    assert job.owner_id == chan_id
    assert job.chat_id == chan_id
    assert job.origin_message_id == 20
    assert job.original_url == x_url
    assert bot.sent_messages[-1]["chat_id"] == chan_id
    assert bot.sent_messages[-1]["disable_notification"] is True
    assert bot.sent_messages[-1]["reply_parameters"].message_id == 20

    # /audio <link> in a channel post queues an audio_only job for the channel.
    tt_url = "https://www.tiktok.com/@u/video/7123456789"
    await dp.feed_update(bot, _chan_upd(f"/audio {tt_url}", 21))  # type: ignore[arg-type]
    assert queue.waiting_count == 2
    audio_job = next(j for j in db.jobs.values() if j.origin_message_id == 21)
    assert audio_job.audio_only is True and audio_job.owner_id == chan_id and audio_job.chat_id == chan_id

    # 3. Channel callbacks: non-admin subscribers are blocked; channel admins mutate channel settings & trigger follow-ups.
    member_roles = {555: "administrator", 666: "member"}

    class _RoleBot:
        async def get_chat_member(self, chat_id: int, user_id: int) -> Any:
            return SimpleNamespace(status=member_roles.get(user_id, "left"))

    chan_msg = _DummyMessage(user_id=chan_id, message_id=30)
    chan_msg.chat = SimpleNamespace(id=chan_id, type="channel")

    # Non-admin subscriber (666) cannot change channel settings or language.
    cq_sub = _DummyCallback(user_id=666, data="set:view:simple", message=chan_msg, cq_id="sub1")
    cq_sub.bot = _RoleBot()  # type: ignore[attr-defined]
    await callbacks.on_settings(cq_sub, ctx, owner_id=666)  # type: ignore[arg-type]
    assert cq_sub.answered[-1] == (messages.ACTION_NOT_ALLOWED, True)
    assert await db.get_post_view(chan_id) is PostView.DETAIL

    # Channel admin (555) updates channel settings & language — stored under chan_id, NOT 555!
    cq_adm = _DummyCallback(user_id=555, data="set:view:simple", message=chan_msg, cq_id="adm1")
    cq_adm.bot = _RoleBot()  # type: ignore[attr-defined]
    await callbacks.on_settings(cq_adm, ctx, owner_id=555)  # type: ignore[arg-type]
    assert await db.get_post_view(chan_id) is PostView.SIMPLE
    assert await db.get_post_view(555) is PostView.DETAIL

    cq_lang = _DummyCallback(user_id=555, data="lang:es:pick", message=chan_msg, cq_id="adm2")
    cq_lang.bot = _RoleBot()  # type: ignore[attr-defined]
    await callbacks.on_language(cq_lang, ctx, owner_id=555)  # type: ignore[arg-type]
    assert await db.get_language(chan_id) == "es"
    assert await db.get_language(555) is None

    # Channel caption button: subscriber blocked, channel admin enqueues caption_only job owned by chan_id.
    await db.transition(job.id, JobState.RUNNING)
    await db.transition(job.id, JobState.PREPARING, expected_count=1)
    await db.transition(job.id, JobState.UPLOADING)
    await db.record_delivery(job.id, 0, [0], "sent", [701])
    await db.transition(job.id, JobState.COMPLETED)

    cq_cap_sub = _DummyCallback(user_id=666, data=keyboards.CAPTION_PREFIX + job.id, message=chan_msg, cq_id="cap-s")
    cq_cap_sub.bot = _RoleBot()  # type: ignore[attr-defined]
    await callbacks.on_caption(cq_cap_sub, ctx, owner_id=666)  # type: ignore[arg-type]
    assert cq_cap_sub.answered[-1] == (messages.ACTION_NOT_ALLOWED, True)
    assert queue.waiting_count == 2

    cq_cap_adm = _DummyCallback(user_id=555, data=keyboards.CAPTION_PREFIX + job.id, message=chan_msg, cq_id="cap-a")
    cq_cap_adm.bot = _RoleBot()  # type: ignore[attr-defined]
    await callbacks.on_caption(cq_cap_adm, ctx, owner_id=555)  # type: ignore[arg-type]
    assert queue.waiting_count == 3
    cap_jobs = [j for j in db.jobs.values() if j.caption_only]
    assert len(cap_jobs) == 1 and cap_jobs[0].owner_id == chan_id and cap_jobs[0].chat_id == chan_id

    # 4. ErrorBoundaryMiddleware answers channel callback errors via alert instead of posting to the channel.
    eb = ErrorBoundaryMiddleware()
    err_cq = _DummyCallback(user_id=555, data="x", message=chan_msg, cq_id="err1")

    async def _boom(event: Any, data: dict[str, Any]) -> None:
        raise BotError(ErrorCode.INTERNAL_ERROR)

    sent_before = len(bot.sent_messages)
    await eb(_boom, SimpleNamespace(message=None, channel_post=None, callback_query=err_cq), {"bot": bot})  # type: ignore[arg-type]
    assert len(bot.sent_messages) == sent_before
    assert err_cq.answered[-1][1] is True


# ------------------------------------------------------------------ Inline mode
async def test_inline_mode_auth_query_staging_cache_and_carousel(tmp_path: Path) -> None:
    import uuid

    from app.bot import inline

    s_blank = Settings(_env_file=None, inline_cache_chat_id="")  # type: ignore[arg-type]
    assert s_blank.inline_cache_chat_id is None
    s_zero = Settings(
        _env_file=None,
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567",
        database_url="postgresql://grabbit:pw@127.0.0.1:5432/grabbit",
        inline_cache_chat_id=0,
    )
    with pytest.raises(ConfigError, match="INLINE_CACHE_CHAT_ID"):
        s_zero.validate_for_startup()

    staging_id = -1009876543210
    s = Settings(_env_file=None, inline_cache_chat_id=staging_id)
    assert s.inline_cache_chat_id == staging_id

    db = MemoryDatabase()
    await db.set_user_banned(888, True)
    mw_open = auth.AuthMiddleware([], admin_user_ids=[1], private_only=False, public_access=True, db=db)  # type: ignore[arg-type]
    mw_dm = auth.AuthMiddleware([], admin_user_ids=[1], private_only=True, public_access=True, db=db)  # type: ignore[arg-type]

    async def _ok(_ev: Any, data: dict[str, Any]) -> int:
        return data["owner_id"]

    iq_upd = SimpleNamespace(
        message=None,
        callback_query=None,
        inline_query=SimpleNamespace(from_user=SimpleNamespace(id=42, is_bot=False, username="u")),
    )
    iq_banned = SimpleNamespace(
        message=None,
        callback_query=None,
        inline_query=SimpleNamespace(from_user=SimpleNamespace(id=888, is_bot=False, username="b")),
    )
    cir_upd = SimpleNamespace(
        message=None,
        callback_query=None,
        inline_query=None,
        chosen_inline_result=SimpleNamespace(from_user=SimpleNamespace(id=42, is_bot=False, username="u")),
    )
    inl_cb_upd = SimpleNamespace(
        message=None,
        callback_query=SimpleNamespace(
            message=None,
            inline_message_id="inl_msg_1",
            from_user=SimpleNamespace(id=42, is_bot=False, username="u"),
        ),
    )
    assert await mw_open(_ok, iq_upd, {}) == 42
    assert await mw_open(_ok, cir_upd, {}) == 42
    assert await mw_open(_ok, inl_cb_upd, {}) == 42
    assert await mw_open(_ok, iq_banned, {}) is None
    assert await mw_dm(_ok, iq_upd, {}) is None

    # Inline query: empty, noise, uncached (with staging chat), uncached (without staging chat).
    class _DummyIQ:
        def __init__(self, query: str) -> None:
            self.query = query
            self.calls: list[tuple[list[Any], dict[str, Any]]] = []

        async def answer(self, results: list[Any], **kwargs: Any) -> bool:
            self.calls.append((results, kwargs))
            return True

    bot = FakeBot()
    ws = WorkspaceManager(tmp_path / "ws")
    targets: dict[str, Any] = {}
    notifier = TelegramNotifier(bot, db, inline_targets=targets)  # type: ignore[arg-type]
    deliverer = TelegramDeliverer(bot, db, s, ws, inline_targets=targets)  # type: ignore[arg-type]
    queue = JobQueue(db, max_queue_size=10, max_active_per_user=1, max_concurrent=1)  # type: ignore[arg-type]
    ctx = AppContext(
        settings=s,
        db=db,
        queue=queue,
        notifier=notifier,
        rate_limiter=RateLimiter(per_minute=2, per_day=10),
        workspaces=ws,
        inline_targets=targets,
    )  # type: ignore[arg-type]

    iq_empty = _DummyIQ("")
    await inline.on_inline_query(iq_empty, ctx, owner_id=42)  # type: ignore[arg-type]
    assert iq_empty.calls[0][0] == [] and iq_empty.calls[0][1]["button"] is not None

    iq_noise = _DummyIQ("not a link")
    await inline.on_inline_query(iq_noise, ctx, owner_id=42)  # type: ignore[arg-type]
    assert iq_noise.calls[0][0] == []

    tt_url = "https://www.tiktok.com/@u/video/7123456789"
    iq_new = _DummyIQ(tt_url)
    await inline.on_inline_query(iq_new, ctx, owner_id=42)  # type: ignore[arg-type]
    res_new = iq_new.calls[0][0][0]
    assert res_new.id.startswith(inline.INLINE_GRAB_PREFIX)
    assert res_new.reply_markup.inline_keyboard[0][0].callback_data == keyboards.INLINE_WAIT_DATA

    ctx_nocfg = AppContext(
        settings=Settings(_env_file=None, inline_cache_chat_id=None),
        db=db,
        queue=queue,
        notifier=notifier,
        workspaces=ws,
    )  # type: ignore[arg-type]
    iq_nocfg = _DummyIQ(tt_url)
    await inline.on_inline_query(iq_nocfg, ctx_nocfg, owner_id=42)  # type: ignore[arg-type]
    assert not iq_nocfg.calls[0][0][0].id.startswith(inline.INLINE_GRAB_PREFIX)

    # Choosing placeholder enqueues a staging job with origin_message_id=0 and populates targets atomically.
    cir_missing_id = SimpleNamespace(result_id=res_new.id, inline_message_id=None, query=tt_url)
    await inline.on_chosen_inline_result(cir_missing_id, bot, ctx, owner_id=42)  # type: ignore[arg-type]
    assert queue.waiting_count == 0

    cir = SimpleNamespace(result_id=res_new.id, inline_message_id="inl_msg_42", query=tt_url)
    await inline.on_chosen_inline_result(cir, bot, ctx, owner_id=42)  # type: ignore[arg-type]
    handle = queue.active_for(42)
    assert handle is not None
    assert handle.job.chat_id == staging_id
    assert handle.job.origin_message_id == 0
    assert handle.job.id in targets

    # End-to-end staging upload -> media_cache -> edit_message_media (no staging status messages, no reply_parameters).
    ext = FakeVideoExtractor()
    runner = JobRunner(settings=s, db=db, extractor=ext, deliverer=deliverer, notifier=notifier, workspaces=ws)  # type: ignore[arg-type]
    await runner.run(handle)
    assert bot.sent_messages == []
    assert bot.sent_videos[0]["chat_id"] == staging_id
    assert "reply_parameters" not in bot.sent_videos[0]
    assert bot.sent_videos[0]["reply_markup"] is None
    assert bot.edited_media[-1]["inline_message_id"] == "inl_msg_42"
    assert bot.edited_media[-1]["media"].media.startswith("fid_vid_")
    assert handle.job.id not in targets
    assert bot.edited_messages == []

    # Cached inline query returns video directly with zero staging needed.
    iq_cached = _DummyIQ(tt_url)
    await inline.on_inline_query(iq_cached, ctx, owner_id=42)  # type: ignore[arg-type]
    cached_res = iq_cached.calls[0][0][0]
    assert cached_res.type == "video"
    assert cached_res.video_file_id.startswith("fid_vid_")

    # Cached hit through JobRunner edits inline message directly without uploading to staging channel.
    sent_before = len(bot.sent_videos)
    j_hit = db.new_job_record(
        job_id="a" * 32,
        owner_id=42,
        chat_id=staging_id,
        origin_message_id=0,
        original_url=tt_url,
        platform=Platform.TIKTOK,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
        request_key="inline:inl_hit",
    )
    v_tt = validate_url(tt_url)
    targets[j_hit.id] = inline.InlineTarget(inline_message_id="inl_hit", post_id=v_tt.post_id)
    assert await db.reserve_job(j_hit, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    await runner.run(
        JobHandle(
            job=j_hit,
            request=ExtractionRequest(
                job_id=uuid.UUID(j_hit.id),
                owner_id=42,
                chat_id=staging_id,
                origin_message_id=0,
                original_url=tt_url,
                extraction_url=v_tt.extraction_url,
                platform=v_tt.platform,
                delivery_mode=DeliveryMode.MEDIA,
            ),
            validated=v_tt,
        )
    )
    assert len(bot.sent_videos) == sent_before
    assert bot.edited_media[-1]["inline_message_id"] == "inl_hit"

    # Mixed carousel (photo -> video) inline query + Prev/Next navigation callback.
    ig_post_id = "C1234567890"
    ig_url = f"https://www.instagram.com/p/{ig_post_id}/"
    await db.put_media_cache(
        CachedPost(
            platform=Platform.INSTAGRAM,
            post_id=ig_post_id,
            delivery_mode=DeliveryMode.MEDIA,
            expected_count=2,
            items=[
                CachedMediaItem(position=0, kind=ItemKind.PHOTO, send_as="photo", file_id="fid_p0"),
                CachedMediaItem(
                    position=1, kind=ItemKind.VIDEO, send_as="video", file_id="fid_v1", width=720, height=1280
                ),
            ],
        ),
        ttl_seconds=3600,
    )
    iq_car = _DummyIQ(ig_url)
    await inline.on_inline_query(iq_car, ctx, owner_id=42)  # type: ignore[arg-type]
    car_res = iq_car.calls[0][0][0]
    assert car_res.type == "photo"
    next_cb = car_res.reply_markup.inline_keyboard[0][-1].callback_data
    cq_nav = _DummyCallback(user_id=77, data=next_cb, message=None, cq_id="nav1")
    cq_nav.inline_message_id = "inl_car_1"  # type: ignore[attr-defined]
    await callbacks.on_inline_nav(cq_nav, bot, ctx)  # type: ignore[arg-type]
    assert bot.edited_media[-1]["inline_message_id"] == "inl_car_1"
    assert bot.edited_media[-1]["media"].type == "video"
    assert bot.edited_media[-1]["media"].media == "fid_v1"
    assert cq_nav.answered[-1] == (None, False)

    # Malformed nav data returns expired toast.
    cq_bad = _DummyCallback(user_id=77, data="inl:bad", message=None, cq_id="nav2")
    cq_bad.inline_message_id = "inl_car_1"  # type: ignore[attr-defined]
    await callbacks.on_inline_nav(cq_bad, bot, ctx)  # type: ignore[arg-type]
    assert cq_bad.answered[-1][0] == messages.ACTION_EXPIRED

    # Failed inline job edits placeholder text instead of leaving "Grabbing media..." forever.
    class _FailExtractor(FakeVideoExtractor):
        async def discover(self, request: Any, workspace: Path, deadline: Any) -> Any:
            raise BotError(ErrorCode.NOT_FOUND_OR_EXPIRED)

    fail_url = "https://www.tiktok.com/@u/video/9999999999"
    v_fail = validate_url(fail_url)
    j_fail = db.new_job_record(
        job_id="b" * 32,
        owner_id=42,
        chat_id=staging_id,
        origin_message_id=0,
        original_url=fail_url,
        platform=Platform.TIKTOK,
        delivery_mode=DeliveryMode.MEDIA,
        ttl_hours=24,
        request_key="inline:inl_fail",
    )
    targets[j_fail.id] = inline.InlineTarget(inline_message_id="inl_fail", post_id=v_fail.post_id)
    assert await db.reserve_job(j_fail, max_active_per_user=None) is ReserveOutcome.ACCEPTED
    fail_runner = JobRunner(
        settings=s, db=db, extractor=_FailExtractor(), deliverer=deliverer, notifier=notifier, workspaces=ws  # type: ignore[arg-type]
    )
    await fail_runner.run(
        JobHandle(
            job=j_fail,
            request=ExtractionRequest(
                job_id=uuid.UUID(j_fail.id),
                owner_id=42,
                chat_id=staging_id,
                origin_message_id=0,
                original_url=fail_url,
                extraction_url=v_fail.extraction_url,
                platform=v_fail.platform,
                delivery_mode=DeliveryMode.MEDIA,
            ),
            validated=v_fail,
        )
    )
    assert bot.edited_messages[-1]["inline_message_id"] == "inl_fail"
    assert "couldn't find that post" in bot.edited_messages[-1]["text"].lower()
    assert j_fail.id not in targets
