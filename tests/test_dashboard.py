"""Regression checks for activity routing and private dashboard access."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.types import Chat, Message, Update, User
from aiohttp import encode_basic_auth
from aiohttp.test_utils import TestClient, TestServer

from app.bot.context import AppContext
from app.bot.notifier import TelegramNotifier
from app.config import Settings
from app.core.contracts import Platform
from app.core.errors import ConfigError
from app.core.job_queue import JobQueue
from app.core.rate_limit import RateLimiter
from app.dashboard import create_app
from app.main import build_dispatcher
from app.storage.db import ActivityReport, ActivityTotals, Database
from tests.fakes import FakeBot, MemoryDatabase


async def test_activity_records_authorized_messages_before_download(monkeypatch: pytest.MonkeyPatch) -> None:
    db = MemoryDatabase()
    record = AsyncMock()
    monkeypatch.setattr(db, "record_activity", record, raising=False)
    send = AsyncMock()
    monkeypatch.setattr(Bot, "__call__", send)
    settings = Settings(_env_file=None, public_access=False, allowed_user_ids=[42], admin_user_ids=[100])
    queue = JobQueue(db, max_queue_size=20, max_active_per_user=1, max_concurrent=1)
    ctx = AppContext(
        settings=settings,
        db=db,
        queue=queue,
        notifier=TelegramNotifier(FakeBot(), db),
        rate_limiter=RateLimiter(per_minute=1, per_day=1),
    )
    dispatcher = build_dispatcher(settings, ctx)
    now = datetime.now(UTC)

    async def feed(message_id: int, *, user_id: int = 42, **content: str) -> None:
        await dispatcher.feed_update(
            bot,
            Update(
                update_id=message_id,
                message=Message(
                    message_id=message_id,
                    date=now,
                    chat=Chat(id=user_id, type="private"),
                    from_user=User(id=user_id, is_bot=False, first_name="Tester"),
                    **content,
                ),
            ),
        )

    async with Bot("12345:test-token").context() as bot:
        await feed(1, text="/start")
        await feed(2, user_id=7, text="/start")
        await feed(3, text="/audio https://vm.tiktok.com/AbCdE/")
        await feed(4, caption="https://x.com/u/status/123456 https://instagram.com/reel/AbCdE/ https://example.com/")
        await feed(5, text="https://example.com/")
        record.side_effect = RuntimeError()
        send.reset_mock()
        await feed(6, text="/start")

    assert [(call.kwargs["message_id"], dict(call.kwargs["counts"])) for call in record.await_args_list] == [
        (1, {"start": 1}),
        (3, {"tiktok": 1}),
        (4, {"x": 1, "instagram": 1}),
        (6, {"start": 1}),
    ]
    assert all(call.kwargs["user_id"] == 42 for call in record.await_args_list)
    assert queue.waiting_count == 1  # The rate-limited submission was recorded without creating jobs.
    send.assert_awaited_once()
    assert send.await_args.args[0].chat_id == 42  # /start still replied after the write failed.


async def test_dashboard_requires_password_and_filters_by_utc_day() -> None:
    db = AsyncMock(spec=Database)
    db.get_activity.return_value = ActivityReport(
        ActivityTotals(starts=5, start_users=3, links=11, link_users=4),
        {},
        {Platform.X: ActivityTotals(links=8, link_users=3)},
        None,
    )
    with pytest.raises(ConfigError, match="DASHBOARD_PASSWORD"):
        create_app(db, password="")

    password = "test-dashboard-password"
    async with TestClient(TestServer(create_app(db, password=password))) as client:
        response = await client.get("/?days=30")
        assert response.status == 401
        assert response.headers["WWW-Authenticate"].startswith("Basic ")
        denied = await client.get("/", headers={"Authorization": encode_basic_auth("other", password)})
        assert denied.status == 401
        db.get_activity.assert_not_awaited()

        headers = {"Authorization": encode_basic_auth("admin", password)}
        invalid = await client.get("/?days=0", headers=headers)
        assert invalid.status == 400
        db.get_activity.assert_not_awaited()

        response = await client.get("/?days=30", headers=headers)
        assert response.status == 200
        assert response.headers["Cache-Control"] == "no-store"
        html = await response.text()
        assert '<a href="?days=30" aria-current="page">Last 30 days</a>' in html
        assert "Supported links sent</span><strong>11</strong>" in html
        assert '<th scope="row">X</th><td>3</td><td>8</td>' in html
        window = db.get_activity.await_args.kwargs
        assert window["start"].tzinfo is UTC
        assert window["start"].hour == 0
        assert window["end"].date() - window["start"].date() == timedelta(days=29)
