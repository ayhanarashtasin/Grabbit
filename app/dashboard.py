"""Read-only web dashboard for Grabbit activity and Telegram usernames."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from html import escape
from pathlib import Path
from string import Template

import asyncpg
from aiohttp import web

from app.config import Settings
from app.core.contracts import Platform
from app.core.errors import ConfigError
from app.logging_setup import log_event, setup_logging
from app.storage.db import ActivityReport, ActivityTotals, Database

log = logging.getLogger(__name__)
WINDOWS = {"1": "Today", "7": "Last 7 days", "30": "Last 30 days"}
PLATFORMS = {Platform.X: "X", Platform.INSTAGRAM: "Instagram", Platform.TIKTOK: "TikTok"}
USERNAME_PAGE_SIZE = 100
HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
}


def _trend(report: ActivityReport, days: list[date]) -> str:
    daily = [report.by_day.get(day, ActivityTotals()) for day in days]
    peak = max(max(counts.starts, counts.links) for counts in daily)
    if not peak:
        return '<p class="empty">No activity recorded for this period.</p>'

    bars = []
    for day, counts in zip(days, daily, strict=True):
        starts = 100 * counts.starts / peak
        links = 100 * counts.links / peak
        label = f"{day:%d %b}: {counts.starts:,} starts, {counts.links:,} links"
        bars.append(
            f'<li><svg viewBox="0 0 40 100" preserveAspectRatio="none" role="img" aria-label="{label}">'
            f"<title>{label}</title>"
            f'<rect class="starts" x="2" y="{100 - starts:.4f}" width="17" height="{starts:.4f}"/>'
            f'<rect class="links" x="21" y="{100 - links:.4f}" width="17" height="{links:.4f}"/>'
            "</svg></li>"
        )
    end_label = f"<span>{days[-1]:%d %b}</span>" if len(days) > 1 else ""
    return f'<ol class="bars">{"".join(bars)}</ol><div class="axis"><span>{days[0]:%d %b}</span>{end_label}</div>'


def _username_list(usernames: list[str] | None, *, page: int, window: str) -> str:
    if usernames is None:
        return '<p class="empty">Usernames are temporarily unavailable.</p>'

    items = "".join(f"<li>@{escape(username)}</li>" for username in usernames[:USERNAME_PAGE_SIZE])
    content = f'<ul class="usernames">{items}</ul>' if items else '<p class="empty">No usernames on this page.</p>'
    links = []
    if page > 1:
        links.append(f'<a href="?days={window}&amp;users_page={page - 1}#telegram-usernames">Previous</a>')
    if len(usernames) > USERNAME_PAGE_SIZE:
        links.append(f'<a href="?days={window}&amp;users_page={page + 1}#telegram-usernames">Next</a>')
    if links:
        content += (
            f'<nav class="username-pages" aria-label="Username pages">'
            f'<span>Page {page}</span>{"".join(links)}</nav>'
        )
    return content


def _render(
    template: Template,
    report: ActivityReport,
    *,
    first_day: date,
    window: str,
    usernames: list[str] | None,
    username_page: int,
) -> str:
    days = [first_day + timedelta(days=offset) for offset in range(int(window))]
    date_range = f"{first_day:%d %b %Y}"
    if len(days) > 1:
        date_range += f" – {days[-1]:%d %b %Y}"
    totals = report.totals
    filters = []
    for key, label in WINDOWS.items():
        current = ' aria-current="page"' if key == window else ""
        filters.append(f'<a href="?days={key}"{current}>{label}</a>')
    platforms = []
    for platform, label in PLATFORMS.items():
        counts = report.by_platform.get(platform, ActivityTotals())
        platforms.append(
            f'<tr><th scope="row">{label}</th><td>{counts.link_users:,}</td><td>{counts.links:,}</td></tr>'
        )
    tracking = "Tracking will start when the updated Grabbit bot is deployed."
    if report.tracking_since:
        tracking = f"Tracking began {report.tracking_since.astimezone(UTC):%d %b %Y at %H:%M UTC}."

    return template.substitute(
        filters="".join(filters),
        date_range=date_range,
        starts=f"{totals.starts:,}",
        start_users=f"{totals.start_users:,}",
        links=f"{totals.links:,}",
        link_users=f"{totals.link_users:,}",
        trend=_trend(report, days),
        platforms="".join(platforms),
        tracking=tracking,
        usernames=_username_list(usernames, page=username_page, window=window),
    )


def create_app(db: Database) -> web.Application:
    template = Template(Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8"))
    app = web.Application()

    async def database_context(_app: web.Application) -> AsyncIterator[None]:
        await db.connect()
        try:
            yield
        finally:
            await db.close()

    async def activity(request: web.Request) -> web.Response:
        window = request.query.get("days", "7")
        if window not in WINDOWS:
            raise web.HTTPBadRequest(text="Use days=1, 7, or 30.", headers=HEADERS)
        page = request.query.get("users_page", "1")
        if not (page.isascii() and page.isdecimal() and len(page) <= 10) or int(page) < 1:
            raise web.HTTPBadRequest(text="Use a positive integer for users_page.", headers=HEADERS)
        username_page = int(page)

        now = datetime.now(UTC)
        start = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=int(window) - 1)
        try:
            async with asyncio.timeout(5.0):
                report = await db.get_activity(start=start, end=now)
        except asyncpg.UndefinedTableError:
            report = ActivityReport(ActivityTotals(), {}, {}, None)
        except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
            log_event(log, logging.WARNING, "dashboard query failed", error_type=type(exc).__name__)
            raise web.HTTPServiceUnavailable(
                text="Activity data is temporarily unavailable.", headers=HEADERS
            ) from None

        usernames = None
        try:
            async with asyncio.timeout(5.0):
                usernames = await db.list_usernames(
                    limit=USERNAME_PAGE_SIZE + 1, offset=(username_page - 1) * USERNAME_PAGE_SIZE
                )
        except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
            log_event(log, logging.WARNING, "dashboard username query failed", error_type=type(exc).__name__)

        return web.Response(
            text=_render(
                template,
                report,
                first_day=start.date(),
                window=window,
                usernames=usernames,
                username_page=username_page,
            ),
            content_type="text/html",
            headers=HEADERS,
        )

    app.cleanup_ctx.append(database_context)
    app.router.add_get("/", activity)
    return app


def main() -> None:
    settings = Settings()
    setup_logging(settings.log_level)
    try:
        db = Database(settings.resolved_database_url(), min_size=1, max_size=4)
        app = create_app(db)
        web.run_app(app, host="127.0.0.1", port=settings.dashboard_port, access_log=None)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
    except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
        log_event(log, logging.ERROR, "dashboard startup failed", error_type=type(exc).__name__)
        raise SystemExit("Check DATABASE_URL and whether DASHBOARD_PORT is available.") from None


if __name__ == "__main__":
    main()
