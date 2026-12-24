"""Capture X's public embed or render a caption image for eligible sensitive posts.

Two ways to run the browser, both outside the bot process with no bot secrets and a private temporary home:

* `XScreenshotWorker` (default): one long-lived renderer process keeps Chrome warm and gives every post a fresh,
  isolated browser context. Starting Python, Playwright's driver and Chrome costs seconds on a busy host, and every X
  job used to pay it. The worker is started on demand, recycled after a number of renders, stopped when idle, and
  killed and restarted if it stops answering.
* `capture_x_post(..., worker=None)`: the original one-shot process per post (`X_SCREENSHOT_WARM=false`).

Both run the same `_render`: the same request allowlist, identity checks, timeouts and output.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urljoin, urlsplit

import aiohttp

from app.core.errors import BotError
from app.core.net_guard import PinnedResolver
from app.logging_setup import log_event
from app.services.subprocess_runner import (
    IS_WINDOWS,
    SubprocessRunner,
    _dir_size,
    _limit_child,
    kill_process_tree,
    sanitized_env,
)

if TYPE_CHECKING:
    from playwright.async_api import Browser, Playwright, Route

log = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[2]
_POST_ID = re.compile(r"[0-9]{5,25}")
_USERNAME = re.compile(r"[A-Za-z0-9_]{1,15}")
_EMBED_HOST = "platform.twitter.com"
_EMBED_ORIGIN = f"https://{_EMBED_HOST}"
_EMBED_PATH = "/embed/Tweet.html"
_DATA_HOST = "cdn.syndication.twimg.com"
_DATA_PATH = "/tweet-result"
_MAX_RESOURCE_BYTES = 4_000_000
_MAX_SCREENSHOT_BYTES = 8_000_000
_MAX_HEIGHT = 24_000
_MAX_CAPTION_CHARS = 25_000
_VIEWPORT = {"width": 550, "height": 768}
_FILE_NAME = "x-post.png"
# The browser itself has no DNS: every request is routed through the restricted HTTP client.
_BASE_LAUNCH_OPTIONS = {"chromium_sandbox": True, "args": ["--host-resolver-rules=MAP * ~NOTFOUND"]}
_LAUNCH_OPTIONS = {"channel": "chrome", **_BASE_LAUNCH_OPTIONS}


def _browser_env_extra(home: Path) -> dict[str, str]:
    """Non-secret paths the sandboxed browser child needs to find Chrome or Playwright's Chromium."""
    extra: dict[str, str] = {"PYTHONPATH": str(_ROOT)}
    pw_path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if pw_path:
        extra["PLAYWRIGHT_BROWSERS_PATH"] = pw_path
    else:
        default_pw = (
            (Path(os.environ["LOCALAPPDATA"]) / "ms-playwright")
            if (IS_WINDOWS and os.environ.get("LOCALAPPDATA"))
            else (Path.home() / ".cache" / "ms-playwright")
        )
        if default_pw.is_dir():
            extra["PLAYWRIGHT_BROWSERS_PATH"] = str(default_pw)
    if IS_WINDOWS:
        for key in ("PROGRAMFILES", "PROGRAMFILES(X86)"):
            if key in os.environ:
                extra[key] = os.environ[key]
        # Chrome 136+ refuses --remote-debugging-pipe unless %USERPROFILE%\AppData\Local exists
        # and --user-data-dir (under %TEMP%) is distinct from the default profile directory.
        user_dir = home / "user"
        local_app = user_dir / "AppData" / "Local"
        tmp_dir = home / "tmp"
        local_app.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(exist_ok=True)
        extra.update(
            USERPROFILE=str(user_dir),
            LOCALAPPDATA=str(local_app),
            TEMP=str(tmp_dir),
            TMP=str(tmp_dir),
        )
    else:
        (home / ".config").mkdir(exist_ok=True)
    return extra


async def _launch_browser(playwright: Playwright, *, timeout: int) -> Browser:
    """Prefer system Chrome when installed; otherwise fall back to Playwright's bundled Chromium."""
    try:
        return await playwright.chromium.launch(**_LAUNCH_OPTIONS, timeout=timeout)
    except Exception:
        return await playwright.chromium.launch(**_BASE_LAUNCH_OPTIONS, timeout=timeout)


# --- warm worker -----------------------------------------------------------------------------------------------
_SERVE_FLAG = "--serve"
_WORKER_LAUNCH_TIMEOUT_MS = 20_000
_WORKER_RENDER_TIMEOUT = 20.0  # inside the worker; the parent waits a little longer before declaring it hung
_REQUEST_LINE_LIMIT = 4096
_REPLY_LINE_LIMIT = 65_536
_OUT_NAME = re.compile(r"[0-9]{1,16}\.png")
_STATUSES = frozenset({"ok", "unavailable", "error", "timeout"})
_MAX_WORKER_DIR_BYTES = 64_000_000  # same budget as a one-shot render, including Chrome's temporary profile
_START_BACKOFF_SECONDS = 60.0  # after a failed start, do not retry on every X job
_JANITOR_INTERVAL = 2.0
_STOP_GRACE_SECONDS = 3.0
# Embed scripts are immutable, content-hashed files (e.g. embed.runtime.3b19346e5d08b0b5.js).
_HASHED_SCRIPT = re.compile(r"\.[0-9a-f]{8,}\.js")

type _Resource = tuple[bytes, str | None, dict[str, str]]


class _EmbedScripts(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.sources: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script" and len(self.sources) < 6 and (src := dict(attrs).get("src")):
            self.sources.append(src)


async def capture_x_post(
    post_id: str,
    workspace: Path,
    *,
    max_bytes: int,
    min_free_bytes: int,
    proxy: str | None,
    worker: XScreenshotWorker | None = None,
) -> bytes | None:
    """Render the post in a browser that runs outside the bot process, with no bot secrets or reusable profile."""
    if not _POST_ID.fullmatch(post_id) or max_bytes <= 0:
        return None
    if worker is not None:
        return await worker.capture(post_id, max_bytes=max_bytes)
    # Chromium's Unix socket has a short path limit; job workspaces include a full UUID.
    temp_root = "/tmp" if os.name == "posix" else workspace  # noqa: S108 - creates a private child below.
    with TemporaryDirectory(dir=temp_root, prefix="tmd-x-") as temp:
        home = Path(temp)
        result = await SubprocessRunner().run(
            [sys.executable, "-m", "app.media.x_screenshot", post_id],
            cwd=home,
            env=sanitized_env(home, proxy=proxy, extra=_browser_env_extra(home)),
            timeout=22,
            watch_dir=home,
            max_dir_bytes=64_000_000,
            min_free_bytes=min_free_bytes,
            max_stdout=4096,
            max_stderr=4096,
        )
        if result.returncode != 0 or result.timed_out or result.killed_for_budget:
            log_event(log, logging.INFO, "X screenshot unavailable", timed_out=result.timed_out)
            return None
        data = _read_capture(home / _FILE_NAME, min(max_bytes, _MAX_SCREENSHOT_BYTES))
        if data is None:
            log_event(log, logging.INFO, "X screenshot unavailable", timed_out=False)
            return None
        return data


def _allowed_request(url: str, method: str, resource: str, post_id: str) -> bool:
    parts = urlsplit(url)
    if method != "GET" or parts.scheme != "https" or parts.username is not None or parts.port not in (None, 443):
        return False
    host, path = parts.hostname, parts.path
    if host == _EMBED_HOST and resource == "script":
        return path.startswith("/embed/") and path.endswith(".js")
    if (host, path, resource) == (_EMBED_HOST, _EMBED_PATH, "document") or (
        (host, path) == (_DATA_HOST, _DATA_PATH) and resource in {"xhr", "fetch"}
    ):
        return parse_qs(parts.query).get("id") == [post_id]
    if resource == "image":
        return (host == "pbs.twimg.com" and path.startswith("/profile_images/")) or (
            host in {"abs.twimg.com", "abs-0.twimg.com"} and path.startswith("/emoji/")
        )
    return False


def _cacheable_script(url: str) -> bool:
    """Only the embed's content-hashed script files may be reused between renders."""
    parts = urlsplit(url)
    return (
        parts.scheme == "https"
        and parts.hostname == _EMBED_HOST
        and parts.port is None
        and parts.username is None
        and not parts.query
        and parts.path.startswith("/embed/")
        and bool(_HASHED_SCRIPT.search(parts.path))
        and parts.path.endswith(".js")
    )


class _ScriptCache:
    """Small LRU of embed scripts for the warm worker. A changed embed release has new file names, so it misses."""

    def __init__(self, *, max_entries: int = 16, max_bytes: int = 8_000_000) -> None:
        self._items: OrderedDict[str, _Resource] = OrderedDict()
        self._bytes = 0
        self._max_entries = max_entries
        self._max_bytes = max_bytes

    def get(self, url: str) -> _Resource | None:
        item = self._items.get(url)
        if item is not None:
            self._items.move_to_end(url)
        return item

    def put(self, url: str, resource: _Resource) -> None:
        size = len(resource[0])
        if url in self._items or size > self._max_bytes or not _cacheable_script(url):
            return
        self._items[url] = resource
        self._bytes += size
        while len(self._items) > self._max_entries or self._bytes > self._max_bytes:
            _url, (body, _type, _cors) = self._items.popitem(last=False)
            self._bytes -= len(body)


async def _cached_script(
    scripts: _ScriptCache | None, url: str, fetch: Callable[[str], Awaitable[_Resource | None]]
) -> _Resource | None:
    if scripts is not None and (hit := scripts.get(url)) is not None:
        return hit
    resource = await fetch(url)
    if resource is not None and scripts is not None:
        scripts.put(url, resource)
    return resource


def _post_username(payload: object, post_id: str) -> str | None:
    if not isinstance(payload, dict) or payload.get("id_str") != post_id:
        return None
    user = payload.get("user")
    if not isinstance(user, dict) or user.get("protected"):
        return None
    handle = user.get("screen_name")
    return handle if isinstance(handle, str) and _USERNAME.fullmatch(handle) else None


def _public_sensitive_caption(payload: object, post_id: str) -> tuple[str, str] | None:
    from app.extractors.fast_api import parse_fxtwitter

    if not isinstance(payload, dict):
        return None
    post = payload.get("tweet")
    if not isinstance(post, dict) or post.get("possibly_sensitive") is not True:
        return None
    author = post.get("author")
    if not isinstance(author, dict) or author.get("protected") is not False:
        return None
    if any(entry.get("withheld") or entry.get("withheld_in_countries") for entry in (post, author)):
        return None
    handle, text = author.get("screen_name"), post.get("text")
    if not isinstance(handle, str) or not _USERNAME.fullmatch(handle):
        return None
    if not isinstance(text, str) or len(text) > _MAX_CAPTION_CHARS or not text.strip():
        return None
    verified = parse_fxtwitter(payload, post_id)
    return (handle, text) if verified and verified.items else None


def _public_sensitive_caption_vx(payload: object, post_id: str) -> tuple[str, str] | None:
    from app.extractors.fast_api import parse_vxtwitter

    if not isinstance(payload, dict) or payload.get("possibly_sensitive") is not True:
        return None
    if payload.get("withheld") or payload.get("withheld_in_countries"):
        return None
    handle, text = payload.get("user_screen_name"), payload.get("text")
    if not isinstance(handle, str) or not _USERNAME.fullmatch(handle):
        return None
    if not isinstance(text, str) or len(text) > _MAX_CAPTION_CHARS or not text.strip():
        return None
    verified = parse_vxtwitter(payload, post_id)
    return (handle, text) if verified and verified.items else None


def _decode_json(resource: _Resource | None) -> object | None:
    if resource is None:
        return None
    try:
        return json.loads(resource[0])
    except ValueError:
        return None


async def _fetch_sensitive_caption(
    post_id: str,
    fetch: Callable[..., Awaitable[_Resource | None]],
    *,
    hedge_delay: float = 0.5,
) -> tuple[str, str] | None:
    """Fetch a public sensitive post's caption, trying FxTwitter first and hedging with VxTwitter."""
    from app.extractors.fast_api import DEFAULT_USER_AGENT, FXTWITTER_BASE, VXTWITTER_BASE

    headers = {"Accept": "application/json", "User-Agent": DEFAULT_USER_AGENT}
    fx_task: asyncio.Task[_Resource | None] = asyncio.create_task(
        fetch(f"{FXTWITTER_BASE}/i/status/{post_id}", headers=headers)
    )
    vx_task: asyncio.Task[_Resource | None] | None = None
    try:
        done, _ = await asyncio.wait({fx_task}, timeout=max(0.0, hedge_delay))
        if fx_task in done:
            caption = _public_sensitive_caption(_decode_json(fx_task.result()), post_id)
            if caption is not None:
                return caption
            vx_res = await fetch(f"{VXTWITTER_BASE}/i/status/{post_id}", headers=headers)
            return _public_sensitive_caption_vx(_decode_json(vx_res), post_id)

        vx_task = asyncio.create_task(fetch(f"{VXTWITTER_BASE}/i/status/{post_id}", headers=headers))
        pending: set[asyncio.Task[_Resource | None]] = {fx_task, vx_task}
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                payload = _decode_json(task.result())
                caption = (
                    _public_sensitive_caption(payload, post_id)
                    if task is fx_task
                    else _public_sensitive_caption_vx(payload, post_id)
                )
                if caption is not None:
                    return caption
        return None
    finally:
        for task in (fx_task, vx_task):
            if task is not None and not task.done():
                task.cancel()
        for task in (fx_task, vx_task):
            if task is not None:
                with suppress(asyncio.CancelledError, Exception):
                    await task


async def _render_caption(browser: Browser, output: Path, handle: str, text: str) -> bool:
    page = await browser.new_page(viewport=_VIEWPORT, offline=True, java_script_enabled=False, accept_downloads=False)
    try:
        await page.set_content(
            f"""<!doctype html>
            <meta charset="utf-8">
            <style>
                body {{ margin: 0; font: 20px/1.4 Arial, sans-serif; }}
                main {{ padding: 16px; background: #15202b; color: #f7f9f9; }}
                header {{ margin-bottom: 10px; font-weight: bold; overflow-wrap: anywhere; }}
                small {{ font-weight: normal; color: #a8b7c4; }}
                p {{ margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; }}
            </style>
            <main>
                <header>@{escape(handle)} <small>· X post caption</small></header>
                <p dir="auto">{escape(text)}</p>
            </main>""",
            timeout=4000,
        )
        card = page.locator("main")
        bounds = await card.bounding_box(timeout=4000)
        if bounds is None or not 0 < bounds["height"] <= _MAX_HEIGHT:
            return False
        await card.screenshot(path=output, scale="css", timeout=4000)
        return True
    finally:
        await page.close()  # closes the page's own context: a shared browser keeps nothing between posts


def _http_session(*, limit: int) -> aiohttp.ClientSession:
    proxy = os.environ.get("HTTPS_PROXY")
    connector = aiohttp.TCPConnector(resolver=None if proxy else PinnedResolver(), limit=limit)
    return aiohttp.ClientSession(
        connector=connector, cookie_jar=aiohttp.DummyCookieJar(), timeout=aiohttp.ClientTimeout(total=5)
    )


async def _render(
    post_id: str,
    output: Path,
    *,
    http: aiohttp.ClientSession,
    get_browser: Callable[[], Awaitable[Browser]],
    scripts: _ScriptCache | None = None,
) -> bool:
    from playwright.async_api import Error, TimeoutError

    if not _POST_ID.fullmatch(post_id):
        return False
    embed_url = f"{_EMBED_ORIGIN}{_EMBED_PATH}?id={post_id}&hideCard=true&hideThread=true&dnt=true&lang=en&theme=dark"
    embed_author: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
    proxy = os.environ.get("HTTPS_PROXY")
    async with asyncio.TaskGroup() as prefetch:

        async def fetch(url: str, *, headers: dict[str, str] | None = None) -> _Resource | None:
            try:
                async with http.get(
                    url,
                    headers=headers if headers is not None else {"Origin": _EMBED_ORIGIN},
                    proxy=proxy,
                    allow_redirects=False,
                ) as response:
                    if response.status != 200:
                        return None
                    data = bytearray()
                    async for chunk in response.content.iter_chunked(65536):
                        if len(data) + len(chunk) > _MAX_RESOURCE_BYTES:
                            return None
                        data.extend(chunk)
                    cors = {
                        header: response.headers[header]
                        for header in ("Access-Control-Allow-Origin", "Access-Control-Allow-Credentials")
                        if header in response.headers
                    }
                    return bytes(data), response.headers.get("Content-Type"), cors
            except (aiohttp.ClientError, OSError, ValueError, BotError):
                return None

        async def fetch_script(url: str) -> _Resource | None:
            return await _cached_script(scripts, url, fetch)

        prefetched: dict[str, asyncio.Task[_Resource | None]] = {}

        async def fetch_embed() -> _Resource | None:
            resource = await fetch(embed_url)
            if resource is not None:
                found = _EmbedScripts()
                with suppress(AssertionError):  # An unparseable head still works through Chrome's requests.
                    found.feed(resource[0][:65536].decode("utf-8", errors="replace"))
                for src in found.sources:
                    with suppress(ValueError):
                        url = urljoin(embed_url, src)
                        if url not in prefetched and _allowed_request(url, "GET", "script", post_id):
                            prefetched[url] = prefetch.create_task(fetch_script(url))
            return resource

        # Fetch the embed and its entry scripts concurrently while the browser gets ready.
        prefetched[embed_url] = prefetch.create_task(fetch_embed())

        async def respond(route: Route) -> None:
            request = route.request
            try:
                if _allowed_request(request.url, request.method, request.resource_type, post_id):
                    pending = prefetched.get(request.url)
                    if pending is not None:
                        resource = await pending
                    elif request.resource_type == "script":
                        resource = await fetch_script(request.url)
                    else:
                        resource = await fetch(request.url)
                    if resource is not None:
                        body, content_type, cors = resource
                        if request.resource_type in {"xhr", "fetch"}:
                            payload = json.loads(body)
                            username = _post_username(payload, post_id)
                            # An empty unavailable-post response carries no caption or specific restriction reason.
                            if not embed_author.done() and (
                                username is not None or payload == {"__typename": "TweetTombstone", "tombstone": {}}
                            ):
                                embed_author.set_result(username)
                            if username is None:
                                await route.abort()
                                return
                        await route.fulfill(status=200, body=body, content_type=content_type, headers=cors)
                        return
            except (ValueError, Error):
                pass
            with suppress(Error):
                await route.abort()

        page = None
        try:
            browser = await get_browser()
            page = await browser.new_page(
                viewport=_VIEWPORT,
                color_scheme="dark",
                service_workers="block",
                accept_downloads=False,
            )
            await page.route("**/*", respond)
            await page.route_web_socket("**/*", lambda ws: ws.close())
            await page.goto(embed_url, wait_until="domcontentloaded", timeout=8000)
            article = page.locator("#app article").first
            async with asyncio.timeout(6):
                username = await embed_author
                if username is not None:
                    await article.wait_for(state="visible")
            if username is None:
                # The public media lookup is separate from the embed and never runs in the browser.
                caption = await _fetch_sensitive_caption(post_id, fetch)
                return await _render_caption(browser, output, *caption) if caption else False
            if not await article.get_by_text(f"@{username}", exact=True).first.is_visible():
                return False
            # Let the header avatar and emoji finish painting, independently of blocked embeds or analytics.
            with suppress(TimeoutError):
                await page.wait_for_function("Array.from(document.images).every(img => img.complete)", timeout=1500)
            clip = await article.evaluate(
                """el => {
                    const box = el.getBoundingClientRect();
                    const header = el.querySelector('[data-testid^="UserAvatar-Container-"]');
                    const text = el.querySelector('[data-testid="tweetText"]');
                    if (!header) return null;
                    const bottom = Math.max(header.getBoundingClientRect().bottom,
                        text ? text.getBoundingClientRect().bottom : 0);
                    const x = Math.max(0, Math.floor(box.left) - 1);
                    const y = Math.max(0, Math.floor(box.top) - 1);
                    return {x, y, width: Math.ceil(box.right) + 1 - x, height: Math.ceil(bottom) + 6 - y};
                }"""
            )
            if clip is None or not 0 < clip["height"] <= _MAX_HEIGHT:
                return False
            await page.screenshot(path=output, clip=clip, full_page=True, scale="css", timeout=4000)
            return True
        finally:
            for pending in prefetched.values():
                pending.cancel()
            if page is not None:
                with suppress(Error):
                    await page.close()  # closes its own context: nothing carries over to the next post


async def _render_standalone(post_id: str, output: Path) -> bool:
    """One-shot render: start the browser lazily so the embed prefetch overlaps its startup."""
    async with _http_session(limit=12) as http, contextlib.AsyncExitStack() as stack:

        async def launch() -> Browser:
            from playwright.async_api import async_playwright

            playwright = await stack.enter_async_context(async_playwright())
            browser = await _launch_browser(playwright, timeout=8000)
            stack.push_async_callback(browser.close)
            return browser

        return await _render(post_id, output, http=http, get_browser=launch)


# ------------------------------------------------------------------ warm worker: child side
def _parse_request(line: bytes) -> tuple[int, str, str] | None:
    try:
        message = json.loads(line)
    except ValueError:
        return None
    if not isinstance(message, dict):
        return None
    request_id, post_id, out_name = message.get("id"), message.get("post_id"), message.get("out")
    if type(request_id) is not int or not 0 < request_id < 2**53:
        return None
    if not isinstance(post_id, str) or not _POST_ID.fullmatch(post_id):
        return None
    if not isinstance(out_name, str) or not _OUT_NAME.fullmatch(out_name):
        return None
    return request_id, post_id, out_name


async def _serve() -> int:
    """The renderer process: one warm browser, a fresh context per request.

    Requests arrive as JSON lines on stdin and replies leave on a private copy of the original stdout; fd 1 itself is
    pointed at stderr so a stray print or library warning can never corrupt the reply stream. Closing stdin (the parent
    stopping, or dying) ends the process after the renders in flight."""
    from playwright.async_api import async_playwright

    reply_fd = os.dup(1)
    os.dup2(2, 1)
    replies = os.fdopen(reply_fd, "w", encoding="utf-8")

    def reply(message: dict[str, object]) -> None:
        replies.write(json.dumps(message, separators=(",", ":")) + "\n")
        replies.flush()

    reader: asyncio.StreamReader | None = None
    if not IS_WINDOWS:
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader(limit=_REQUEST_LINE_LIMIT)
        await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    closing = False

    async with _http_session(limit=24) as http, async_playwright() as playwright:
        try:
            browser = await _launch_browser(playwright, timeout=_WORKER_LAUNCH_TIMEOUT_MS)
        except Exception as exc:
            print(type(exc).__name__, file=sys.stderr)
            reply({"ready": False})
            return 1

        def disconnected(_browser: object) -> None:
            if not closing:
                os._exit(3)  # Chrome died: end the worker so the parent starts a fresh one

        browser.on("disconnected", disconnected)

        async def shared() -> Browser:
            return browser

        scripts = _ScriptCache()
        tasks: set[asyncio.Task[None]] = set()

        async def handle(request_id: int, post_id: str, out_name: str) -> None:
            output = Path.cwd() / out_name
            try:
                async with asyncio.timeout(_WORKER_RENDER_TIMEOUT):
                    ok = await _render(post_id, output, http=http, get_browser=shared, scripts=scripts)
                status = "ok" if ok and output.is_file() else "unavailable"
            except TimeoutError:
                status = "timeout"
            except Exception as exc:
                print(type(exc).__name__, file=sys.stderr)
                status = "error"
            if status != "ok":
                with suppress(OSError):
                    output.unlink()
            reply({"id": request_id, "status": status})

        reply({"ready": True})
        while True:
            try:
                if reader is not None:
                    line = await reader.readline()
                else:
                    # Windows ProactorEventLoop does not support connect_read_pipe on stdin.
                    line = await asyncio.to_thread(sys.stdin.buffer.readline, _REQUEST_LINE_LIMIT + 1)
                    if len(line) > _REQUEST_LINE_LIMIT and not line.endswith(b"\n"):
                        raise ValueError("over-long request line")
            except ValueError:
                break  # an over-long line never comes from the parent: stop
            if not line:
                break
            request = _parse_request(line)
            if request is not None:
                task = asyncio.create_task(handle(*request))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
        if tasks:
            await asyncio.wait(tasks, timeout=_WORKER_RENDER_TIMEOUT)
        closing = True
        await browser.close()
    return 0


# ------------------------------------------------------------------ warm worker: bot side
@dataclass(eq=False)
class _WorkerProcess:
    proc: asyncio.subprocess.Process
    home: TemporaryDirectory[str]
    ready: asyncio.Future[bool]
    pending: dict[int, asyncio.Future[str]] = field(default_factory=dict)
    tasks: list[asyncio.Task[None]] = field(default_factory=list)
    stderr_tail: bytearray = field(default_factory=bytearray)
    renders: int = 0
    stopping: bool = False

    @property
    def path(self) -> Path:
        return Path(self.home.name)


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _read_capture(path: Path, limit: int) -> bytes | None:
    """Read the worker's PNG without following a planted link (file or parent dir), within the size limit."""
    if limit <= 0:
        return None
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        if os.open in os.supports_dir_fd and hasattr(os, "O_DIRECTORY"):
            dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
            dir_fd = os.open(path.parent, dir_flags)
            try:
                fd = os.open(path.name, flags, dir_fd=dir_fd)
            finally:
                os.close(dir_fd)
        else:
            if path.is_symlink():
                return None
            fd = os.open(path, flags)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            return None
        data = handle.read(limit + 1)
    if not (0 < len(data) <= limit and data.startswith(_PNG_MAGIC)):
        return None
    return data


class XScreenshotWorker:
    """Keeps one renderer process and its browser warm between X posts (see the module docstring)."""

    def __init__(
        self,
        *,
        proxy: str | None,
        min_free_bytes: int,
        concurrency: int = 2,
        idle_seconds: float = 300.0,
        max_renders: int = 100,
        request_timeout: float = _WORKER_RENDER_TIMEOUT + 4.0,
        start_timeout: float = 30.0,
        argv: Sequence[str] | None = None,
        temp_root: str | None = None,
    ) -> None:
        self._argv = list(argv) if argv is not None else [sys.executable, "-m", "app.media.x_screenshot", _SERVE_FLAG]
        self._proxy = proxy
        self._min_free_bytes = min_free_bytes
        self._idle_seconds = idle_seconds
        self._max_renders = max_renders
        self._request_timeout = request_timeout
        self._start_timeout = start_timeout
        # Chromium's Unix socket has a short path limit, so the private home lives directly under /tmp.
        self._temp_root = temp_root if temp_root is not None else ("/tmp" if os.name == "posix" else None)  # noqa: S108
        self._slots = asyncio.Semaphore(concurrency)
        self._lock = asyncio.Lock()
        self._ids = itertools.count(1)
        self._worker: _WorkerProcess | None = None
        self._janitor: asyncio.Task[None] | None = None
        self._background: set[asyncio.Task[None]] = set()
        self._last_used = time.monotonic()
        self._retry_after = 0.0
        self._closed = False

    async def capture(self, post_id: str, *, max_bytes: int) -> bytes | None:
        if self._closed or not _POST_ID.fullmatch(post_id) or max_bytes <= 0:
            return None
        async with self._slots:
            worker = await self._ensure_worker()
            if worker is None:
                return None
            request_id = next(self._ids)
            out_name = f"{request_id}.png"
            output = worker.path / out_name
            reply: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            worker.pending[request_id] = reply
            worker.renders += 1
            try:
                try:
                    assert worker.proc.stdin is not None
                    line = json.dumps({"id": request_id, "post_id": post_id, "out": out_name}) + "\n"
                    worker.proc.stdin.write(line.encode())
                    await worker.proc.stdin.drain()
                    status = await asyncio.wait_for(reply, self._request_timeout)
                except TimeoutError:
                    log_event(log, logging.WARNING, "X screenshot worker stopped answering; restarting it")
                    await self._stop(worker, "unresponsive")
                    return None
                except (ConnectionError, OSError, RuntimeError):
                    await self._stop(worker, "broken pipe")
                    return None
                if status != "ok":
                    log_event(log, logging.INFO, "X screenshot unavailable", timed_out=status == "timeout",
                              reason=status)  # fmt: skip
                    return None
                return _read_capture(output, min(max_bytes, _MAX_SCREENSHOT_BYTES))
            finally:
                worker.pending.pop(request_id, None)
                self._last_used = time.monotonic()
                with suppress(OSError):
                    output.unlink()

    async def aclose(self) -> None:
        self._closed = True
        if self._janitor is not None:
            self._janitor.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._janitor
            self._janitor = None
        worker = self._worker
        if worker is not None:
            await self._stop(worker, "shutdown")
        if self._background:
            await asyncio.gather(*self._background, return_exceptions=True)

    # ------------------------------------------------------------------ process lifecycle
    async def _ensure_worker(self) -> _WorkerProcess | None:
        async with self._lock:
            worker = self._worker
            if worker is not None and not worker.stopping and worker.proc.returncode is None:
                if worker.renders < self._max_renders or worker.pending:
                    return worker
                await self._stop(worker, "recycle")  # bounded lifetime: memory, CPU rlimit, any renderer state
            if self._closed or time.monotonic() < self._retry_after:
                return None
            worker = await self._start()
            if worker is None:
                self._retry_after = time.monotonic() + _START_BACKOFF_SECONDS
            return worker

    def _disk_low(self, path: Path) -> bool:
        return self._min_free_bytes > 0 and shutil.disk_usage(path).free < self._min_free_bytes

    async def _start(self) -> _WorkerProcess | None:
        home = TemporaryDirectory(dir=self._temp_root, prefix="tmd-x-")
        path = Path(home.name)
        if self._disk_low(path):
            home.cleanup()
            log_event(log, logging.WARNING, "X screenshot worker not started: low disk space")
            return None
        spawn: dict[str, object] = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if IS_WINDOWS
            else {"start_new_session": True, "preexec_fn": _limit_child}
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                *self._argv,
                cwd=str(path),
                env=sanitized_env(path, proxy=self._proxy, extra=_browser_env_extra(path)),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=_REPLY_LINE_LIMIT,
                **spawn,  # type: ignore[arg-type]
            )
        except OSError as exc:
            home.cleanup()
            log_event(log, logging.WARNING, "X screenshot worker could not start", error_type=type(exc).__name__)
            return None
        worker = _WorkerProcess(proc=proc, home=home, ready=asyncio.get_running_loop().create_future())
        worker.tasks = [
            asyncio.create_task(self._read_replies(worker), name="x-screenshot-replies"),
            asyncio.create_task(self._drain_stderr(worker), name="x-screenshot-stderr"),
        ]
        try:
            started = await asyncio.wait_for(asyncio.shield(worker.ready), self._start_timeout)
        except TimeoutError:
            started = False
        if not started:
            await self._stop(worker, "start failed")
            log_event(log, logging.WARNING, "X screenshot worker failed to start",
                      detail=bytes(worker.stderr_tail[-200:]).decode("utf-8", "replace").strip())  # fmt: skip
            return None
        self._worker = worker
        self._last_used = time.monotonic()
        if self._janitor is None or self._janitor.done():
            self._janitor = asyncio.create_task(self._janitor_loop(), name="x-screenshot-janitor")
        log_event(log, logging.INFO, "X screenshot worker started", pid=proc.pid)
        return worker

    async def _read_replies(self, worker: _WorkerProcess) -> None:
        stream = worker.proc.stdout
        assert stream is not None
        try:
            while line := await stream.readline():
                try:
                    message = json.loads(line)
                except ValueError:
                    continue  # never let a malformed line take the bot down
                if not isinstance(message, dict):
                    continue
                if "ready" in message:
                    if not worker.ready.done():
                        worker.ready.set_result(message.get("ready") is True)
                    continue
                request_id, status = message.get("id"), message.get("status")
                if type(request_id) is not int or request_id <= 0:
                    continue
                reply = worker.pending.get(request_id)
                if reply is not None and not reply.done() and status in _STATUSES:
                    reply.set_result(status)
                elif reply is None:
                    with suppress(OSError):  # the job was cancelled meanwhile: drop its finished image
                        (worker.path / f"{request_id}.png").unlink()
        except (ValueError, ConnectionError, OSError):
            pass  # an over-long line or a broken pipe: treat the worker as gone
        finally:
            if not worker.ready.done():
                worker.ready.set_result(False)
            if not worker.stopping:
                task = asyncio.create_task(self._stop(worker, "exited"))
                self._background.add(task)
                task.add_done_callback(self._background.discard)

    @staticmethod
    async def _drain_stderr(worker: _WorkerProcess) -> None:
        stream = worker.proc.stderr
        assert stream is not None
        with suppress(ValueError, ConnectionError, OSError):
            while chunk := await stream.read(4096):
                worker.stderr_tail.extend(chunk)
                del worker.stderr_tail[:-2048]

    async def _stop(self, worker: _WorkerProcess, reason: str) -> None:
        if worker.stopping:
            return
        worker.stopping = True
        if self._worker is worker:
            self._worker = None
        for reply in worker.pending.values():
            if not reply.done():
                reply.set_result("error")
        proc = worker.proc
        if proc.stdin is not None:
            with suppress(Exception):
                proc.stdin.close()
        if reason in {"idle", "recycle", "shutdown"} and proc.returncode is None:
            with suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), _STOP_GRACE_SECONDS)  # closing stdin asks it to exit
        await kill_process_tree(proc)
        current = asyncio.current_task()
        for task in worker.tasks:
            if task is not current:
                task.cancel()
        await asyncio.gather(*(t for t in worker.tasks if t is not current), return_exceptions=True)
        worker.home.cleanup()
        log_event(log, logging.INFO, "X screenshot worker stopped", reason=reason, renders=worker.renders)

    async def _janitor_loop(self) -> None:
        """Stop an idle worker (it holds ~330 MB and ~95 threads) and enforce the disk budget while it runs."""
        while not self._closed:
            await asyncio.sleep(_JANITOR_INTERVAL)
            worker = self._worker
            if worker is None:
                return
            if not worker.pending and time.monotonic() - self._last_used >= self._idle_seconds:
                async with self._lock:
                    if self._worker is worker and not worker.pending:
                        await self._stop(worker, "idle")
                continue
            try:
                over = await asyncio.to_thread(_dir_size, worker.path) > _MAX_WORKER_DIR_BYTES
                low = self._disk_low(worker.path)
            except OSError:
                continue
            if over or low:
                await self._stop(worker, "disk budget")


if __name__ == "__main__":
    if sys.argv[1:] == [_SERVE_FLAG]:
        try:
            raise SystemExit(asyncio.run(_serve()))
        except SystemExit:
            raise
        except Exception as exc:
            print(type(exc).__name__, file=sys.stderr)
            raise SystemExit(1) from None
    try:
        captured = asyncio.run(_render_standalone(sys.argv[1], Path.cwd() / _FILE_NAME))
    except Exception as exc:
        print(type(exc).__name__, file=sys.stderr)
        captured = False
    raise SystemExit(0 if captured else 1)
