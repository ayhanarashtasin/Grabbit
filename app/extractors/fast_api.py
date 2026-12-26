"""Fast in-process async HTTP metadata extractors (FxTwitter, VxTwitter, X Syndication, TikTok, Instagram).

Eliminates cold subprocess startup and uncached guest-token rate limits for public X/Twitter,
TikTok, and Instagram posts while preserving strict single-post identity verification:
* every response must match the exact requested `tweet_id` / `post_id` / `shortcode`;
* retweets, quoted-tweet media, and unrelated profile items are never returned;
* uses a pooled, SSRF-safe `aiohttp` session (`PinnedResolver` or configured `egress_proxy_url`);
* metadata misses return `None` for the normal fallback; explicit platform blocks stop extraction.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, urlunsplit

import aiohttp

from app.core.contracts import (
    FormatDescriptor,
    ItemKind,
    PostDetails,
    clean_audio_tag,
    clean_post_description,
    parse_engagement_count,
)
from app.core.deadline import Deadline
from app.core.errors import BotError, ErrorCode
from app.core.net_guard import PinnedResolver, Resolver, host_matches, is_ip_literal, tuned_socket_factory
from app.core.retry import parse_retry_after
from app.extractors.ytdlp_runner import YtFormatSource, parse_cookie_header

log = logging.getLogger(__name__)

FXTWITTER_BASE = "https://api.fxtwitter.com"
VXTWITTER_BASE = "https://api.vxtwitter.com"
SYNDICATION_BASE = "https://cdn.syndication.twimg.com"
_VX_429_DIRECT_COOLDOWN_SECONDS = 60.0
_VX_429_PROXY_COOLDOWN_SECONDS = 15.0
_VX_429_MAX_COOLDOWN_SECONDS = 300.0
_SYN_403_THRESHOLD = 2
_SYN_403_COOLDOWN_SECONDS = 300.0
TIKTOK_BASE = "https://www.tiktok.com"
INSTAGRAM_BASE = "https://www.instagram.com"
DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; telegram-media-downloader)"
# Firefox desktop UA avoids TikTok's Chrome-JA3 SlardarWAF interstitial on plain aiohttp TLS.
TIKTOK_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:132.0) Gecko/20100101 Firefox/132.0"
TIKTOK_REFERER = "https://www.tiktok.com/"
INSTAGRAM_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
)
INSTAGRAM_REFERER = "https://www.instagram.com/"
_INSTAGRAM_APP_ID = "936619743392459"
_INSTAGRAM_ASBD_ID = "359341"
_TIKTOK_HOSTS = ("tiktok.com",)
_TIKTOK_REDIRECTS = frozenset({301, 302})
_TIKTOK_MAX_REDIRECTS = 2
_MAX_TIKTOK_HTML_BYTES = 8_000_000
_INSTAGRAM_HOSTS = ("instagram.com",)
_INSTAGRAM_REDIRECTS = frozenset({301, 302, 303, 307, 308})
_INSTAGRAM_MAX_REDIRECTS = 2
_MAX_INSTAGRAM_HTML_BYTES = 8_000_000
_MAX_INSTAGRAM_DASH_BYTES = 256_000
_TIKTOK_POST_ID_RE = re.compile(r"^\d{6,25}$")
_TIKTOK_REHYDRATION_RE = re.compile(
    r'<script[^>]*\bid=["\']__UNIVERSAL_DATA_FOR_REHYDRATION__["\'][^>]*>(.*?)</script>',
    re.IGNORECASE | re.DOTALL,
)
_IG_SHORTCODE_RE = re.compile(r"^[A-Za-z0-9_\-]{5,40}$")
_IG_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
_IG_ALPHABET_MAP = {ch: idx for idx, ch in enumerate(_IG_ALPHABET)}
_IG_SJS_RE = re.compile(
    r"<script\b[^>]*\bdata-sjs(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+))?[^>]*>(\{.*?\})</script>",
    re.IGNORECASE | re.DOTALL,
)
_ISO_DURATION_RE = re.compile(r"^PT(?:(?P<h>\d+(?:\.\d+)?)H)?(?:(?P<m>\d+(?:\.\d+)?)M)?(?:(?P<s>\d+(?:\.\d+)?)S)?$")
_IG_PUBLIC_AUDIENCES = frozenset({"", "public", "default", "everyone"})
_SAFE_FMT_CHARS = re.compile(r"[^A-Za-z0-9_.]+")
_B36 = "0123456789abcdefghijklmnopqrstuvwxyz"
_VID_DIM_RE = re.compile(r"/vid/(?:avc1/)?(\d{2,4})x(\d{2,4})/")
_SAFE_EXT = re.compile(r"^[a-z0-9]{1,8}$")
_PHOTO_EXTS = frozenset({"jpg", "jpeg", "png", "webp"})
_TIKTOK_PHOTO_EXTS = frozenset({"jpg", "jpeg", "png", "webp", "heic", "avif"})
_IG_PHOTO_EXTS = frozenset({"jpg", "jpeg", "png", "webp", "heic", "avif"})


@dataclass(frozen=True)
class FastVideoVariant:
    url: str
    bitrate: int = 0
    width: int | None = None
    height: int | None = None
    ext: str = "mp4"


@dataclass(frozen=True)
class FastMediaItem:
    num: int  # 1-based source order
    kind: ItemKind
    source_item_id: str
    url: str
    extension: str
    width: int | None = None
    height: int | None = None
    duration: float | None = None
    variants: tuple[FastVideoVariant, ...] = ()


@dataclass(frozen=True)
class FastXResult:
    tweet_id: str
    items: list[FastMediaItem] = field(default_factory=list)
    text_only: bool = False  # True only when the tweet was positively confirmed to have no media/card
    not_found: bool = False  # True only when deletion/404 was positively confirmed
    restricted: bool = False  # True only when private/protected access restriction was confirmed


@dataclass(frozen=True)
class TikTokSoundtrackMeta:
    urls: tuple[str, ...] = ()
    title: str | None = None
    performer: str | None = None
    cover_urls: tuple[str, ...] = ()


@dataclass(frozen=True)
class FastTikTokResult:
    post_id: str
    is_photo: bool
    formats: list[FormatDescriptor] = field(default_factory=list)
    sources: dict[str, YtFormatSource] = field(default_factory=dict)
    width: int | None = None
    height: int | None = None
    duration: float | None = None
    photos: list[FastMediaItem] = field(default_factory=list)
    soundtrack_urls: tuple[str, ...] = ()
    soundtrack_title: str | None = None
    soundtrack_performer: str | None = None
    soundtrack_cover_urls: tuple[str, ...] = ()
    stats: PostDetails | None = None
    download_source: YtFormatSource | None = None


@dataclass(frozen=True)
class FastInstagramItem:
    num: int  # 1-based source order
    kind: ItemKind
    source_item_id: str
    url: str = ""
    extension: str = ""
    width: int | None = None
    height: int | None = None
    duration: float | None = None
    formats: tuple[FormatDescriptor, ...] = ()
    sources: dict[str, YtFormatSource] = field(default_factory=dict)


@dataclass(frozen=True)
class FastInstagramResult:
    shortcode: str
    items: list[FastInstagramItem] = field(default_factory=list)
    expected_count: int | None = None
    count_verified: bool = False
    stats: PostDetails | None = None


def syndication_token(tweet_id: str) -> str:
    """Compute X syndication's public token: `((Number(id) / 1e15) * Math.PI).toString(36).replace(/(0+|\\.)/g, '')`."""
    val = (int(tweet_id) / 1e15) * math.pi
    int_part = int(val)
    frac = val - int_part
    digits: list[str] = []
    n = int_part
    if n == 0:
        digits.append("0")
    else:
        while n > 0:
            digits.append(_B36[n % 36])
            n //= 36
        digits.reverse()
    for _ in range(12):
        frac *= 36.0
        d = int(frac)
        digits.append(_B36[d])
        frac -= d
    return re.sub(r"0+", "", "".join(digits)) or "1"


def _pos_int(v: object) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if v > 0 else None
    if isinstance(v, float) and v > 0:
        return int(v)
    return None


def _pos_float(v: object) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int | float) and v > 0:
        return float(v)
    return None


def _photo_url_and_ext(raw_url: str) -> tuple[str, str]:
    """Ensure `pbs.twimg.com/media/` photos request original resolution (`name=orig`) and extract extension."""
    parts = urlsplit(raw_url)
    qs = parse_qs(parts.query, keep_blank_values=False)
    ext = ""
    if qs.get("format"):
        cand = qs["format"][0].lower()
        if cand in _PHOTO_EXTS:
            ext = cand
    if not ext:
        tail = parts.path.rsplit("/", 1)[-1]
        if "." in tail:
            cand = tail.rsplit(".", 1)[-1].lower()
            if cand in _PHOTO_EXTS:
                ext = cand
    ext = ext or "jpg"
    if (parts.hostname or "").lower() == "pbs.twimg.com" and "/media/" in parts.path:
        flat = {k: vals[0] for k, vals in qs.items() if vals}
        if flat.get("name") != "orig":
            flat["name"] = "orig"
            raw_url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(flat), ""))
    return raw_url, ext


def _dims_from_url(url: str) -> tuple[int | None, int | None]:
    m = _VID_DIM_RE.search(url)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def _url_allowed(url: str, *, allow_http: bool) -> bool:
    if not url or any(ord(c) < 0x21 or ord(c) == 0x7F for c in url):
        return False
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in (("https", "http") if allow_http else ("https",)):
        return False
    if "@" in parts.netloc:
        return False
    host = (parts.hostname or "").lower().rstrip(".")
    if not host or not host.isascii():
        return False
    return bool(allow_http or not is_ip_literal(host))


def _sort_mp4_variants(
    raw_variants: list[dict[str, Any]],
    fallback_url: str | None,
    *,
    width: int | None,
    height: int | None,
    allow_http: bool,
) -> list[FastVideoVariant]:
    by_url: dict[str, FastVideoVariant] = {}
    for v in raw_variants:
        if not isinstance(v, dict):
            continue
        ctype = str(v.get("content_type") or "").lower()
        u = v.get("url")
        if ctype != "video/mp4" or not isinstance(u, str) or not _url_allowed(u, allow_http=allow_http):
            continue
        vw, vh = _dims_from_url(u)
        br = _pos_int(v.get("bitrate")) or 0
        existing = by_url.get(u)
        if existing is None or br > existing.bitrate:
            by_url[u] = FastVideoVariant(url=u, bitrate=br, width=vw or width, height=vh or height, ext="mp4")
    if (
        isinstance(fallback_url, str)
        and fallback_url not in by_url
        and _url_allowed(fallback_url, allow_http=allow_http)
        and ".m3u8" not in fallback_url.lower()
    ):
        vw, vh = _dims_from_url(fallback_url)
        by_url[fallback_url] = FastVideoVariant(
            url=fallback_url, bitrate=0, width=vw or width, height=vh or height, ext="mp4"
        )
    return sorted(
        by_url.values(),
        key=lambda x: ((x.width or 0) * (x.height or 0), x.bitrate),
        reverse=True,
    )


def parse_fxtwitter(data: Any, tweet_id: str, *, allow_http: bool = False) -> FastXResult | None:
    """Parse `api.fxtwitter.com` JSON for ONE exact tweet. Returns `None` if unusable."""
    if not isinstance(data, dict) or data.get("code") != 200:
        return None
    tweet = data.get("tweet")
    if not isinstance(tweet, dict):
        return None
    if str(tweet.get("id") or "") != tweet_id:
        return None
    if tweet.get("retweeted") or tweet.get("retweeted_status") or tweet.get("is_retweet"):
        return None
    media = tweet.get("media")
    if not isinstance(media, dict):
        # Confirm it has no external card/poll/unknown attachment before calling it text-only.
        if tweet.get("external") or tweet.get("card") or tweet.get("possibly_sensitive"):
            return None
        return FastXResult(tweet_id=tweet_id, items=[], text_only=True)
    raw_all = media.get("all")
    if not isinstance(raw_all, list):
        raw_all = [*(media.get("photos") or []), *(media.get("videos") or [])]
    items: list[FastMediaItem] = []
    for idx, rec in enumerate(raw_all, 1):
        if not isinstance(rec, dict):
            continue
        mtype = str(rec.get("type") or "").lower()
        w, h = _pos_int(rec.get("width")), _pos_int(rec.get("height"))
        if mtype == "photo":
            raw_url = rec.get("url")
            if not isinstance(raw_url, str) or not _url_allowed(raw_url, allow_http=allow_http):
                return None
            url, ext = _photo_url_and_ext(raw_url)
            if not _SAFE_EXT.fullmatch(ext):
                return None
            items.append(
                FastMediaItem(
                    num=idx,
                    kind=ItemKind.PHOTO,
                    source_item_id=f"{tweet_id}:{idx}",
                    url=url,
                    extension=ext,
                    width=w,
                    height=h,
                )
            )
        elif mtype in {"video", "gif", "animated_gif"}:
            raw_variants = rec.get("variants") if isinstance(rec.get("variants"), list) else []
            variants = _sort_mp4_variants(
                raw_variants,
                rec.get("url") if isinstance(rec.get("url"), str) else None,
                width=w,
                height=h,
                allow_http=allow_http,
            )
            if not variants:
                return None
            top = variants[0]
            items.append(
                FastMediaItem(
                    num=idx,
                    kind=ItemKind.VIDEO,
                    source_item_id=f"{tweet_id}:{idx}",
                    url=top.url,
                    extension="mp4",
                    width=w or top.width,
                    height=h or top.height,
                    duration=_pos_float(rec.get("duration")),
                    variants=tuple(variants),
                )
            )
        else:
            return None  # unknown media kind -> let gallery-dl handle
    if not items:
        if media.get("external") or tweet.get("card"):
            return None
        return FastXResult(tweet_id=tweet_id, items=[], text_only=True)
    return FastXResult(tweet_id=tweet_id, items=items, text_only=False)


def parse_vxtwitter(data: Any, tweet_id: str, *, allow_http: bool = False) -> FastXResult | None:
    """Parse `api.vxtwitter.com` JSON for ONE exact tweet (outer tweet media only; never retweets or QRTs)."""
    if not isinstance(data, dict):
        return None
    if str(data.get("tweetID") or "") != tweet_id:
        return None
    if data.get("retweet") or data.get("retweetURL"):
        return None
    raw_media = data.get("media_extended")
    if not isinstance(raw_media, list) or not raw_media:
        if data.get("hasMedia") or data.get("article") or data.get("pollData"):
            return None
        return FastXResult(tweet_id=tweet_id, items=[], text_only=True)
    items: list[FastMediaItem] = []
    for idx, rec in enumerate(raw_media, 1):
        if not isinstance(rec, dict):
            return None
        mtype = str(rec.get("type") or "").lower()
        size = rec.get("size") if isinstance(rec.get("size"), dict) else {}
        w, h = _pos_int(size.get("width")), _pos_int(size.get("height"))
        raw_url = rec.get("url")
        if not isinstance(raw_url, str) or not _url_allowed(raw_url, allow_http=allow_http):
            return None
        if mtype in {"image", "photo"}:
            url, ext = _photo_url_and_ext(raw_url)
            if not _SAFE_EXT.fullmatch(ext):
                return None
            items.append(
                FastMediaItem(
                    num=idx,
                    kind=ItemKind.PHOTO,
                    source_item_id=f"{tweet_id}:{idx}",
                    url=url,
                    extension=ext,
                    width=w,
                    height=h,
                )
            )
        elif mtype in {"video", "gif", "animated_gif"}:
            if ".m3u8" in raw_url.lower():
                return None
            vw, vh = _dims_from_url(raw_url)
            dur_ms = _pos_float(rec.get("duration_millis"))
            variant = FastVideoVariant(url=raw_url, bitrate=0, width=vw or w, height=vh or h, ext="mp4")
            items.append(
                FastMediaItem(
                    num=idx,
                    kind=ItemKind.VIDEO,
                    source_item_id=f"{tweet_id}:{idx}",
                    url=raw_url,
                    extension="mp4",
                    width=w or vw,
                    height=h or vh,
                    duration=(dur_ms / 1000.0) if dur_ms else None,
                    variants=(variant,),
                )
            )
        else:
            return None
    if not items:
        return None
    return FastXResult(tweet_id=tweet_id, items=items, text_only=False)


def parse_syndication(data: Any, tweet_id: str, *, allow_http: bool = False) -> FastXResult | None:
    """Parse X's public `cdn.syndication.twimg.com/tweet-result` JSON for ONE exact tweet."""
    if not isinstance(data, dict):
        return None
    if data.get("__typename") == "TweetTombstone":
        tomb = data.get("tombstone")
        t_text = ""
        if isinstance(tomb, dict):
            raw_text = tomb.get("text")
            t_text = str(raw_text.get("text") if isinstance(raw_text, dict) else raw_text or "").lower()
        if not t_text or any(
            tok in t_text
            for tok in ("age", "adult", "login", "log in", "protected", "sensitive", "withheld", "unable to view")
        ):
            return None  # empty or restriction tombstone: never misreport as deleted
        return FastXResult(tweet_id=tweet_id, items=[], not_found=True)
    if str(data.get("id_str") or "") != tweet_id:
        return None
    if data.get("retweeted_status"):
        return None
    details = data.get("mediaDetails")
    if not isinstance(details, list) or not details:
        if data.get("card") or data.get("video") or data.get("possibly_sensitive"):
            return None
        return FastXResult(tweet_id=tweet_id, items=[], text_only=True)
    items: list[FastMediaItem] = []
    for idx, rec in enumerate(details, 1):
        if not isinstance(rec, dict):
            continue
        mtype = str(rec.get("type") or "").lower()
        orig = rec.get("original_info") if isinstance(rec.get("original_info"), dict) else {}
        w, h = _pos_int(orig.get("width")), _pos_int(orig.get("height"))
        if mtype == "photo":
            raw_url = rec.get("media_url_https") or rec.get("media_url")
            if not isinstance(raw_url, str) or not _url_allowed(raw_url, allow_http=allow_http):
                return None
            url, ext = _photo_url_and_ext(raw_url)
            if not _SAFE_EXT.fullmatch(ext):
                return None
            items.append(
                FastMediaItem(
                    num=idx,
                    kind=ItemKind.PHOTO,
                    source_item_id=f"{tweet_id}:{idx}",
                    url=url,
                    extension=ext,
                    width=w,
                    height=h,
                )
            )
        elif mtype in {"video", "animated_gif"}:
            vinfo = rec.get("video_info") if isinstance(rec.get("video_info"), dict) else {}
            raw_variants = vinfo.get("variants") if isinstance(vinfo.get("variants"), list) else []
            variants = _sort_mp4_variants(raw_variants, None, width=w, height=h, allow_http=allow_http)
            if not variants:
                return None
            top = variants[0]
            dur_ms = _pos_float(vinfo.get("duration_millis"))
            items.append(
                FastMediaItem(
                    num=idx,
                    kind=ItemKind.VIDEO,
                    source_item_id=f"{tweet_id}:{idx}",
                    url=top.url,
                    extension="mp4",
                    width=w or top.width,
                    height=h or top.height,
                    duration=(dur_ms / 1000.0) if dur_ms else None,
                    variants=tuple(variants),
                )
            )
        else:
            return None
    if not items:
        return None
    return FastXResult(tweet_id=tweet_id, items=items, text_only=False)


def _int_like(v: object) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if v > 0 else None
    if isinstance(v, float) and v > 0:
        return int(v)
    if isinstance(v, str):
        s = v.strip()
        if s.isdigit():
            n = int(s)
            return n if n > 0 else None
    return None


def _float_like(v: object) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int | float) and v > 0:
        return float(v)
    if isinstance(v, str):
        try:
            f = float(v.strip())
        except ValueError:
            return None
        return f if (math.isfinite(f) and f > 0) else None
    return None


def _extract_cookie_header(set_cookies: Sequence[str]) -> str:
    """Fold one or more HTTP `Set-Cookie` header values into a clean `Cookie` request header."""
    jar: dict[str, str] = {}
    for raw in set_cookies:
        cleaned = parse_cookie_header(raw)
        for part in cleaned.split("; "):
            if "=" in part:
                k, v = part.split("=", 1)
                k = k.strip()
                if k:
                    jar[k] = v.strip()
    return "; ".join(f"{k}={v}" for k, v in jar.items())


def _tiktok_codec(raw_codec: object, gear_name: str = "") -> str | None:
    c = str(raw_codec or "").strip().lower()
    g = gear_name.strip().lower()
    if "bytevc2" in c or "vvc" in c or "h266" in c or "bytevc2" in g:
        return "bytevc2"
    if any(tok in c for tok in ("hevc", "h265", "hvc", "bytevc1")) or "bytevc1" in g:
        return "hevc"
    if any(tok in c for tok in ("h264", "avc")):
        return "h264"
    return c or None


def _tiktok_photo_ext(raw_url: str) -> str:
    tail = urlsplit(raw_url).path.rsplit("/", 1)[-1]
    if "." in tail:
        cand = tail.rsplit(".", 1)[-1].lower()
        if cand in _TIKTOK_PHOTO_EXTS:
            return cand
    return "jpeg"


def _tiktok_media_headers(url: str, cookie_header: str) -> dict[str, str]:
    headers = {"User-Agent": TIKTOK_USER_AGENT, "Referer": TIKTOK_REFERER}
    # `/aweme/v1/play/` redirects to a cookie-free CDN host and returns 403 when web cookies are sent.
    if cookie_header and "/aweme/v1/play/" not in urlsplit(url).path:
        headers["Cookie"] = cookie_header
    return headers


def _safe_format_base(raw: str, fallback: str, used: set[str]) -> str:
    base = _SAFE_FMT_CHARS.sub("_", raw).strip("_")[:54]
    if not base or not base[0].isalnum():
        base = fallback
    cand = base
    n = 1
    while cand in used:
        cand = f"{base}_{n}"
        n += 1
    used.add(cand)
    return cand


def _extract_url_list(val: Any) -> list[str]:
    if isinstance(val, str) and val:
        return [val]
    if isinstance(val, list):
        return [u for u in val if isinstance(u, str) and u]
    if isinstance(val, dict):
        raw = val.get("UrlList") or val.get("urlList")
        if isinstance(raw, list):
            return [u for u in raw if isinstance(u, str) and u]
    return []


def _tiktok_music_urls(raw: Any, *, allow_http: bool = False) -> tuple[str, ...]:
    urls: list[str] = []
    for url in dict.fromkeys(_extract_url_list(raw)):
        try:
            if _url_allowed(url, allow_http=allow_http) and (allow_http or urlsplit(url).port in (None, 443)):
                urls.append(url)
        except ValueError:
            continue  # Malformed optional music metadata must not break photo discovery.
        if len(urls) == 2:
            break
    return tuple(urls)


def tiktok_soundtrack_urls(music: Any, *, allow_http: bool = False) -> tuple[str, ...]:
    if not isinstance(music, dict):
        return ()
    return _tiktok_music_urls(music.get("playUrl"), allow_http=allow_http)


def tiktok_soundtrack_meta(music: Any, *, allow_http: bool = False) -> TikTokSoundtrackMeta:
    if not isinstance(music, dict):
        return TikTokSoundtrackMeta()
    urls = _tiktok_music_urls(music.get("playUrl"), allow_http=allow_http)
    if not urls:
        return TikTokSoundtrackMeta()
    return TikTokSoundtrackMeta(
        urls=urls,
        title=clean_audio_tag(music.get("title")),
        performer=clean_audio_tag(music.get("authorName")),
        cover_urls=_tiktok_music_urls(music.get("coverThumb"), allow_http=allow_http),
    )


def _tiktok_audio_streams(
    raw: Any, used_bases: set[str], *, cookie_header: str, allow_http: bool
) -> tuple[list[FormatDescriptor], dict[str, YtFormatSource]]:
    """The separate audio tracks of a DASH-format TikTok post (`video.bitrateAudioInfo`), one per quality."""
    formats: list[FormatDescriptor] = []
    sources: dict[str, YtFormatSource] = {}
    for idx, entry in enumerate(raw if isinstance(raw, list) else ()):
        if not isinstance(entry, dict):
            continue
        urls = entry.get("UrlList")
        mirrors = [urls.get(key) for key in ("MainUrl", "BackupUrl", "FallbackUrl")] if isinstance(urls, dict) else urls
        url = next(
            (
                u
                for u in (mirrors if isinstance(mirrors, list) else ())
                if isinstance(u, str) and _url_allowed(u, allow_http=allow_http)
            ),
            None,
        )
        if url is None:
            continue
        bitrate = _int_like(entry.get("Bitrate"))
        fid = _safe_format_base(f"audio_{entry.get('AudioQualityString') or idx}", f"audio_{idx}", used_bases)
        formats.append(
            FormatDescriptor(
                format_id=fid,
                has_video=False,
                has_audio=True,
                vcodec="none",
                acodec="aac",
                ext="m4a",
                tbr=round(bitrate / 1000.0, 3) if bitrate else None,
                filesize=_int_like(entry.get("AudioDataSize")),
            )
        )
        sources[fid] = YtFormatSource(
            url=url,
            protocol=urlsplit(url).scheme.lower(),
            ext="m4a",
            headers=_tiktok_media_headers(url, cookie_header),
        )
    return formats, sources


def _tiktok_redirect_allowed(url: str, *, allow_http: bool, allowed_local_host: str | None = None) -> bool:
    if not _url_allowed(url, allow_http=allow_http):
        return False
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    if not allow_http:
        try:
            if parts.port not in (None, 443):
                return False
        except ValueError:
            return False
        return host_matches(host, _TIKTOK_HOSTS)
    return host_matches(host, _TIKTOK_HOSTS) or (allowed_local_host is not None and host == allowed_local_host)


def tiktok_post_details(item: dict[str, Any]) -> PostDetails:
    sources = [stats for key in ("statsV2", "stats") if isinstance(stats := item.get(key), dict)]

    def count(*keys: str) -> int | None:
        for key in keys:
            for source in sources:
                parsed = parse_engagement_count(source.get(key))
                if parsed is not None:
                    return parsed
        return None

    return PostDetails(
        comments=count("commentCount"),
        shares=count("shareCount"),
        likes=count("diggCount"),
        views=count("playCount"),
        description=clean_post_description(item.get("desc")),
    )


def parse_tiktok_rehydration(
    data: Any,
    post_id: str,
    *,
    cookie_header: str = "",
    allow_http: bool = False,
) -> FastTikTokResult | None:
    """Parse TikTok's `__UNIVERSAL_DATA_FOR_REHYDRATION__` JSON for ONE exact post."""
    if not isinstance(data, dict):
        return None
    scope = data.get("__DEFAULT_SCOPE__")
    if not isinstance(scope, dict):
        return None
    detail = scope.get("webapp.video-detail")
    if not isinstance(detail, dict):
        return None
    status_code = detail.get("statusCode")
    if status_code == 10204:
        # TikTok says this particular post is unavailable to this requester. That is not a global rate limit.
        raise BotError(ErrorCode.ACCESS_RESTRICTED, "TikTok post status 10204", reason="tiktok_post_unavailable")
    if status_code == 10231:
        raise BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, "TikTok post status 10231")
    if isinstance(status_code, bool) or (status_code is not None and status_code != 0):
        return None  # deleted, private, geo-blocked, or unavailable -> let yt-dlp/gallery-dl classify
    item_info = detail.get("itemInfo")
    if not isinstance(item_info, dict):
        return None
    item = item_info.get("itemStruct")
    if not isinstance(item, dict):
        return None
    if str(item.get("id") or "") != post_id:
        return None
    if item.get("privateItem") or item.get("secret"):
        return None
    author = item.get("author")
    if isinstance(author, dict) and author.get("privateAccount"):
        return None

    # Photo-mode posts carry both `imagePost` and a dummy `video` dict; check `imagePost` first.
    image_post = item.get("imagePost")
    if isinstance(image_post, dict) and "images" in image_post:
        raw_images = image_post.get("images")
        if not isinstance(raw_images, list) or not raw_images:
            return None
        photos: list[FastMediaItem] = []
        for idx, img in enumerate(raw_images, 1):
            if not isinstance(img, dict):
                return None
            img_url = img.get("imageURL")
            url_list = img_url.get("urlList") if isinstance(img_url, dict) else None
            if not isinstance(url_list, list) or not url_list:
                return None
            raw_url = url_list[0]
            if not isinstance(raw_url, str) or not _url_allowed(raw_url, allow_http=allow_http):
                return None
            ext = _tiktok_photo_ext(raw_url)
            if not _SAFE_EXT.fullmatch(ext):
                return None
            photos.append(
                FastMediaItem(
                    num=idx,
                    kind=ItemKind.PHOTO,
                    source_item_id=f"{post_id}:{idx}",
                    url=raw_url,
                    extension=ext,
                    width=_int_like(img.get("imageWidth")),
                    height=_int_like(img.get("imageHeight")),
                )
            )
        soundtrack = (
            tiktok_soundtrack_meta(item.get("music"), allow_http=allow_http)
            if len(raw_images) == 1
            else TikTokSoundtrackMeta()
        )
        return FastTikTokResult(
            post_id=post_id,
            is_photo=True,
            photos=photos,
            soundtrack_urls=soundtrack.urls,
            soundtrack_title=soundtrack.title,
            soundtrack_performer=soundtrack.performer,
            soundtrack_cover_urls=soundtrack.cover_urls,
            stats=tiktok_post_details(item),
        )

    video = item.get("video")
    if not isinstance(video, dict):
        return None
    v_width, v_height = _int_like(video.get("width")), _int_like(video.get("height"))
    duration = _float_like(video.get("duration"))
    formats: list[FormatDescriptor] = []
    sources: dict[str, YtFormatSource] = {}
    used_bases: set[str] = set()
    # Long videos come as DASH: those renditions hold the picture only, and the sound is listed separately.
    audio_formats, audio_sources = _tiktok_audio_streams(
        video.get("bitrateAudioInfo"), used_bases, cookie_header=cookie_header, allow_http=allow_http
    )

    raw_bi = video.get("bitrateInfo")
    if isinstance(raw_bi, list):
        for idx, entry in enumerate(raw_bi):
            if not isinstance(entry, dict):
                continue
            play_addr = entry.get("PlayAddr") or entry.get("playAddr")
            if not isinstance(play_addr, dict):
                continue
            url_list = play_addr.get("UrlList") or play_addr.get("urlList")
            if not isinstance(url_list, list):
                continue
            video_only = str(entry.get("Format") or "").strip().lower() == "dash"
            if video_only and not audio_formats:
                continue  # a silent rendition with no sound to add: a muxed one has to be chosen instead
            gear = str(entry.get("GearName") or "").strip()
            codec = _tiktok_codec(entry.get("CodecType") or video.get("codecType"), gear)
            bitrate = _int_like(entry.get("Bitrate"))
            tbr = round(bitrate / 1000.0, 3) if bitrate else None
            w = _int_like(play_addr.get("Width")) or v_width
            h = _int_like(play_addr.get("Height")) or v_height
            size = _int_like(play_addr.get("DataSize"))
            base = _safe_format_base(gear, f"{codec or 'vid'}_{h or 0}p_{idx}", used_bases)
            for mirror_idx, raw_url in enumerate(url_list):
                if mirror_idx > 99 or not isinstance(raw_url, str) or not _url_allowed(raw_url, allow_http=allow_http):
                    continue
                fid = f"{base}-{mirror_idx}"
                formats.append(
                    FormatDescriptor(
                        format_id=fid,
                        has_video=True,
                        has_audio=not video_only,
                        width=w,
                        height=h,
                        vcodec=codec,
                        acodec="none" if video_only else "aac",
                        ext="mp4",
                        tbr=tbr,
                        filesize=size,
                    )
                )
                sources[fid] = YtFormatSource(
                    url=raw_url,
                    protocol=urlsplit(raw_url).scheme.lower(),
                    ext="mp4",
                    headers=_tiktok_media_headers(raw_url, cookie_header),
                )
    if any(f.has_video and not f.has_audio for f in formats):
        formats += audio_formats
        sources.update(audio_sources)

    if not formats:
        v_codec = _tiktok_codec(video.get("codecType"))
        v_br = _int_like(video.get("bitrate"))
        v_tbr = round(v_br / 1000.0, 3) if v_br else None
        for base_name, field_key, offset in (("play", "playAddr", 0), ("download", "downloadAddr", 10)):
            for mirror_idx, raw_url in enumerate(_extract_url_list(video.get(field_key))):
                if mirror_idx + offset > 99 or not _url_allowed(raw_url, allow_http=allow_http):
                    continue
                fid = f"{base_name}-{mirror_idx + offset}"
                if fid in sources:
                    continue
                formats.append(
                    FormatDescriptor(
                        format_id=fid,
                        has_video=True,
                        has_audio=True,
                        width=v_width,
                        height=v_height,
                        vcodec=v_codec,
                        acodec="aac",
                        ext="mp4",
                        tbr=v_tbr,
                    )
                )
                sources[fid] = YtFormatSource(
                    url=raw_url,
                    protocol=urlsplit(raw_url).scheme.lower(),
                    ext="mp4",
                    headers=_tiktok_media_headers(raw_url, cookie_header),
                )

    if not formats:
        return None
    download_source = next(
        (
            YtFormatSource(
                url=url, protocol=urlsplit(url).scheme.lower(), ext="mp4",
                headers=_tiktok_media_headers(url, cookie_header),
            )
            for url in _extract_url_list(video.get("downloadAddr"))
            if _url_allowed(url, allow_http=allow_http)
        ),
        None,
    )  # fmt: skip
    return FastTikTokResult(
        post_id=post_id,
        is_photo=False,
        formats=formats,
        sources=sources,
        width=v_width,
        height=v_height,
        duration=duration,
        stats=tiktok_post_details(item),
        download_source=download_source,
    )


def parse_tiktok_html(
    html: str,
    post_id: str,
    *,
    cookie_header: str = "",
    allow_http: bool = False,
) -> FastTikTokResult | None:
    """Extract and parse `__UNIVERSAL_DATA_FOR_REHYDRATION__` JSON from a TikTok HTML page."""
    match = _TIKTOK_REHYDRATION_RE.search(html)
    if not match:
        return None
    try:
        data = json.loads(match.group(1))
    except ValueError:
        return None
    return parse_tiktok_rehydration(data, post_id, cookie_header=cookie_header, allow_http=allow_http)


def instagram_id_from_shortcode(shortcode: str) -> int | None:
    """Decode an Instagram shortcode into its numeric media PK."""
    if not shortcode or not _IG_SHORTCODE_RE.fullmatch(shortcode):
        return None
    code = shortcode[:-28] if len(shortcode) > 28 else shortcode
    if not code:
        return None
    value = 0
    for ch in code:
        digit = _IG_ALPHABET_MAP.get(ch)
        if digit is None:
            return None
        value = (value << 6) | digit
    return value if value > 0 else None


def _instagram_redirect_allowed(url: str, *, allow_http: bool, allowed_local_host: str | None = None) -> bool:
    if not _url_allowed(url, allow_http=allow_http):
        return False
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    if not allow_http:
        try:
            if parts.port not in (None, 443):
                return False
        except ValueError:
            return False
        return host_matches(host, _INSTAGRAM_HOSTS)
    return host_matches(host, _INSTAGRAM_HOSTS) or (allowed_local_host is not None and host == allowed_local_host)


def _instagram_cdn_url_ok(url: object, *, allow_http: bool) -> bool:
    if not isinstance(url, str) or not _url_allowed(url, allow_http=allow_http):
        return False
    if allow_http:
        return True
    try:
        return urlsplit(url).port in (None, 443)
    except ValueError:
        return False


def _instagram_restricted(meta: Any) -> bool:
    if not isinstance(meta, dict):
        return False
    audience = str(meta.get("audience") or "").lower()
    return (
        audience not in _IG_PUBLIC_AUDIENCES
        or bool(meta.get("subscription"))
        or bool(meta.get("subscription_media_visibility"))
    )


def _parse_iso_duration(raw: object) -> float | None:
    if not isinstance(raw, str):
        return None
    match = _ISO_DURATION_RE.fullmatch(raw.strip())
    if not match or not any(match.groups()):
        return None
    hours = float(match.group("h") or 0.0)
    minutes = float(match.group("m") or 0.0)
    seconds = float(match.group("s") or 0.0)
    total = hours * 3600.0 + minutes * 60.0 + seconds
    return total if (math.isfinite(total) and total > 0) else None


def _instagram_photo_ext(raw_url: str) -> str:
    tail = urlsplit(raw_url).path.rsplit("/", 1)[-1]
    ext = ""
    if "." in tail:
        cand = tail.rsplit(".", 1)[-1].lower()
        if cand in _IG_PHOTO_EXTS:
            ext = cand
    ext = ext or "jpg"
    if ext == "webp" and ("stp=dst-jpg" in raw_url or "stp=dst-jpegr" in raw_url):
        return "jpg"
    return ext


def _pick_instagram_photo(item: dict[str, Any], *, allow_http: bool) -> tuple[str, str, int | None, int | None] | None:
    versions = item.get("image_versions2")
    raw_candidates = versions.get("candidates") if isinstance(versions, dict) else None
    if not isinstance(raw_candidates, list):
        return None
    candidates = [
        c for c in raw_candidates if isinstance(c, dict) and _instagram_cdn_url_ok(c.get("url"), allow_http=allow_http)
    ]
    if not candidates:
        return None
    orig_w, orig_h = _pos_int(item.get("original_width")), _pos_int(item.get("original_height"))
    first = candidates[0]
    first_w, first_h = _pos_int(first.get("width")), _pos_int(first.get("height"))
    # Logged-out Relay photo items omit width/height on candidates[0] (the unscaled original) and list resized variants.
    if first_w is None and first_h is None:
        chosen = first
        width, height = orig_w, orig_h
    else:
        chosen = max(candidates, key=lambda c: (_pos_int(c.get("width")) or 0) * (_pos_int(c.get("height")) or 0))
        width = _pos_int(chosen.get("width")) or orig_w
        height = _pos_int(chosen.get("height")) or orig_h
    url = str(chosen["url"])
    ext = _instagram_photo_ext(url)
    if not _SAFE_EXT.fullmatch(ext):
        return None
    return url, ext, width, height


def parse_instagram_dash_manifest(
    dash_xml: str, *, allow_http: bool = False
) -> tuple[list[FormatDescriptor], dict[str, YtFormatSource], float | None]:
    """Parse Instagram's single-file ISO on-demand DASH XML into `FormatDescriptor` + `YtFormatSource`."""
    if not isinstance(dash_xml, str) or not dash_xml or len(dash_xml) > _MAX_INSTAGRAM_DASH_BYTES:
        return [], {}, None
    upper = dash_xml.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        return [], {}, None
    try:
        root = ET.fromstring(dash_xml)  # noqa: S314 - DTD/ENTITY rejected above; Python Expat never fetches external entities
    except ET.ParseError:
        return [], {}, None

    duration = _parse_iso_duration(root.attrib.get("mediaPresentationDuration"))
    formats: list[FormatDescriptor] = []
    sources: dict[str, YtFormatSource] = {}
    used_bases: set[str] = set()

    def _local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    for elem in root.iter():
        if duration is None and _local(elem.tag) == "Period":
            duration = _parse_iso_duration(elem.attrib.get("duration"))
        if _local(elem.tag) != "AdaptationSet":
            continue
        set_type = (elem.attrib.get("contentType") or elem.attrib.get("mimeType") or "").lower()
        for idx, rep in enumerate(child for child in elem if _local(child.tag) == "Representation"):
            if any(_local(sub.tag) in {"SegmentTemplate", "SegmentList"} for sub in rep):
                continue  # Multi-segment manifests cannot be fetched as one direct file.
            base_url = next(
                (sub.text.strip() for sub in rep if _local(sub.tag) == "BaseURL" and isinstance(sub.text, str)),
                "",
            )
            if not _instagram_cdn_url_ok(base_url, allow_http=allow_http):
                continue
            mime = (rep.attrib.get("mimeType") or set_type).lower()
            is_video = mime.startswith("video/") or set_type == "video"
            is_audio = (mime.startswith("audio/") or set_type == "audio") and not is_video
            if not is_video and not is_audio:
                continue
            codecs = (rep.attrib.get("codecs") or "").strip() or None
            bw = _int_like(rep.attrib.get("bandwidth"))
            tbr = round(bw / 1000.0, 3) if bw else None
            size = _int_like(rep.attrib.get("FBContentLength"))
            w = _int_like(rep.attrib.get("width")) if is_video else None
            h = _int_like(rep.attrib.get("height")) if is_video else None
            if "webm" in mime:
                ext = "webm"
            elif is_audio:
                ext = "m4a"
            else:
                ext = "mp4"
            raw_id = (rep.attrib.get("id") or "").strip()
            fid = _safe_format_base(f"dash_{raw_id}", f"dash_{'v' if is_video else 'a'}_{idx}", used_bases)
            formats.append(
                FormatDescriptor(
                    format_id=fid,
                    has_video=is_video,
                    has_audio=is_audio,
                    width=w,
                    height=h,
                    vcodec=codecs if is_video else "none",
                    acodec=codecs if is_audio else "none",
                    ext=ext,
                    tbr=tbr,
                    filesize=size,
                )
            )
            sources[fid] = YtFormatSource(
                url=base_url,
                protocol=urlsplit(base_url).scheme.lower(),
                ext=ext,
                headers={"Referer": INSTAGRAM_REFERER},
            )
    return formats, sources, duration


def _parse_instagram_video_formats(
    item: dict[str, Any], *, allow_http: bool
) -> tuple[list[FormatDescriptor], dict[str, YtFormatSource], float | None]:
    has_audio_flag = item.get("has_audio")
    dash_formats, dash_sources, dash_duration = parse_instagram_dash_manifest(
        item.get("video_dash_manifest") if isinstance(item.get("video_dash_manifest"), str) else "",
        allow_http=allow_http,
    )

    prog_formats: list[FormatDescriptor] = []
    prog_sources: dict[str, YtFormatSource] = {}
    used_bases = set(dash_sources)
    seen_urls: set[str] = set()
    raw_vids = item.get("video_versions")
    if isinstance(raw_vids, list):
        vcodec = str(item.get("video_codec") or "").strip() or None
        acodec = "none" if has_audio_flag is False else None
        has_audio = has_audio_flag is not False
        for idx, ver in enumerate(raw_vids):
            if not isinstance(ver, dict):
                continue
            raw_url = ver.get("url")
            if not _instagram_cdn_url_ok(raw_url, allow_http=allow_http):
                continue
            url = str(raw_url)
            if url in seen_urls:
                continue
            seen_urls.add(url)
            raw_id = ver.get("id") or ver.get("type") or idx
            fid = _safe_format_base(f"prog_{raw_id}", f"prog_{idx}", used_bases)
            # Never backfill original_width/height onto dimensionless progressive tracks when DASH has true dimensions.
            prog_formats.append(
                FormatDescriptor(
                    format_id=fid,
                    has_video=True,
                    has_audio=has_audio,
                    width=_pos_int(ver.get("width")),
                    height=_pos_int(ver.get("height")),
                    vcodec=vcodec,
                    acodec=acodec,
                    ext="mp4",
                )
            )
            prog_sources[fid] = YtFormatSource(
                url=url,
                protocol=urlsplit(url).scheme.lower(),
                ext="mp4",
                headers={"Referer": INSTAGRAM_REFERER},
            )

    # Never drop audio: if the post has audio and DASH lacks an audio track, keep muxed progressive only.
    dash_has_audio = any(f.has_audio and not f.has_video for f in dash_formats)
    if has_audio_flag is True and dash_formats and not dash_has_audio and prog_formats:
        formats = prog_formats
        sources = prog_sources
    else:
        formats = [*dash_formats, *prog_formats]
        sources = {**dash_sources, **prog_sources}
    duration = _float_like(item.get("video_duration")) or dash_duration
    return formats, sources, duration


def instagram_post_details(media: dict[str, Any]) -> PostDetails:
    caption = media.get("caption")
    desc_raw = caption.get("text") if isinstance(caption, dict) else caption
    counts_hidden = media.get("like_and_view_counts_disabled") is True
    views_raw = media.get("view_count") if media.get("view_count") is not None else media.get("play_count")
    return PostDetails(
        description=clean_post_description(desc_raw),
        likes=None if counts_hidden else parse_engagement_count(media.get("like_count")),
        comments=parse_engagement_count(media.get("comment_count")),
        shares=parse_engagement_count(media.get("share_count")),
        views=None if counts_hidden else parse_engagement_count(views_raw),
    )


def _iter_polaris_media(data: Any) -> list[dict[str, Any]]:
    """Iteratively collect `xig_polaris_media` objects from Relay JSON without deep recursion."""
    found: list[dict[str, Any]] = []
    stack: list[Any] = [data]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            pm = cur.get("xig_polaris_media")
            if isinstance(pm, dict):
                found.append(pm)
            for k, v in cur.items():
                if k != "xig_polaris_media" and isinstance(v, dict | list):
                    stack.append(v)
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, dict | list):
                    stack.append(v)
    return found


def parse_instagram_polaris(
    polaris: Any,
    shortcode: str,
    *,
    allow_http: bool = False,
) -> FastInstagramResult | None:
    """Parse Instagram's logged-out `xig_polaris_media` object for ONE exact public post."""
    if not isinstance(polaris, dict) or not _IG_SHORTCODE_RE.fullmatch(shortcode):
        return None
    expected_pk = str(instagram_id_from_shortcode(shortcode) or "")
    pm_code = str(polaris.get("code") or "")
    pm_pk = str(polaris.get("pk") or "")
    if pm_code and pm_code != shortcode:
        return None
    if not pm_code and pm_pk and expected_pk and pm_pk != expected_pk:
        return None

    media = polaris.get("if_not_gated_logged_out")
    gating = polaris.get("gating_ruling")
    if gating or media is None:
        if pm_code == shortcode or (expected_pk and pm_pk == expected_pk) or gating:
            raise BotError(
                ErrorCode.ACCESS_RESTRICTED, "Instagram gated post for logged-out viewers", reason="login_wall"
            )
        return None
    if not isinstance(media, dict):
        return None

    m_code = str(media.get("code") or "")
    m_pk = str(media.get("pk") or "")
    if m_code != shortcode and not (not m_code and expected_pk and m_pk == expected_pk):
        return None

    user = media.get("user")
    if isinstance(user, dict) and user.get("is_private") is True:
        raise BotError(ErrorCode.ACCESS_RESTRICTED, "Instagram post account is private", reason="not_public")
    if _instagram_restricted(media):
        raise BotError(ErrorCode.ACCESS_RESTRICTED, "Instagram post is not public", reason="not_public")

    raw_carousel = media.get("carousel_media")
    if isinstance(raw_carousel, list) and raw_carousel:
        raw_items = raw_carousel
        declared_raw = _pos_int(media.get("carousel_media_count"))
        declared = max(len(raw_items), declared_raw or 0)
    else:
        raw_items = [media]
        declared = 1

    items: list[FastInstagramItem] = []
    for idx, rec in enumerate(raw_items, 1):
        if not isinstance(rec, dict):
            continue
        if _instagram_restricted(rec):
            raise BotError(ErrorCode.ACCESS_RESTRICTED, "Instagram post item is not public", reason="not_public")
        item_id = str(rec.get("pk") or rec.get("id") or f"{shortcode}:{idx}")
        is_video_item = bool(rec.get("video_versions") or rec.get("video_dash_manifest")) or rec.get("media_type") == 2
        if is_video_item:
            formats, sources, dur = _parse_instagram_video_formats(rec, allow_http=allow_http)
            if formats:
                items.append(
                    FastInstagramItem(
                        num=idx,
                        kind=ItemKind.VIDEO,
                        source_item_id=item_id,
                        extension="mp4",
                        width=_pos_int(rec.get("original_width")),
                        height=_pos_int(rec.get("original_height")),
                        duration=dur,
                        formats=tuple(formats),
                        sources=sources,
                    )
                )
                continue
            if rec.get("media_type") == 2:
                continue  # Never substitute a video item's preview thumbnail for the missing video.
        photo = _pick_instagram_photo(rec, allow_http=allow_http)
        if photo is not None:
            p_url, p_ext, pw, ph = photo
            items.append(
                FastInstagramItem(
                    num=idx,
                    kind=ItemKind.PHOTO,
                    source_item_id=item_id,
                    url=p_url,
                    extension=p_ext,
                    width=pw,
                    height=ph,
                )
            )

    if not items:
        return None
    nums = [item.num for item in items]
    expected_count = max(max(nums), declared)
    count_verified = len(items) == expected_count and nums == list(range(1, expected_count + 1))
    return FastInstagramResult(
        shortcode=shortcode,
        items=items,
        expected_count=expected_count,
        count_verified=count_verified,
        stats=instagram_post_details(media),
    )


def _has_instagram_age_gate(data: Any) -> bool:
    """Detect Instagram's logged-out `PolarisErrorRoot` age-restriction props without matching 404 pages."""
    stack: list[Any] = [data]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            page_logging = cur.get("page_logging")
            if (
                cur.get("page_type") == "MEDIA"
                and isinstance(page_logging, dict)
                and page_logging.get("name") == "httpErrorPage"
            ):
                age = cur.get("restricted_age")
                if (type(age) is int and age > 0) or cur.get("failure_reason") == "MA":
                    return True
            for v in cur.values():
                if isinstance(v, dict | list):
                    stack.append(v)
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, dict | list):
                    stack.append(v)
    return False


def parse_instagram_html(
    html: str,
    shortcode: str,
    *,
    allow_http: bool = False,
) -> FastInstagramResult | None:
    """Extract and parse `xig_polaris_media` from an Instagram public post HTML page."""
    if not _IG_SHORTCODE_RE.fullmatch(shortcode):
        return None
    if "xig_polaris_media" in html:
        for match in _IG_SJS_RE.finditer(html):
            raw = match.group(1)
            if "xig_polaris_media" not in raw:
                continue
            try:
                data = json.loads(raw)
            except ValueError:
                continue
            for polaris in _iter_polaris_media(data):
                parsed = parse_instagram_polaris(polaris, shortcode, allow_http=allow_http)
                if parsed is not None:
                    return parsed
    if "httpErrorPage" in html and ("restricted_age" in html or "failure_reason" in html):
        for match in _IG_SJS_RE.finditer(html):
            raw = match.group(1)
            if "httpErrorPage" not in raw:
                continue
            try:
                data = json.loads(raw)
            except ValueError:
                continue
            if _has_instagram_age_gate(data):
                raise BotError(
                    ErrorCode.ACCESS_RESTRICTED, "Instagram age-restricted post", reason="login_wall"
                )
    return None


class FastApiClient:
    """Pooled async HTTP fast-path metadata client (keyless, SSRF-safe, zero-subprocess)."""

    def __init__(
        self,
        *,
        proxy: str | None = None,
        dns: Resolver | None = None,
        request_timeout: float = 7.0,
        connection_limit: int = 64,
        fxtwitter_base: str = FXTWITTER_BASE,
        vxtwitter_base: str = VXTWITTER_BASE,
        syndication_base: str = SYNDICATION_BASE,
        tiktok_base: str = TIKTOK_BASE,
        instagram_base: str = INSTAGRAM_BASE,
        allow_http: bool = False,
        connector_factory: Callable[[], aiohttp.BaseConnector] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._proxy = proxy
        self._dns = dns
        self._timeout = request_timeout
        self._conn_limit = max(16, connection_limit)
        self._fx_base = fxtwitter_base.rstrip("/")
        self._vx_base = vxtwitter_base.rstrip("/")
        self._syn_base = syndication_base.rstrip("/")
        self._tiktok_base = tiktok_base.rstrip("/")
        self._instagram_base = instagram_base.rstrip("/")
        self._allow_http = allow_http
        self._connector_factory = connector_factory
        self._clock = clock
        self._vx_retry_at: float = 0.0
        self._syn_403_streak: int = 0
        self._syn_retry_at: float = 0.0
        self._session: aiohttp.ClientSession | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            if self._connector_factory is not None:
                connector = self._connector_factory()
            elif self._proxy:
                connector = aiohttp.TCPConnector(
                    limit=self._conn_limit,
                    limit_per_host=min(32, self._conn_limit),
                    keepalive_timeout=60.0,
                    socket_factory=tuned_socket_factory,
                )
            else:
                connector = aiohttp.TCPConnector(
                    resolver=PinnedResolver(self._dns),
                    limit=self._conn_limit,
                    limit_per_host=min(32, self._conn_limit),
                    keepalive_timeout=60.0,
                    socket_factory=tuned_socket_factory,
                )
            # Stateless DummyCookieJar prevents stale TikTok cookies leaking across independent requests.
            self._session = aiohttp.ClientSession(
                connector=connector,
                trust_env=False,
                cookie_jar=aiohttp.DummyCookieJar(),
            )
        return self._session

    async def aclose(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    def _note_vx_status(self, status: int, retry_after: float | None = None) -> None:
        if status != 429:
            return
        base = _VX_429_PROXY_COOLDOWN_SECONDS if self._proxy else _VX_429_DIRECT_COOLDOWN_SECONDS
        cooldown = max(base, min(retry_after or base, _VX_429_MAX_COOLDOWN_SECONDS))
        self._vx_retry_at = max(self._vx_retry_at, self._clock() + cooldown)

    def _note_syn_status(self, status: int) -> None:
        if status == 403:
            self._syn_403_streak += 1
            if self._syn_403_streak >= _SYN_403_THRESHOLD:
                self._syn_retry_at = max(self._syn_retry_at, self._clock() + _SYN_403_COOLDOWN_SECONDS)
        elif status in {200, 404}:
            self._syn_403_streak = 0

    async def _get_json(self, url: str, deadline: Deadline) -> tuple[int, Any | None]:
        deadline.check()
        cap = min(self._timeout, deadline.remaining())
        timeout = aiohttp.ClientTimeout(total=cap, sock_connect=min(4.0, cap), sock_read=cap)
        try:
            async with self._get_session().get(
                url,
                headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
                allow_redirects=False,
                proxy=self._proxy,
                timeout=timeout,
            ) as resp:
                if resp.status == 429 and url.startswith(self._vx_base):
                    self._note_vx_status(429, parse_retry_after(resp.headers.get("Retry-After")))
                if resp.status != 200:
                    return resp.status, None
                return 200, await resp.json(content_type=None)
        except aiohttp.ClientConnectorError as exc:
            inner = exc.__cause__ or exc.__context__
            if isinstance(inner, BotError) and inner.reason != "dns":
                raise inner from None
            return 0, None
        except (aiohttp.ClientError, TimeoutError, OSError, ValueError):
            return 0, None

    async def discover_x(
        self, tweet_id: str, username: str | None, deadline: Deadline, *, hedge_delay: float = 1.5
    ) -> FastXResult | None:
        """Try FxTwitter first, hedge with VxTwitter, then fall back to X Syndication (or `None`)."""
        user_seg = username if (username and re.fullmatch(r"[A-Za-z0-9_]{1,15}", username)) else "i"
        fx_url = f"{self._fx_base}/{user_seg}/status/{tweet_id}"
        vx_url = f"{self._vx_base}/{user_seg}/status/{tweet_id}"
        tok = syndication_token(tweet_id)
        syn_url = f"{self._syn_base}/tweet-result?id={tweet_id}&lang=en&token={tok}"

        def _parse_fx(data: Any | None) -> FastXResult | None:
            return parse_fxtwitter(data, tweet_id, allow_http=self._allow_http) if data is not None else None

        def _parse_vx(data: Any | None) -> FastXResult | None:
            return parse_vxtwitter(data, tweet_id, allow_http=self._allow_http) if data is not None else None

        def _parse_syn(data: Any | None) -> FastXResult | None:
            return parse_syndication(data, tweet_id, allow_http=self._allow_http) if data is not None else None

        vx_allowed = self._clock() >= self._vx_retry_at
        fx_task: asyncio.Task[tuple[int, Any | None]] = asyncio.create_task(self._get_json(fx_url, deadline))
        vx_task: asyncio.Task[tuple[int, Any | None]] | None = None
        fx_status, fx_data, fx_res = 0, None, None
        vx_data, vx_res = None, None
        try:
            if not vx_allowed:
                # VxTwitter is in HTTP 429 cooldown: let its per-IP window reset instead of extending the limit.
                fx_status, fx_data = await fx_task
                fx_res = _parse_fx(fx_data)
                if fx_res is not None and fx_res.items:
                    return fx_res
            else:
                # Wait briefly for FxTwitter alone (multi-variant bitrates + cards) before hedging with VxTwitter.
                done, _ = await asyncio.wait({fx_task}, timeout=max(0.0, hedge_delay))
                if fx_task in done:
                    fx_status, fx_data = fx_task.result()
                    fx_res = _parse_fx(fx_data)
                    if fx_res is not None and fx_res.items:
                        return fx_res
                    vx_status, vx_data = await self._get_json(vx_url, deadline)
                    self._note_vx_status(vx_status)
                    vx_res = _parse_vx(vx_data)
                    if vx_res is not None and vx_res.items:
                        return vx_res
                else:
                    # FxTwitter is slow/stalled: hedge with VxTwitter while keeping FxTwitter in flight.
                    vx_task = asyncio.create_task(self._get_json(vx_url, deadline))
                    done, _ = await asyncio.wait({fx_task, vx_task}, return_when=asyncio.FIRST_COMPLETED)
                    if fx_task in done:
                        fx_status, fx_data = fx_task.result()
                        fx_res = _parse_fx(fx_data)
                        if fx_res is not None and fx_res.items:
                            return fx_res
                    if vx_task in done:
                        vx_status, vx_data = vx_task.result()
                        self._note_vx_status(vx_status)
                        vx_res = _parse_vx(vx_data)
                        if vx_res is not None and vx_res.items:
                            return vx_res
                    if fx_task not in done:
                        # If VxTwitter already confirmed text-only, give a slow FxTwitter a short grace window
                        # instead of stalling the whole timeout when FxTwitter is down or throttled.
                        if vx_res is not None and vx_res.text_only:
                            fx_done, _ = await asyncio.wait({fx_task}, timeout=1.5)
                            if fx_task in fx_done:
                                fx_status, fx_data = fx_task.result()
                                fx_res = _parse_fx(fx_data)
                                if fx_res is not None and fx_res.items:
                                    return fx_res
                        else:
                            fx_status, fx_data = await fx_task
                            fx_res = _parse_fx(fx_data)
                            if fx_res is not None and fx_res.items:
                                return fx_res
                    if vx_task not in done:
                        vx_status, vx_data = await vx_task
                        self._note_vx_status(vx_status)
                        vx_res = _parse_vx(vx_data)
                        if vx_res is not None and vx_res.items:
                            return vx_res

            # FxTwitter explicitly signals private/protected tweets with HTTP 401; stop once VxTwitter has no media.
            if fx_status == 401:
                return FastXResult(tweet_id=tweet_id, items=[], restricted=True)

            # Confirm text-only when VxTwitter positively parsed this exact tweet with no media/article/poll
            # and FxTwitter agreed, timed out/404'd, or returned a sensitive tweet without media/card/external.
            if vx_res is not None and vx_res.text_only:
                fx_tweet = fx_data.get("tweet") if isinstance(fx_data, dict) else None
                fx_sensitive_no_media = (
                    isinstance(fx_tweet, dict)
                    and str(fx_tweet.get("id") or "") == tweet_id
                    and not fx_tweet.get("media")
                    and not fx_tweet.get("external")
                    and not fx_tweet.get("card")
                    and not (
                        fx_tweet.get("retweeted") or fx_tweet.get("retweeted_status") or fx_tweet.get("is_retweet")
                    )
                )
                if fx_status in {0, 404} or (fx_res is not None and fx_res.text_only) or fx_sensitive_no_media:
                    return vx_res

            # Fallback fast-API check: X Syndication (skipped temporarily after repeated HTTP 403s).
            if self._clock() >= self._syn_retry_at:
                syn_status, syn_data = await self._get_json(syn_url, deadline)
                self._note_syn_status(syn_status)
                syn_res = _parse_syn(syn_data)
                if syn_res is not None and syn_res.items:
                    return syn_res
                if (
                    syn_res is not None
                    and syn_res.text_only
                    and (fx_status == 0 or (fx_res is not None and fx_res.text_only))
                ):
                    return syn_res
                if syn_res is not None and syn_res.not_found and fx_status in {0, 404}:
                    return syn_res
                if fx_status == 404 and syn_status == 404:
                    return FastXResult(tweet_id=tweet_id, items=[], not_found=True)
            return None
        finally:
            for task in (fx_task, vx_task):
                if task is not None and not task.done():
                    task.cancel()
            for task in (fx_task, vx_task):
                if task is not None:
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

    async def discover_tiktok(self, post_id: str, deadline: Deadline) -> FastTikTokResult | None:
        """Fetch TikTok web JSON; return `None` for a metadata miss or propagate a rate limit."""
        if not _TIKTOK_POST_ID_RE.fullmatch(post_id):
            return None
        current = f"{self._tiktok_base}/@i/video/{post_id}"
        local_host = (urlsplit(self._tiktok_base).hostname or "").lower().rstrip(".") if self._allow_http else None
        req_headers = {
            "User-Agent": TIKTOK_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        seen: set[str] = {current}
        set_cookies: list[str] = []
        for hops in range(_TIKTOK_MAX_REDIRECTS + 1):
            deadline.check()
            cap = min(self._timeout, deadline.remaining())
            timeout = aiohttp.ClientTimeout(total=cap, sock_connect=min(3.0, cap), sock_read=cap)
            try:
                async with self._get_session().get(
                    current,
                    headers=req_headers,
                    allow_redirects=False,
                    proxy=self._proxy,
                    timeout=timeout,
                ) as resp:
                    set_cookies.extend(resp.headers.getall("Set-Cookie", []))
                    if resp.status in _TIKTOK_REDIRECTS:
                        if hops >= _TIKTOK_MAX_REDIRECTS:
                            return None
                        loc = resp.headers.get("Location")
                        if not loc:
                            return None
                        next_url = urljoin(current, loc)
                        if next_url in seen or not _tiktok_redirect_allowed(
                            next_url, allow_http=self._allow_http, allowed_local_host=local_host
                        ):
                            return None
                        seen.add(next_url)
                        current = next_url
                        continue
                    if resp.status == 429:
                        raise BotError(
                            ErrorCode.RATE_LIMITED,
                            "TikTok metadata returned HTTP 429",
                            reason="http_429",
                            retry_after=parse_retry_after(resp.headers.get("Retry-After")),
                        )
                    if resp.status != 200:
                        return None
                    buf = bytearray()
                    async for chunk in resp.content.iter_chunked(65_536):
                        buf.extend(chunk)
                        if len(buf) > _MAX_TIKTOK_HTML_BYTES:
                            return None
                    html = buf.decode("utf-8", errors="replace")
                    cookie_header = _extract_cookie_header(set_cookies)
                    return parse_tiktok_html(html, post_id, cookie_header=cookie_header, allow_http=self._allow_http)
            except aiohttp.ClientConnectorError as exc:
                inner = exc.__cause__ or exc.__context__
                if isinstance(inner, BotError):
                    raise inner from None
                return None
            except (aiohttp.ClientError, TimeoutError, OSError, ValueError):
                return None
        return None

    async def _check_instagram_ruling(self, shortcode: str, deadline: Deadline) -> None:
        """Query Instagram's public ruling endpoint when a `/p/` shell page omits `xig_polaris_media`."""
        media_id = instagram_id_from_shortcode(shortcode)
        if media_id is None or deadline.expired():
            return
        if media_id >= (1 << 64):
            raise BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, "Instagram shortcode exceeds 64-bit media id")
        url = f"{self._instagram_base}/api/v1/web/get_ruling_for_content/?content_type=MEDIA&target_id={media_id}"
        cap = min(self._timeout, deadline.remaining())
        timeout = aiohttp.ClientTimeout(total=cap, sock_connect=min(3.0, cap), sock_read=cap)
        headers = {
            "User-Agent": INSTAGRAM_USER_AGENT,
            "X-IG-App-ID": _INSTAGRAM_APP_ID,
            "X-ASBD-ID": _INSTAGRAM_ASBD_ID,
            "X-IG-WWW-Claim": "0",
            "Origin": INSTAGRAM_BASE,
            "Accept": "*/*",
        }
        try:
            async with self._get_session().get(
                url,
                headers=headers,
                allow_redirects=False,
                proxy=self._proxy,
                timeout=timeout,
            ) as resp:
                if resp.status in {404, 410}:
                    raise BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, "Instagram post not found")
                if resp.status == 429:
                    raise BotError(
                        ErrorCode.RATE_LIMITED,
                        "Instagram ruling check returned HTTP 429",
                        reason="http_429",
                        retry_after=parse_retry_after(resp.headers.get("Retry-After")),
                    )
                if resp.status != 200:
                    return
                data = await resp.json(content_type=None)
        except BotError:
            raise
        except aiohttp.ClientConnectorError as exc:
            inner = exc.__cause__ or exc.__context__
            if isinstance(inner, BotError):
                raise inner from None
            return
        except (aiohttp.ClientError, TimeoutError, OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        msg = " ".join(str(data.get(k) or "").strip() for k in ("title", "description")).strip()
        if not msg:
            return
        low = msg.lower()
        if any(tok in low for tok in ("restricted", "age", "log in", "login", "private", "sensitive")):
            raise BotError(ErrorCode.ACCESS_RESTRICTED, "Instagram restricted post", reason="login_wall")
        if any(tok in low for tok in ("not found", "cannot be found", "unavailable", "removed", "deleted")):
            raise BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, "Instagram post unavailable")

    async def discover_instagram(self, shortcode: str, deadline: Deadline) -> FastInstagramResult | None:
        """Fetch an anonymous public Instagram `/p/` webpage and parse embedded `xig_polaris_media`."""
        if not _IG_SHORTCODE_RE.fullmatch(shortcode):
            return None
        current = f"{self._instagram_base}/p/{shortcode}/"
        local_host = (urlsplit(self._instagram_base).hostname or "").lower().rstrip(".") if self._allow_http else None
        req_headers = {
            "User-Agent": INSTAGRAM_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Sec-Fetch-Mode": "navigate",
        }
        seen: set[str] = {current}
        step_cap = max(self._timeout, 10.0) if self._timeout >= 5.0 else self._timeout
        for hops in range(_INSTAGRAM_MAX_REDIRECTS + 1):
            deadline.check()
            cap = min(step_cap, deadline.remaining())
            timeout = aiohttp.ClientTimeout(total=cap, sock_connect=min(3.0, cap), sock_read=cap)
            try:
                async with self._get_session().get(
                    current,
                    headers=req_headers,
                    allow_redirects=False,
                    proxy=self._proxy,
                    timeout=timeout,
                ) as resp:
                    if resp.status in _INSTAGRAM_REDIRECTS:
                        loc = resp.headers.get("Location")
                        if not loc:
                            return None
                        next_url = urljoin(current, loc)
                        next_path = (urlsplit(next_url).path or "").lower()
                        if next_path.startswith("/challenge"):
                            raise BotError(
                                ErrorCode.RATE_LIMITED, "Instagram redirected to challenge", reason="challenge"
                            )
                        if next_path.startswith("/accounts/login"):
                            raise BotError(
                                ErrorCode.ACCESS_RESTRICTED, "Instagram redirected to login", reason="login_wall"
                            )
                        if hops >= _INSTAGRAM_MAX_REDIRECTS:
                            return None
                        if next_url in seen or not _instagram_redirect_allowed(
                            next_url, allow_http=self._allow_http, allowed_local_host=local_host
                        ):
                            return None
                        seen.add(next_url)
                        current = next_url
                        continue
                    if resp.status == 429:
                        raise BotError(
                            ErrorCode.RATE_LIMITED,
                            "Instagram metadata returned HTTP 429",
                            reason="http_429",
                            retry_after=parse_retry_after(resp.headers.get("Retry-After")),
                        )
                    if resp.status in {404, 410}:
                        raise BotError(
                            ErrorCode.NOT_FOUND_OR_EXPIRED, f"Instagram metadata returned HTTP {resp.status}"
                        )
                    if resp.status == 401:
                        raise BotError(
                            ErrorCode.ACCESS_RESTRICTED,
                            "Instagram metadata returned HTTP 401",
                            reason="http_unauthorized",
                        )
                    if resp.status == 403:
                        raise BotError(ErrorCode.ACCESS_RESTRICTED, "Instagram metadata returned HTTP 403")
                    if resp.status != 200:
                        return None
                    buf = bytearray()
                    async for chunk in resp.content.iter_chunked(65_536):
                        buf.extend(chunk)
                        if len(buf) > _MAX_INSTAGRAM_HTML_BYTES:
                            return None
                    html = buf.decode("utf-8", errors="replace")
            except BotError:
                raise
            except aiohttp.ClientConnectorError as exc:
                inner = exc.__cause__ or exc.__context__
                if isinstance(inner, BotError):
                    raise inner from None
                return None
            except (aiohttp.ClientError, TimeoutError, OSError, ValueError):
                return None

            parsed = parse_instagram_html(html, shortcode, allow_http=self._allow_http)
            if parsed is not None:
                return parsed
            await self._check_instagram_ruling(shortcode, deadline)
            if len(shortcode) > 28:
                raise BotError(
                    ErrorCode.ACCESS_RESTRICTED, "Instagram private long-shortcode post", reason="not_public"
                )
            return None
        return None
