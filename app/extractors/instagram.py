"""Instagram adapter (T03.6 photo/Reel/video, T03.7 carousels, T03.8 individual public Stories).

Policy that matters:

* Posts, Reels and carousels start anonymously. An optional separate Reel session lets allowlisted
  Telegram owners retry a login or access error for one exact Reel on a verified public profile.
* Stories need an ordinary owner-authorised session (mounted read-only, worker only). Because a
  session can also see non-public content, a Story is fetched only after PROVING it is public:
    1. the account is public: `/info` must report `is_private` as exactly False (missing = unknown =
       refuse; True = refuse);
    2. gallery-dl returned exactly ONE item and its id equals the Story id in the link (it fetches the
       whole reel internally; we do not trust it to have filtered);
    3. the item carries no Close-Friends / subscriber audience marker.
  Highlights, Story trays and other users' Stories are never requested.
* Carousels keep source order by gallery-dl's own item numbers; a silently skipped item (a gap in the
  numbering or a `Missing media` warning) makes the result `partial` instead of complete.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from app.core.contracts import (
    Access,
    DeliveryMode,
    ExtractionRequest,
    FormatDescriptor,
    ItemDescriptor,
    ItemFailure,
    ItemKind,
    Platform,
    PostDetails,
    PostManifest,
    PostType,
    clean_post_description,
    parse_engagement_count,
)
from app.core.deadline import Deadline
from app.core.errors import BotError, ErrorCode
from app.extractors.base import (
    PHOTO_EXT,
    Discovered,
    DiscoveryCache,
    ExtractionContext,
    FetchedItem,
    FetchOutcome,
    build_gd_items,
    check_item_limit,
    fetch_via_gallerydl,
    fetch_ytdlp_video,
    gaps_in_numbering,
    manifest_items,
)
from app.extractors.direct_download import DirectDownloadUnavailable, DirectTarget, FileTooLargeDirect
from app.extractors.fast_api import INSTAGRAM_REFERER, FastInstagramItem
from app.extractors.gallerydl_runner import GalleryDlRunner
from app.extractors.ytdlp_runner import YtFormatSource
from app.logging_setup import log_event
from app.media.probe import mp4_video_track
from app.media.quality import _codec_family, is_native_video, native_video_codecs, select_format
from app.services.cleanup import WorkspaceManager

log = logging.getLogger(__name__)
_POST_CODE = re.compile(r"/(?:p|reel|reels|tv)/(?P<code>[A-Za-z0-9_\-]+)/?$")
_STORY = re.compile(r"/stories/(?P<user>[A-Za-z0-9._]+)/(?P<id>\d+)/?$")
_USERNAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._]{0,29}")
GD_OPTIONS = {"audio": "false", "covers": "false", "previews": "false"}
_FALLBACK_CODES = frozenset({ErrorCode.EXTRACTOR_CHANGED, ErrorCode.UNSUPPORTED_POST})
_PUBLIC_AUDIENCES = frozenset({"", "public", "default", "everyone"})
_CAROUSEL_VIDEO_CONCURRENCY = 2
_CAROUSEL_OMISSION_CODES = frozenset(
    {ErrorCode.NOT_FOUND_OR_EXPIRED, ErrorCode.EXTRACTOR_CHANGED, ErrorCode.FILE_TOO_LARGE}
)
# The progressive MP4's sample description sits in its first kilobyte; 32 KiB leaves room for odd layouts.
_PROGRESSIVE_HEAD_BYTES = 32 << 10
_PROGRESSIVE_CODECS = {"avc1": "avc1", "avc3": "avc1", "hvc1": "hvc1", "hev1": "hvc1", "vp09": "vp09", "av01": "av01"}
# 720p-class floor for optional INSTAGRAM_PREFER_NATIVE_H264 speed mode:
# 680 allows minor non-16:9 rounding (e.g. 1276x718); 1200 covers 720p-class ultrawide (e.g. 1280x534).
_NATIVE_PROGRESSIVE_MIN_SHORT_EDGE = 680
_NATIVE_PROGRESSIVE_MIN_LONG_EDGE = 1200
# At equal resolution, allow ready-made H.264 within 80% of VP9 DASH bitrate (still higher than CRF 25 re-encode).
_SAME_RES_PROGRESSIVE_MIN_RATIO = 0.80


class _FastInstagramVideoFallback(Exception):
    """Raised when fast-path direct Instagram video download cannot complete and must fall back."""


class _NoSubprocessYtDlp:
    """Prevents `fetch_ytdlp_video` from invoking `yt-dlp -f` with a fast-path synthetic format_id."""

    async def download(self, *_args: object, **_kwargs: object) -> list[Path]:
        raise _FastInstagramVideoFallback()


def instagram_kind(meta: Any) -> ItemKind | None:
    """Photo/video from a gallery-dl Instagram file record. `video_url` is the authoritative video flag."""
    if meta.get("audio_url") and not meta.get("video_url") and not meta.get("display_url"):
        return None
    if meta.get("video_url"):
        return ItemKind.VIDEO
    if str(meta.get("extension") or "").lower() in PHOTO_EXT:
        return ItemKind.PHOTO
    return None


def restricted_marker(meta: Any) -> bool:
    """Close-Friends / subscriber content must never be delivered, whatever our session can see."""
    audience = str(meta.get("audience") or "").lower()
    return audience not in _PUBLIC_AUDIENCES or bool(meta.get("subscription"))


def _can_retry_with_session(err: BotError) -> bool:
    """Retry only on logged-out login/age gates, never on already-proven private or restricted audiences."""
    if err.code is ErrorCode.AUTH_REQUIRED:
        return True
    return err.code is ErrorCode.ACCESS_RESTRICTED and err.reason not in {
        "not_public",
        "private_account",
        "restricted_audience",
    }


class InstagramAdapter:
    platform = Platform.INSTAGRAM

    def __init__(
        self,
        ctx: ExtractionContext,
        cache: DiscoveryCache | None = None,
        *,
        reel_gallerydl: GalleryDlRunner | None = None,
        reel_owner_ids: frozenset[int] = frozenset(),
        public_session_gallerydl: GalleryDlRunner | None = None,
    ) -> None:
        self.ctx = ctx
        self.cache = cache or DiscoveryCache()
        self._reel_gallerydl = reel_gallerydl
        self._reel_owner_ids = reel_owner_ids
        self._public_session_gallerydl = public_session_gallerydl

    # ------------------------------------------------------------------ discover
    async def discover(self, request: ExtractionRequest, workspace: Path, deadline: Deadline) -> PostManifest:
        hint = request.post_hint
        if hint == "story":
            found = await self._discover_story(request, workspace, deadline)
        else:
            m = _POST_CODE.search(request.extraction_url)
            if not m:
                raise BotError(ErrorCode.UNSUPPORTED_POST, "not an instagram post url")
            code = m.group("code")
            expect_video = hint == "reel"
            try:
                if expect_video:
                    found = await self._discover_anonymous_reel(request, code, workspace, deadline)
                else:
                    found = None
                    if self.ctx.fast_api is not None:
                        found = await self._discover_fast_instagram(
                            code, deadline, expect_video=False, media_mode=request.delivery_mode is DeliveryMode.MEDIA
                        )
                    if found is None:
                        found = await self._discover_post(request, code, workspace, deadline, expect_video=False)
            except BotError as err:
                session = self._session_runner(request)
                if session is None or not _can_retry_with_session(err):
                    if err.code is ErrorCode.AUTH_REQUIRED:
                        raise BotError(ErrorCode.ACCESS_RESTRICTED, err.detail, reason="login_wall") from None
                    raise
                runner, public_verified = session
                try:
                    found = await self._discover_post(
                        request,
                        code,
                        workspace,
                        deadline,
                        expect_video=expect_video,
                        signed_in_runner=runner,
                        public_verified=public_verified,
                    )
                except BotError as session_err:
                    if session_err.code is ErrorCode.AUTH_REQUIRED:
                        log_event(
                            log,
                            logging.WARNING,
                            "configured Instagram session could not authenticate for gated post",
                            post_hint=hint,
                        )
                        raise BotError(
                            ErrorCode.ACCESS_RESTRICTED, session_err.detail, reason="login_wall"
                        ) from None
                    raise
        self.cache.put(request.job_id, found)
        return found.manifest

    def _session_runner(self, request: ExtractionRequest) -> tuple[GalleryDlRunner, bool] | None:
        if request.post_hint not in {"reel", "post"}:
            return None
        if self._public_session_gallerydl is not None:
            return self._public_session_gallerydl, True
        if (
            self._reel_gallerydl is not None
            and request.owner_id > 0
            and request.owner_id == request.chat_id
            and request.owner_id in self._reel_owner_ids
        ):
            return self._reel_gallerydl, False
        return None

    async def _discover_anonymous_reel(
        self, request: ExtractionRequest, code: str, workspace: Path, deadline: Deadline
    ) -> Discovered:
        preview_err: BotError | None = None
        if self.ctx.fast_api is not None:
            try:
                fast_found = await self._discover_fast_instagram(
                    code, deadline, expect_video=True, media_mode=request.delivery_mode is DeliveryMode.MEDIA
                )
            except BotError as err:
                if err.code is ErrorCode.EXTRACTOR_CHANGED and err.reason == "preview_only":
                    preview_err = err
                else:
                    raise
            else:
                if fast_found is not None:
                    return fast_found
        try:
            return await self._discover_reel(request, code, workspace, deadline)
        except BotError as err:
            if not (err.fallback_allowed and err.code in _FALLBACK_CODES):
                raise
            if preview_err is not None:
                raise preview_err from None
        return await self._discover_post(request, code, workspace, deadline, expect_video=True)

    async def _size_progressive(self, item: FastInstagramItem, deadline: Deadline) -> list[FormatDescriptor]:
        """Give Instagram's ready-made progressive MP4 its real resolution so that it can be ranked.

        The page does not say how large that file is, so it ranked below every DASH track - including VP9
        tracks that Media mode then has to re-encode to H.264 on CPU (slow, and a second lossy generation).
        The file's first bytes state its dimensions and codec.

        By default (`ctx.instagram_prefer_native_h264=False`), resolution stays strictly first: a
        same-resolution native progressive MP4 wins over VP9 when its bitrate is at least 80% of the
        outranked VP9 DASH track (avoiding a slower, lower-bitrate second-generation re-encode), while
        higher-resolution VP9 DASH tracks still win on resolution. When `ctx.instagram_prefer_native_h264`
        is enabled, any ready-made native MP4 meeting the 720p-class floor is preferred over higher-res
        VP9/AV1 DASH tracks to skip CPU transcoding and enable direct Telegram URL delivery.
        """
        formats = list(item.formats)
        downloader = self.ctx.downloader
        has_dash_audio = any(f.has_audio and not f.has_video for f in formats)
        blind = [
            f for f in formats if f.has_video and (f.has_audio or not has_dash_audio) and not (f.width and f.height)
        ]
        if downloader is None or len(blind) != 1:
            return formats
        progressive = blind[0]
        try:
            top = select_format(formats).video
        except BotError:
            return formats
        native_codecs = native_video_codecs(native_hevc=self.ctx.native_hevc)
        if top is None or top is progressive or _codec_family(top.vcodec) in native_codecs:
            return formats  # the pick already plays as it is: leave the ranking alone
        source = item.sources.get(progressive.format_id)
        if source is None or not source.url.startswith("https://"):
            return formats
        try:
            head = await downloader.read_head(
                source.url, deadline, headers=source.headers, max_bytes=_PROGRESSIVE_HEAD_BYTES
            )
        except BotError:
            return formats  # an optional look must never be what fails the post
        track = mp4_video_track(head[0]) if head is not None else None
        codec = _PROGRESSIVE_CODECS.get(track[2]) if track is not None else None
        if head is None or track is None or codec is None:
            return formats
        width, height, _fourcc = track
        size = head[1]
        tbr = round(size * 8 / 1000 / item.duration, 3) if (size and item.duration) else None
        prog_pixels = width * height
        top_pixels = (top.width or 0) * (top.height or 0)
        meets_native_floor = (
            prog_pixels >= top_pixels > 0
            or min(width, height) >= _NATIVE_PROGRESSIVE_MIN_SHORT_EDGE
            or max(width, height) >= _NATIVE_PROGRESSIVE_MIN_LONG_EDGE
        )
        prefer_native = (
            self.ctx.instagram_prefer_native_h264
            and _codec_family(codec) in native_codecs
            and size is not None
            and size > 0
            and meets_native_floor
        )
        described = progressive.model_copy(
            update={"width": width, "height": height, "vcodec": codec, "filesize": size, "tbr": tbr}
        )
        if prefer_native:
            if self.ctx.file_cap_bytes is None or size <= self.ctx.file_cap_bytes:
                return [
                    described if f is progressive else f
                    for f in formats
                    if not (
                        f.has_video
                        and not f.has_audio
                        and _codec_family(f.vcodec) not in native_codecs
                        and (f.width or 0) * (f.height or 0) > prog_pixels
                    )
                ]
            return [described if f is progressive else f for f in formats]
        outranked = [
            f.tbr or 0.0
            for f in formats
            if f.has_video and not f.has_audio and (f.width or 0) * (f.height or 0) <= prog_pixels
        ]
        min_ratio = _SAME_RES_PROGRESSIVE_MIN_RATIO if prog_pixels >= top_pixels > 0 else 1.0
        if outranked and max(outranked) * min_ratio > (tbr or 0.0):
            return formats
        return [described if f is progressive else f for f in formats]

    async def _discover_fast_instagram(
        self, code: str, deadline: Deadline, *, expect_video: bool, media_mode: bool = False
    ) -> Discovered | None:
        assert self.ctx.fast_api is not None
        fast = await self.ctx.fast_api.discover_instagram(code, deadline)
        if fast is None:
            return None
        declared = fast.expected_count or len(fast.items)
        check_item_limit(max(len(fast.items), declared), self.ctx.max_items)
        if expect_video and not any(item.kind is ItemKind.VIDEO for item in fast.items):
            raise BotError(ErrorCode.EXTRACTOR_CHANGED, "reel resolved to a photo only", reason="preview_only")

        # Original mode keeps the source tracks untouched, so only Media mode has a re-encode to avoid.
        videos = [item for item in fast.items if item.kind is ItemKind.VIDEO] if media_mode else []
        sized = dict(
            zip(
                (item.num for item in videos),
                await asyncio.gather(*(self._size_progressive(item, deadline) for item in videos)),
                strict=True,
            )
        )

        descriptors: list[ItemDescriptor] = []
        nums: dict[int, int] = {}
        urls: dict[int, tuple[str, str]] = {}
        durations: dict[int, float] = {}
        item_sources: dict[int, dict[str, YtFormatSource]] = {}
        direct_telegram_ok = False
        dropped_video = False

        for item in fast.items:
            pos = item.num - 1
            if item.kind is ItemKind.PHOTO:
                nums[pos] = item.num
                urls[pos] = (item.url, item.extension)
                descriptors.append(
                    ItemDescriptor(
                        source_item_id=item.source_item_id,
                        position=pos,
                        kind=ItemKind.PHOTO,
                        width=item.width,
                        height=item.height,
                    )
                )
                continue

            formats = sized.get(item.num) or list(item.formats)
            try:
                choice = select_format(formats)
            except BotError:
                dropped_video = True
                continue
            nums[pos] = item.num
            item_sources[pos] = dict(item.sources)
            if item.duration:
                durations[pos] = item.duration
            width = (choice.video.width if choice.video else None) or item.width
            height = (choice.video.height if choice.video else None) or item.height
            descriptors.append(
                ItemDescriptor(
                    source_item_id=item.source_item_id,
                    position=pos,
                    kind=ItemKind.VIDEO,
                    width=width,
                    height=height,
                    candidate_formats=formats,
                )
            )
            if len(fast.items) == 1 and fast.count_verified and not choice.merge and choice.video is not None:
                src = item.sources.get(choice.video.format_id)
                ext = ((src.ext if src else None) or choice.video.ext or "").lower()
                native_ok = is_native_video(
                    container=ext,
                    video_codec=choice.video.vcodec or "h264",
                    audio_codec=None
                    if (not choice.video.acodec or choice.video.acodec == "none")
                    else choice.video.acodec,
                    pix_fmt=None,
                    native_hevc=self.ctx.native_hevc,
                )
                if (
                    src is not None
                    and (src.protocol or "https").lower() == "https"
                    and src.url.startswith("https://")
                    and native_ok
                    and not any(k.lower() == "cookie" for k in src.headers)
                ):
                    urls[pos] = (src.url, ext)
                    direct_telegram_ok = True

        if not descriptors:
            return None
        if expect_video and not any(d.kind is ItemKind.VIDEO for d in descriptors):
            raise BotError(ErrorCode.EXTRACTOR_CHANGED, "reel resolved to a photo only", reason="preview_only")
        expected_count = max(declared, max(nums.values()))
        count_verified = fast.count_verified and not dropped_video and len(descriptors) == expected_count
        manifest = PostManifest(
            platform=Platform.INSTAGRAM,
            post_id=code,
            post_type=(
                PostType.CAROUSEL
                if expected_count > 1 or len(descriptors) > 1
                else (PostType.VIDEO if descriptors[0].kind is ItemKind.VIDEO else PostType.PHOTO)
            ),
            access=Access.PERMITTED_PUBLIC,
            expected_count=expected_count,
            count_verified=count_verified,
            items=descriptors,
            post_details=fast.stats,
        )
        return Discovered(
            manifest,
            "fast_instagram",
            nums=nums,
            urls=urls,
            durations=durations,
            direct_telegram_ok=direct_telegram_ok,
            yt_sources=item_sources.get(0, {}),
            yt_duration=durations.get(0),
            item_sources=item_sources,
            hint="reel" if expect_video else "post",
        )

    async def _discover_reel(
        self, request: ExtractionRequest, code: str, workspace: Path, deadline: Deadline
    ) -> Discovered:
        info = await self.ctx.ytdlp.discover(
            request.extraction_url, workspace, deadline, hint="reel", session_supported=True
        )
        entry = info.entries[0] if len(info.entries) == 1 else None
        if entry is None or (entry.id != code and entry.display_id != code):
            raise BotError(ErrorCode.EXTRACTOR_CHANGED, "yt-dlp did not return exactly the requested reel")
        # Instagram logged-out GraphQL omits width/height on progressive `video_versions`, while yt-dlp
        # populates `entry.width`/`entry.height` from its top DASH track (e.g. Chunk8-jurw: 480x854
        # progressive vs 720x1280 avc1 DASH). Never backfill entry dimensions onto dimensionless formats
        # when any dimensioned track exists, or we would silently downscale higher-res DASH tracks.
        choice = select_format(entry.formats)
        width = (choice.video.width if choice.video else None) or entry.width
        height = (choice.video.height if choice.video else None) or entry.height
        manifest = PostManifest(
            platform=Platform.INSTAGRAM,
            post_id=code,
            post_type=PostType.VIDEO,
            access=Access.PERMITTED_PUBLIC,
            expected_count=1,
            count_verified=True,
            post_details=entry.post_details,
            items=[
                ItemDescriptor(
                    source_item_id=code,
                    position=0,
                    kind=ItemKind.VIDEO,
                    width=width,
                    height=height,
                    candidate_formats=entry.formats,
                )
            ],
        )
        urls: dict[int, tuple[str, str]] = {}
        direct_telegram_ok = False
        if not choice.merge and choice.video is not None:
            src = entry.sources.get(choice.video.format_id)
            ext = ((src.ext if src else None) or choice.video.ext or "").lower()
            native_ok = is_native_video(
                container=ext,
                video_codec=choice.video.vcodec or "h264",
                audio_codec=None if (not choice.video.acodec or choice.video.acodec == "none") else choice.video.acodec,
                pix_fmt=None,
                native_hevc=self.ctx.native_hevc,
            )
            if (
                src is not None
                and (src.protocol or "https").lower() == "https"
                and src.url.startswith("https://")
                and native_ok
                and not any(k.lower() == "cookie" for k in src.headers)
            ):
                urls[0] = (src.url, ext)
                direct_telegram_ok = True
        return Discovered(
            manifest,
            "ytdlp",
            nums={0: 1},
            urls=urls,
            durations={0: entry.duration} if entry.duration else {},
            direct_telegram_ok=direct_telegram_ok,
            yt_info_json=info.info_json,
            yt_sources=entry.sources,
            yt_duration=entry.duration,
            hint="reel",
        )

    async def _discover_post(
        self,
        request: ExtractionRequest,
        code: str,
        workspace: Path,
        deadline: Deadline,
        *,
        expect_video: bool,
        signed_in_runner: GalleryDlRunner | None = None,
        public_verified: bool = False,
    ) -> Discovered:
        gallerydl = signed_in_runner or self.ctx.gallerydl
        signed_in = signed_in_runner is not None
        dump = await gallerydl.discover(
            request.extraction_url, workspace, deadline, options=GD_OPTIONS,
            hint="reel" if (signed_in and expect_video) else "post",
            use_cookies=signed_in, session_supported=signed_in,
        )  # fmt: skip
        directory = dump.directories[0] if dump.directories else {}
        if str(directory.get("post_shortcode") or "") != code:
            raise BotError(ErrorCode.EXTRACTOR_CHANGED, "gallery-dl returned a different or unidentified post")
        if dump.warnings.private_hint or any(restricted_marker(f) for f in dump.files):
            raise BotError(ErrorCode.ACCESS_RESTRICTED, "post is not public", reason="not_public")
        items = build_gd_items(
            dump.files, identity=lambda m, i: str(m.get("media_id") or f"{code}:{i + 1}"), kind_of=instagram_kind
        )
        if not items:
            raise BotError(ErrorCode.UNSUPPORTED_POST, "post has no photos or videos", reason="no_media")
        if expect_video and not any(i.kind is ItemKind.VIDEO for i in items):
            # A /reel/ link must yield a video; a photo here is a preview image standing in for it.
            raise BotError(ErrorCode.EXTRACTOR_CHANGED, "reel resolved to a photo only", reason="preview_only")
        if signed_in:
            if expect_video:
                if (
                    len(dump.files) != 1
                    or len(items) != 1
                    or items[0].kind is not ItemKind.VIDEO
                    or items[0].num != 1
                    or dump.files[0].get("shortcode") != code
                    or directory.get("sidecar_media_id")
                    or dump.warnings.skipped_media
                ):
                    raise BotError(
                        ErrorCode.EXTRACTOR_CHANGED, "signed-in Reel lookup did not return exactly one video"
                    )
            else:
                if dump.warnings.skipped_media:
                    raise BotError(ErrorCode.EXTRACTOR_CHANGED, "signed-in post lookup skipped media")
                for file_meta in dump.files:
                    f_post = str(file_meta.get("post_shortcode") or "")
                    f_code = str(file_meta.get("shortcode") or "")
                    if (f_post and f_post != code) or (not f_post and f_code and f_code != code):
                        raise BotError(ErrorCode.EXTRACTOR_CHANGED, "signed-in post lookup returned another post")
            if restricted_marker(directory):
                raise BotError(ErrorCode.ACCESS_RESTRICTED, reason="restricted_audience")
            await self._verify_reel_profile(gallerydl, directory, workspace, deadline)
        check_item_limit(len(items), self.ctx.max_items)
        nums = [i.num for i in items]
        gaps = gaps_in_numbering(nums)
        # gallery-dl may count the Reel's separate background music even with audio downloads disabled.
        declared = 1 if (signed_in and expect_video) else directory.get("count")
        warned = dump.warnings.skipped_media
        manifest = PostManifest(
            platform=Platform.INSTAGRAM,
            post_id=code,
            post_type=(
                PostType.CAROUSEL
                if len(items) > 1
                else (PostType.VIDEO if items[0].kind is ItemKind.VIDEO else PostType.PHOTO)
            ),
            access=Access.PERMITTED_PUBLIC if (not signed_in or public_verified) else Access.PERMITTED_OWNER,
            expected_count=max(max(nums), declared if isinstance(declared, int) else 0),
            # gallery-dl's `count` is computed AFTER it drops items, so it proves nothing by itself;
            # completeness rests on "no numbering gap and no skip warning".
            count_verified=not gaps and not warned,
            skipped_media_warning=warned,
            items=manifest_items(items),
            post_details=PostDetails(
                description=clean_post_description(directory.get("description")),
                # gallery-dl defaults its `likes` field to zero when the count was not exposed.
                likes=parse_engagement_count(directory.get("like_count", directory.get("likes") or None)),
                comments=parse_engagement_count(directory.get("comment_count")),
                shares=parse_engagement_count(directory.get("share_count")),
                views=parse_engagement_count(directory.get("view_count")),
            ),
        )
        all_direct = bool(items) and all(i.url and i.scheme != "ytdl" for i in items)
        return Discovered(
            manifest,
            "gallerydl",
            nums={i.num - 1: i.num for i in items},
            schemes={i.num - 1: i.scheme for i in items},
            urls={i.num - 1: (i.url, i.extension) for i in items if i.url},
            direct_telegram_ok=all_direct and not signed_in,
            use_cookies=signed_in,
            hint="reel" if (signed_in and expect_video) else "post",
        )

    async def _verify_reel_profile(
        self, gallerydl: GalleryDlRunner, directory: dict, workspace: Path, deadline: Deadline
    ) -> None:
        username = directory.get("username")
        owner_id = str(directory.get("owner_id") or "")
        if not isinstance(username, str) or not _USERNAME.fullmatch(username) or not owner_id.isdecimal():
            raise BotError(ErrorCode.ACCESS_RESTRICTED, reason="visibility_unknown")
        info = await gallerydl.discover(
            f"https://www.instagram.com/{username}/info/",
            workspace, deadline, options={}, use_cookies=True, hint="reel", session_supported=True, allow_empty=True,
        )  # fmt: skip
        profile = info.directories[0] if info.directories else {}
        if (
            str(profile.get("username") or "").lower() != username.lower()
            or str(profile.get("pk") or profile.get("id") or "") != owner_id
            or profile.get("is_private") is not False
        ):
            raise BotError(ErrorCode.ACCESS_RESTRICTED, reason="visibility_unknown")

    async def _discover_story(self, request: ExtractionRequest, workspace: Path, deadline: Deadline) -> Discovered:
        m = _STORY.search(request.extraction_url)
        if not m:
            raise BotError(ErrorCode.UNSUPPORTED_POST, "not an individual story url", reason="story_id_required")
        user, story_id = m.group("user"), m.group("id")

        # 1. Prove the account is public BEFORE looking at any of its Stories.
        info = await self.ctx.gallerydl.discover(
            f"https://www.instagram.com/{user}/info/",
            workspace,
            deadline,
            options={},
            use_cookies=True,
            hint="story",
            session_supported=True,
            allow_empty=True,
        )
        profile = info.directories[0] if info.directories else {}
        if str(profile.get("username") or "").lower() != user.lower():
            raise BotError(ErrorCode.EXTRACTOR_CHANGED, "profile lookup returned a different account")
        is_private = profile.get("is_private")
        if is_private is True:
            raise BotError(ErrorCode.ACCESS_RESTRICTED, "account is private", reason="private_account")
        if is_private is not False:
            raise BotError(
                ErrorCode.ACCESS_RESTRICTED, "cannot verify the account is public", reason="visibility_unknown"
            )

        # 2. Fetch metadata for exactly the requested Story and check identity ourselves.
        dump = await self.ctx.gallerydl.discover(
            request.extraction_url,
            workspace,
            deadline,
            options=GD_OPTIONS,
            use_cookies=True,
            hint="story",
            session_supported=True,
        )
        directory = dump.directories[0] if dump.directories else {}
        if str(directory.get("type") or "") != "story":
            raise BotError(
                ErrorCode.UNSUPPORTED_POST,
                "not a story (highlights are not supported)",
                reason="highlights_unsupported",
            )
        items = build_gd_items(
            dump.files, identity=lambda meta, i: str(meta.get("media_id") or ""), kind_of=instagram_kind
        )
        if len(items) != 1:
            # gallery-dl fetches the user's whole reel; if it did not narrow it to our Story we must
            # not guess which item was meant.
            raise BotError(ErrorCode.EXTRACTOR_CHANGED, "story lookup did not return exactly one item")
        item = items[0]
        if item.source_item_id != story_id:
            raise BotError(
                ErrorCode.NOT_FOUND_OR_EXPIRED,
                "requested story id is not in the returned reel",
                reason="story_expired",
            )
        if any(restricted_marker(f) for f in dump.files) or dump.warnings.private_hint:
            raise BotError(ErrorCode.ACCESS_RESTRICTED, "story audience is not public", reason="restricted_audience")

        manifest = PostManifest(
            platform=Platform.INSTAGRAM,
            post_id=story_id,
            post_type=PostType.STORY,
            access=Access.PERMITTED_PUBLIC,  # verified above: public account, public audience, exact id
            expected_count=1,
            count_verified=True,
            items=manifest_items(items),
        )
        return Discovered(
            manifest,
            "gallerydl",
            nums={item.num - 1: item.num},
            schemes={item.num - 1: item.scheme},
            urls={item.num - 1: (item.url, item.extension)} if item.url else {},
            use_cookies=True,
            hint="story",
        )

    # ------------------------------------------------------------------ fetch
    async def fetch(
        self, request: ExtractionRequest, manifest: PostManifest, workspace: Path, deadline: Deadline
    ) -> FetchOutcome:
        found = self.cache.take(request.job_id)
        if found is None:
            await self.discover(request, workspace, deadline)
            found = self.cache.take(request.job_id)
            assert found is not None
        if found.source == "fast_instagram":
            return await self._fetch_fast_instagram(request, found, workspace, deadline)
        if found.source == "ytdlp":
            return await self._fetch_ytdlp(request, found, workspace, deadline)
        return await self._fetch_gallerydl(request, found, workspace, deadline)

    async def _fetch_fast_instagram(
        self, request: ExtractionRequest, found: Discovered, workspace: Path, deadline: Deadline
    ) -> FetchOutcome:
        manifest = found.manifest
        code = manifest.post_id
        expect_video = found.hint == "reel"
        if self.ctx.downloader is None:
            if len(manifest.items) == 1 and manifest.items[0].kind is ItemKind.VIDEO:
                return await self._fallback_single_video(request, code, workspace, deadline, expect_video=expect_video)
            fallback = await self._discover_post(request, code, workspace, deadline, expect_video=expect_video)
            return await self._fetch_gallerydl(request, fallback, workspace, deadline)

        download_ctx = self.ctx.for_download(request)
        fast_ctx = replace(download_ctx, ytdlp=cast(Any, _NoSubprocessYtDlp()))
        is_single = len(manifest.items) == 1 and (manifest.expected_count or 1) == 1

        if is_single and manifest.items[0].kind is ItemKind.VIDEO:
            only = manifest.items[0]
            try:
                path, choice, processing, note, probed = await fetch_ytdlp_video(
                    fast_ctx,
                    request.extraction_url,
                    only.candidate_formats,
                    found.item_sources.get(only.position, found.yt_sources),
                    None,
                    workspace,
                    deadline,
                    mode=request.source_merge_mode,
                    duration=found.durations.get(only.position, found.yt_duration),
                    prefix="ig",
                    hint=found.hint or "post",
                    session_supported=True,
                )
            except _FastInstagramVideoFallback:
                return await self._fallback_single_video(request, code, workspace, deadline, expect_video=expect_video)
            fetched = FetchedItem(
                only.source_item_id,
                only.position,
                ItemKind.VIDEO,
                path,
                source_format=choice.video.format_id if choice.video else None,
                processing=processing,
                quality_note=note,
                probe_info=probed,
            )
            return FetchOutcome(items=[fetched], expected_count=1, count_verified=manifest.count_verified)

        fetched_by_pos: dict[int, FetchedItem] = {}
        omissions: list[ItemFailure] = []
        listed = {item.position for item in manifest.items}
        for pos in range(manifest.expected_count or 0):
            if pos not in listed:
                omissions.append(
                    ItemFailure(
                        position=pos,
                        code=ErrorCode.EXTRACTOR_CHANGED,
                        message="item is part of the post but was not returned by the extractor",
                    )
                )

        photo_items = [item for item in manifest.items if item.kind is ItemKind.PHOTO]
        video_items = [item for item in manifest.items if item.kind is ItemKind.VIDEO]
        single_photo_fallback = False

        async def _fetch_photos() -> None:
            nonlocal single_photo_fallback
            out_dir = workspace / "gd"
            out_dir.mkdir(exist_ok=True)
            photo_targets: list[tuple[ItemDescriptor, DirectTarget]] = []
            for item in photo_items:
                num = found.nums.get(item.position)
                url, ext = found.urls.get(item.position, ("", ""))
                if num is None or not url or not ext:
                    omissions.append(
                        ItemFailure(
                            position=item.position,
                            source_item_id=item.source_item_id,
                            code=ErrorCode.EXTRACTOR_CHANGED,
                            message="photo item had no downloadable URL",
                        )
                    )
                    continue
                photo_targets.append(
                    (
                        item,
                        DirectTarget(
                            key=num,
                            url=url,
                            dest=out_dir / f"{num:03d}.{ext}",
                            headers={"Referer": INSTAGRAM_REFERER},
                        ),
                    )
                )

            if not photo_targets:
                return
            assert self.ctx.downloader is not None
            downloaded_photos: dict[int, Path] = {}
            try:
                downloaded_photos = await self.ctx.downloader.download_many(
                    [target for _, target in photo_targets],
                    workspace,
                    deadline,
                )
            except DirectDownloadUnavailable:
                if is_single:
                    single_photo_fallback = True
                    return
                # Retry photos individually so one broken slide becomes an omission instead of failing the album.
                for item, target in photo_targets:
                    await self._check_workspace_budget(workspace)
                    try:
                        one = await self.ctx.downloader.download_many([target], workspace, deadline)
                        downloaded_photos.update(one)
                    except (DirectDownloadUnavailable, FileTooLargeDirect):
                        omissions.append(
                            ItemFailure(
                                position=item.position,
                                source_item_id=item.source_item_id,
                                code=ErrorCode.EXTRACTOR_CHANGED,
                                message="photo item could not be downloaded",
                            )
                        )
            for item, target in photo_targets:
                path = downloaded_photos.get(target.key)
                if path is not None:
                    fetched_by_pos[item.position] = FetchedItem(
                        source_item_id=item.source_item_id,
                        position=item.position,
                        kind=ItemKind.PHOTO,
                        path=path,
                    )

        async def _fetch_carousel_video(item: ItemDescriptor, sem: asyncio.Semaphore) -> None:
            async with sem:
                await self._check_workspace_budget(workspace)
                num = found.nums.get(item.position, item.position + 1)
                item_dir = workspace / f"v_{num:03d}"
                item_dir.mkdir(exist_ok=True)
                try:
                    path, choice, processing, note, probed = await fetch_ytdlp_video(
                        fast_ctx,
                        request.extraction_url,
                        item.candidate_formats,
                        found.item_sources.get(item.position, {}),
                        None,
                        item_dir,
                        deadline,
                        mode=request.source_merge_mode,
                        duration=found.durations.get(item.position),
                        prefix="ig",
                        hint="post",
                        session_supported=True,
                    )
                except _FastInstagramVideoFallback:
                    omissions.append(
                        ItemFailure(
                            position=item.position,
                            source_item_id=item.source_item_id,
                            code=ErrorCode.EXTRACTOR_CHANGED,
                            message="video item could not be downloaded",
                        )
                    )
                    return
                except BotError as err:
                    if err.code in _CAROUSEL_OMISSION_CODES:
                        omissions.append(
                            ItemFailure(
                                position=item.position,
                                source_item_id=item.source_item_id,
                                code=err.code,
                                message="video item could not be downloaded",
                            )
                        )
                        return
                    raise
                fetched_by_pos[item.position] = FetchedItem(
                    source_item_id=item.source_item_id,
                    position=item.position,
                    kind=ItemKind.VIDEO,
                    path=path,
                    source_format=choice.video.format_id if choice.video else None,
                    processing=processing,
                    quality_note=note,
                    probe_info=probed,
                )

        try:
            async with asyncio.TaskGroup() as tg:
                if photo_items:
                    tg.create_task(_fetch_photos())
                if video_items:
                    sem = asyncio.Semaphore(min(_CAROUSEL_VIDEO_CONCURRENCY, len(video_items)))
                    for item in video_items:
                        tg.create_task(_fetch_carousel_video(item, sem))
        except* BotError as group:
            for err in group.exceptions:
                if err.code is ErrorCode.RATE_LIMITED:
                    raise err from None
            raise group.exceptions[0] from None

        if single_photo_fallback:
            fallback = await self._discover_post(request, code, workspace, deadline, expect_video=expect_video)
            return await self._fetch_gallerydl(request, fallback, workspace, deadline)

        await self._check_workspace_budget(workspace)
        items = [fetched_by_pos[pos] for pos in sorted(fetched_by_pos)]
        omissions.sort(key=lambda o: o.position if o.position is not None else -1)
        return FetchOutcome(
            items=items,
            omissions=omissions,
            expected_count=manifest.expected_count,
            count_verified=manifest.count_verified and not omissions,
            skipped_media_warning=manifest.skipped_media_warning,
        )

    async def _check_workspace_budget(self, workspace: Path) -> None:
        if self.ctx.max_temp_bytes is None:
            return
        used = await asyncio.to_thread(WorkspaceManager.tree_size, workspace)
        if used > self.ctx.max_temp_bytes:
            raise BotError(ErrorCode.LIMIT_EXCEEDED, "download exceeded the byte budget")

    async def _fallback_single_video(
        self, request: ExtractionRequest, code: str, workspace: Path, deadline: Deadline, *, expect_video: bool
    ) -> FetchOutcome:
        try:
            fallback = await self._discover_reel(request, code, workspace, deadline)
        except BotError as err:
            if not (err.fallback_allowed and err.code in _FALLBACK_CODES):
                raise
            gd_fallback = await self._discover_post(request, code, workspace, deadline, expect_video=expect_video)
            return await self._fetch_gallerydl(request, gd_fallback, workspace, deadline)
        return await self._fetch_ytdlp(request, fallback, workspace, deadline)

    async def _fetch_ytdlp(
        self, request: ExtractionRequest, found: Discovered, workspace: Path, deadline: Deadline
    ) -> FetchOutcome:
        item = found.manifest.items[0]
        path, choice, processing, note, probed = await fetch_ytdlp_video(
            self.ctx.for_download(request),
            request.extraction_url,
            item.candidate_formats,
            found.yt_sources,
            found.yt_info_json,
            workspace,
            deadline,
            mode=request.source_merge_mode,
            duration=found.yt_duration,
            hint="reel",
            session_supported=True,
        )
        fetched = FetchedItem(
            item.source_item_id,
            0,
            ItemKind.VIDEO,
            path,
            source_format=choice.video.format_id if choice.video else None,
            processing=processing,
            quality_note=note,
            probe_info=probed,
        )
        return FetchOutcome(items=[fetched], expected_count=1, count_verified=True)

    async def _fetch_gallerydl(
        self, request: ExtractionRequest, found: Discovered, workspace: Path, deadline: Deadline
    ) -> FetchOutcome:
        match = _POST_CODE.search(request.extraction_url)
        shortcode = match.group("code") if match else None
        ctx = self.ctx.for_download(request)
        signed_in = found.use_cookies and found.hint != "story"
        if signed_in:
            session = self._session_runner(request)
            if session is None:
                raise BotError(ErrorCode.ACCESS_RESTRICTED)
            ctx = replace(ctx, gallerydl=session[0])
        return await fetch_via_gallerydl(
            ctx,
            found,
            request.extraction_url,
            workspace,
            deadline,
            options=GD_OPTIONS,
            use_cookies=found.use_cookies,
            hint=found.hint or "post",
            session_supported=signed_in or found.hint == "story",
            direct_headers={"Referer": INSTAGRAM_REFERER},
            mode=request.source_merge_mode,
            # Stories have no yt-dlp fallback: its story extractor returns the whole reel, so matching
            # the right entry would be guesswork.
            ytdlp_id_matches=None
            if (signed_in or found.hint == "story" or shortcode is None)
            else (lambda i: i == shortcode),
        )
