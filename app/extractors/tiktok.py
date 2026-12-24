"""TikTok adapter (T03.4 video + short links, T03.5 photo mode).

* Fast path: single-GET TikTok web rehydration JSON (`FastApiClient.discover_tiktok`) for both
  public video posts and photo-mode posts, with clean fallback to `yt-dlp` / `gallery-dl`.
* Video (`/video/<id>`): yt-dlp - best format, merged losslessly if needed.
* Photo mode (`/photo/<id>`): gallery-dl, returning the SOURCE photos in order. Soundtracks and
  covers are kept out of the photo list. A verified single-photo post may have a separate soundtrack.
* Fallback between the two happens only when the target turns out to be of the other kind
  (`no_video` / unsupported); never for access, auth, rate-limit or challenge errors.
* Every path verifies that the extractor returned the REQUESTED post id.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import re
from pathlib import Path
from typing import Any, cast

from app.core.contracts import (
    Access,
    DeliveryMode,
    ExtractionRequest,
    ItemDescriptor,
    ItemKind,
    Platform,
    PostManifest,
    PostType,
    Processing,
    Soundtrack,
)
from app.core.deadline import Deadline
from app.core.errors import BotError, ErrorCode
from app.extractors.base import (
    Discovered,
    DiscoveryCache,
    ExtractionContext,
    FetchedItem,
    FetchOutcome,
    build_gd_items,
    check_item_limit,
    fetch_ytdlp_video,
    gaps_in_numbering,
    manifest_items,
    map_downloads,
    try_direct_gallerydl,
)
from app.extractors.direct_download import (
    DirectDownloadUnavailable,
    DirectMediaDownloader,
    DirectTarget,
    FileTooLargeDirect,
)
from app.extractors.fast_api import (
    TIKTOK_REFERER,
    TIKTOK_USER_AGENT,
    TikTokSoundtrackMeta,
    tiktok_post_details,
    tiktok_soundtrack_meta,
)
from app.logging_setup import log_event
from app.media.prepare import prepare_soundtrack
from app.media.probe import AudioProbeInfo, ProbeInfo, _jpeg_header, probe_audio_file, probe_video_and_audio
from app.media.quality import select_format
from app.media.tiktok_audio import audio_cannot_be_better, copy_better_tiktok_audio_with_probe
from app.services.cleanup import WorkspaceManager
from app.services.subprocess_runner import SubprocessRunner

log = logging.getLogger(__name__)
_POST_ID = re.compile(r"/(?:video|photo)/(\d{6,25})(?:/|$)")
GD_OPTIONS = {"audio": "false", "covers": "false", "subtitles": "false"}
_FALLBACK_CODES = frozenset({ErrorCode.EXTRACTOR_CHANGED, ErrorCode.UNSUPPORTED_POST})
_ALTERNATE_VIDEO_MAX_BYTES = 32_000_000
# The MP4 header of a TikTok video is under 1 KiB per second of video, so this covers about five minutes.
_ALTERNATE_HEAD_BYTES = 256 << 10
_ALTERNATE_HEAD_SECONDS = 5.0
# TikTok's playable streams carry HE-AAC audio of up to ~97 kbps; an alternate above this beats all of them.
_ALTERNATE_LIKELY_BETTER_BPS = 110_000
# Telegram Bot API limits for sendAudio thumbnails: JPEG <= 200 kB, <= 320x320.
_MAX_SOUNDTRACK_THUMB_BYTES = 200_000
_MAX_SOUNDTRACK_THUMB_EDGE = 320
_SOUNDTRACK_THUMB_TIMEOUT = 4.0


@dataclasses.dataclass(frozen=True)
class _Alternate:
    """What is known about TikTok's alternate (`downloadAddr`) file while the chosen stream downloads."""

    reachable: bool  # False: it could not be fetched, so there is nothing to try again
    audio: AudioProbeInfo | None = None  # read from the file's first bytes; None: only the whole file can tell
    path: Path | None = None  # the whole file, when its audio already looked worth having


class _FastVideoFallback(Exception):
    """Raised when fast-path direct video download cannot complete and must fall back to yt-dlp."""


class _NoSubprocessYtDlp:
    """Prevents `fetch_ytdlp_video` from invoking `yt-dlp -f` with a fast-path synthetic format_id."""

    async def download(self, *_args: object, **_kwargs: object) -> list[Path]:
        raise _FastVideoFallback()


def post_id_of(url: str) -> str:
    m = _POST_ID.search(url)
    if not m:
        raise BotError(ErrorCode.UNSUPPORTED_POST, "no post id in tiktok url")
    return m.group(1)


class TikTokAdapter:
    platform = Platform.TIKTOK

    def __init__(self, ctx: ExtractionContext, cache: DiscoveryCache | None = None) -> None:
        self.ctx = ctx
        self.cache = cache or DiscoveryCache()

    # ------------------------------------------------------------------ discover
    async def discover(self, request: ExtractionRequest, workspace: Path, deadline: Deadline) -> PostManifest:
        post_id = post_id_of(request.extraction_url)
        if self.ctx.fast_api is not None:
            fast_found = await self._discover_fast_tiktok(post_id, deadline)
            if fast_found is not None:
                self.cache.put(request.job_id, fast_found)
                return fast_found.manifest
        if request.post_hint == "photo":
            found = await self._discover_gallerydl(request, post_id, workspace, deadline)
        else:
            try:
                found = await self._discover_ytdlp(request, post_id, workspace, deadline)
            except BotError as err:
                if not (err.fallback_allowed and err.code in _FALLBACK_CODES):
                    raise
                # The "video" URL may actually be a photo post; same post id, different extractor.
                found = await self._discover_gallerydl(request, post_id, workspace, deadline)
        self.cache.put(request.job_id, found)
        return found.manifest

    async def _discover_fast_tiktok(self, post_id: str, deadline: Deadline) -> Discovered | None:
        assert self.ctx.fast_api is not None
        fast = await self.ctx.fast_api.discover_tiktok(post_id, deadline)
        if fast is None:
            return None
        if fast.is_photo:
            check_item_limit(len(fast.photos), self.ctx.max_items)
            manifest = PostManifest(
                platform=Platform.TIKTOK,
                post_id=post_id,
                post_type=PostType.PHOTO if len(fast.photos) == 1 else PostType.CAROUSEL,
                access=Access.PERMITTED_PUBLIC,
                expected_count=len(fast.photos),
                count_verified=True,
                post_details=fast.stats,
                items=[
                    ItemDescriptor(
                        source_item_id=p.source_item_id,
                        position=p.num - 1,
                        kind=ItemKind.PHOTO,
                        width=p.width,
                        height=p.height,
                    )
                    for p in fast.photos
                ],
            )
            return Discovered(
                manifest,
                "fast_tiktok",
                nums={p.num - 1: p.num for p in fast.photos},
                urls={p.num - 1: (p.url, p.extension) for p in fast.photos},
                direct_telegram_ok=True,  # TikTok photo CDN (p16/p19) verified HTTP 200/206 without Referer/Cookie
                hint="photo",
                soundtrack_urls=fast.soundtrack_urls,
                soundtrack_title=fast.soundtrack_title,
                soundtrack_performer=fast.soundtrack_performer,
                soundtrack_cover_urls=fast.soundtrack_cover_urls,
            )

        try:
            choice = select_format(fast.formats)
        except BotError:
            return None  # e.g. only unplayable bytevc2 variants -> let yt-dlp classify/extract
        best = choice.video
        manifest = PostManifest(
            platform=Platform.TIKTOK,
            post_id=post_id,
            post_type=PostType.VIDEO,
            access=Access.PERMITTED_PUBLIC,
            expected_count=1,
            count_verified=True,
            items=[
                ItemDescriptor(
                    source_item_id=post_id,
                    position=0,
                    kind=ItemKind.VIDEO,
                    width=best.width if best else fast.width,
                    height=best.height if best else fast.height,
                    candidate_formats=fast.formats,
                )
            ],
            post_details=fast.stats,
        )
        return Discovered(
            manifest,
            "fast_tiktok",
            nums={0: 1},
            yt_info_json=None,
            yt_sources=fast.sources,
            yt_duration=fast.duration,
            direct_telegram_ok=False,  # TikTok video CDN requires session cookies / Referer
            hint="video",
            tiktok_download_source=fast.download_source,
        )

    async def _discover_ytdlp(
        self, request: ExtractionRequest, post_id: str, workspace: Path, deadline: Deadline
    ) -> Discovered:
        info = await self.ctx.ytdlp.discover(request.extraction_url, workspace, deadline, hint="video")
        if len(info.entries) != 1:
            raise BotError(ErrorCode.EXTRACTOR_CHANGED, f"expected one entry, got {len(info.entries)}")
        entry = info.entries[0]
        if entry.id != post_id and entry.display_id != post_id:
            raise BotError(ErrorCode.EXTRACTOR_CHANGED, "yt-dlp returned a different post than requested")
        choice = select_format(entry.formats)  # raises EXTRACTOR_CHANGED/no_video when nothing is playable
        best = choice.video
        manifest = PostManifest(
            platform=Platform.TIKTOK,
            post_id=post_id,
            post_type=PostType.VIDEO,
            access=Access.PERMITTED_PUBLIC,  # served without any session
            expected_count=1,
            count_verified=True,  # a TikTok video post is exactly one video
            items=[
                ItemDescriptor(
                    source_item_id=post_id,
                    position=0,
                    kind=ItemKind.VIDEO,
                    width=best.width if best else entry.width,
                    height=best.height if best else entry.height,
                    candidate_formats=entry.formats,
                )
            ],
            post_details=entry.post_details,
        )
        return Discovered(
            manifest,
            "ytdlp",
            nums={0: 1},
            yt_info_json=info.info_json,
            yt_sources=entry.sources,
            yt_duration=entry.duration,
            hint="video",
        )

    async def _discover_gallerydl(
        self, request: ExtractionRequest, post_id: str, workspace: Path, deadline: Deadline
    ) -> Discovered:
        dump = await self.ctx.gallerydl.discover(
            request.extraction_url, workspace, deadline, options=GD_OPTIONS, hint="photo", session_supported=False
        )
        directory = dump.directories[0] if dump.directories else {}
        if str(directory.get("id") or "") != post_id:
            # A missing id counts as a mismatch: identity must be PROVEN, not assumed.
            raise BotError(ErrorCode.EXTRACTOR_CHANGED, "gallery-dl returned a different or unidentified post")
        items = build_gd_items(dump.files, identity=lambda meta, i: f"{post_id}:{meta.get('num') or i + 1}")
        if not items:
            raise BotError(ErrorCode.UNSUPPORTED_POST, "post has no photos or videos", reason="no_media")
        check_item_limit(len(items), self.ctx.max_items)

        nums = [i.num for i in items]
        gaps = gaps_in_numbering(nums)
        image_post = directory.get("imagePost")
        images = image_post.get("images") if isinstance(image_post, dict) else None
        declared = len(images) if isinstance(images, list) else None
        photos = [i for i in items if i.kind is ItemKind.PHOTO]
        if photos:
            expected = max(max(nums), declared or 0)
            # `declared` comes from the post's own image list, i.e. independent of what we extracted.
            # It is a trustworthy count even when it DISAGREES with what was listed: then the result is
            # PARTIAL (we know items are missing), not merely unverified.
            verified = declared is not None and not gaps and len(photos) == len(items)
        else:  # a video post reached through gallery-dl: one video, by definition of the post type
            expected, verified = max(nums), len(items) == 1 and not gaps
        warned = dump.warnings.skipped_media
        manifest = PostManifest(
            platform=Platform.TIKTOK,
            post_id=post_id,
            post_type=PostType.VIDEO if not photos else (PostType.PHOTO if expected == 1 else PostType.CAROUSEL),
            access=Access.PERMITTED_PUBLIC,
            expected_count=expected,
            count_verified=verified and not warned,
            skipped_media_warning=warned,
            items=manifest_items(items),
            post_details=tiktok_post_details(directory),
        )
        all_direct_photos = (
            bool(photos) and len(photos) == len(items) and all(i.url and i.scheme != "ytdl" for i in items)
        )
        download_nums = {i.num - 1: i.num for i in items}
        # Gallery-dl numbers photos from 1 but saves a single video with num=0.
        # Keep its manifest position at 0 while matching the actual 000.ext download.
        if manifest.post_type is PostType.VIDEO and len(dump.files) == 1:
            raw_num = dump.files[0].get("num")
            if type(raw_num) is int and raw_num == 0:
                download_nums[0] = raw_num
        soundtrack = (
            tiktok_soundtrack_meta(directory.get("music"))
            if manifest.is_verified_single_photo
            else TikTokSoundtrackMeta()
        )
        return Discovered(
            manifest,
            "gallerydl",
            nums=download_nums,
            schemes={i.num - 1: i.scheme for i in items},
            urls={i.num - 1: (i.url, i.extension) for i in items if i.url},
            direct_telegram_ok=all_direct_photos,
            hint="photo",
            soundtrack_urls=soundtrack.urls,
            soundtrack_title=soundtrack.title,
            soundtrack_performer=soundtrack.performer,
            soundtrack_cover_urls=soundtrack.cover_urls,
        )

    # ------------------------------------------------------------------ fetch
    async def fetch(
        self, request: ExtractionRequest, manifest: PostManifest, workspace: Path, deadline: Deadline
    ) -> FetchOutcome:
        found = self.cache.peek(request.job_id)
        if found is None:  # worker restarted between discover and fetch: ask again
            await self.discover(request, workspace, deadline)
            found = self.cache.peek(request.job_id)
            assert found is not None
        # Keep single-photo metadata until the photo has been sent, even when it has no music.
        if request.delivery_mode is not DeliveryMode.MEDIA or not found.manifest.is_verified_single_photo:
            self.cache.take(request.job_id)
        if found.source == "fast_tiktok":
            return await self._fetch_fast_tiktok(request, found, workspace, deadline)
        if found.source == "ytdlp":
            return await self._fetch_ytdlp(request, found, workspace, deadline)
        return await self._fetch_gallerydl(request, found, workspace, deadline)

    async def fetch_soundtrack(
        self, request: ExtractionRequest, workspace: Path, deadline: Deadline, *, max_bytes: int
    ) -> Soundtrack | None:
        downloader = self.ctx.downloader
        if downloader is None or request.delivery_mode is not DeliveryMode.MEDIA or max_bytes <= 0:
            return None
        found = self.cache.take(request.job_id)
        if found is None:
            # A Telegram photo cache hit has no discovery state. Verify current source count and music.
            await self.discover(request, workspace, deadline)
            found = self.cache.take(request.job_id)
            assert found is not None
        if not found.manifest.is_verified_single_photo or found.manifest.post_id != post_id_of(request.extraction_url):
            return None

        for url in found.soundtrack_urls:
            target = DirectTarget(
                0, url, workspace / "soundtrack.source", {"Referer": TIKTOK_REFERER, "User-Agent": TIKTOK_USER_AGENT}
            )
            try:
                files = await downloader.download_many([target], workspace, deadline, max_file_bytes=max_bytes)
            except (DirectDownloadUnavailable, FileTooLargeDirect):
                continue
            track = await prepare_soundtrack(
                files[0], deadline, max_bytes=max_bytes, min_free_bytes=self.ctx.min_free_bytes,
                runner=self.ctx.runner or SubprocessRunner(),
            )  # fmt: skip
            if track is None:
                return None
            used = await asyncio.to_thread(WorkspaceManager.tree_size, workspace)
            thumb_path, thumb_size = await self._fetch_soundtrack_thumbnail(
                downloader, found.soundtrack_cover_urls, workspace, deadline, remaining_bytes=max_bytes - used
            )
            return track.model_copy(
                update={
                    "title": found.soundtrack_title,
                    "performer": found.soundtrack_performer,
                    "thumbnail_path": thumb_path,
                    "thumbnail_size_bytes": thumb_size,
                }
            )
        return None

    @staticmethod
    async def _fetch_soundtrack_thumbnail(
        downloader: DirectMediaDownloader,
        cover_urls: tuple[str, ...],
        workspace: Path,
        deadline: Deadline,
        *,
        remaining_bytes: int,
    ) -> tuple[Path | None, int | None]:
        """Best-effort fetch of TikTok's 100x100 JPEG cover art; never fails the soundtrack."""
        max_thumb = min(_MAX_SOUNDTRACK_THUMB_BYTES, remaining_bytes)
        if not cover_urls or max_thumb <= 0 or deadline.remaining() < 1.0:
            return None, None
        dest = workspace / "soundtrack_thumb.jpg"
        headers = {"Referer": TIKTOK_REFERER, "User-Agent": TIKTOK_USER_AGENT}
        budget = Deadline(min(_SOUNDTRACK_THUMB_TIMEOUT, deadline.remaining()))
        for url in cover_urls:
            if budget.expired():
                break
            try:
                files = await downloader.download_many(
                    [DirectTarget(0, url, dest, headers)], workspace, budget, max_file_bytes=max_thumb
                )
                raw = await asyncio.to_thread(files[0].read_bytes)
            except (BotError, DirectDownloadUnavailable, FileTooLargeDirect, OSError, TimeoutError):
                with contextlib.suppress(OSError):
                    dest.unlink(missing_ok=True)
                continue
            hdr = _jpeg_header(raw) if 0 < len(raw) <= _MAX_SOUNDTRACK_THUMB_BYTES else None
            if hdr is not None and hdr[0] <= _MAX_SOUNDTRACK_THUMB_EDGE and hdr[1] <= _MAX_SOUNDTRACK_THUMB_EDGE:
                return files[0].resolve(), len(raw)
            with contextlib.suppress(OSError):
                dest.unlink(missing_ok=True)
        return None, None

    async def _fetch_fast_tiktok(
        self, request: ExtractionRequest, found: Discovered, workspace: Path, deadline: Deadline
    ) -> FetchOutcome:
        post_id = found.manifest.post_id
        if found.hint == "photo":
            direct_files = await try_direct_gallerydl(
                self.ctx, found, workspace, deadline, extra_headers={"Referer": "https://www.tiktok.com/"}
            )
            if direct_files is not None:
                items, omissions = map_downloads(found, direct_files)
                manifest = found.manifest
                return FetchOutcome(
                    items=items,
                    omissions=omissions,
                    expected_count=manifest.expected_count,
                    count_verified=manifest.count_verified,
                    skipped_media_warning=manifest.skipped_media_warning,
                )
            fallback = await self._discover_gallerydl(request, post_id, workspace, deadline)
            if request.delivery_mode is DeliveryMode.MEDIA and fallback.soundtrack_urls:
                self.cache.put(request.job_id, fallback)
            return await self._fetch_gallerydl(request, fallback, workspace, deadline)

        fast_ctx = dataclasses.replace(self.ctx, ytdlp=cast(Any, _NoSubprocessYtDlp()))
        try:
            return await self._fetch_ytdlp(request, found, workspace, deadline, ctx=fast_ctx)
        except _FastVideoFallback:
            fallback = await self._discover_ytdlp(request, post_id, workspace, deadline)
            fallback.tiktok_download_source = found.tiktok_download_source
            return await self._fetch_ytdlp(request, fallback, workspace, deadline)

    async def _fetch_ytdlp(
        self,
        request: ExtractionRequest,
        found: Discovered,
        workspace: Path,
        deadline: Deadline,
        *,
        ctx: ExtractionContext | None = None,
    ) -> FetchOutcome:
        item = found.manifest.items[0]
        alternate_path = workspace / "tiktok-audio-alternate.mp4"
        alt_task = self._start_alternate_audio_check(found, item.candidate_formats, alternate_path, workspace, deadline)
        try:
            path, choice, processing, note, probed = await fetch_ytdlp_video(
                (ctx or self.ctx).for_download(request),
                request.extraction_url,
                item.candidate_formats,
                found.yt_sources,
                found.yt_info_json,
                workspace,
                deadline,
                mode=request.source_merge_mode,
                duration=found.yt_duration,
                hint="video",
            )
            chosen_source = found.yt_sources.get(choice.video.format_id) if choice.video else None
            if found.tiktok_download_source is not None and (
                chosen_source is None or found.tiktok_download_source.url != chosen_source.url
            ):
                better, probed = await self._upgrade_audio(
                    request, found, path, workspace, deadline, alt_task=alt_task, alt_path=alternate_path, probed=probed
                )
                alt_task = None  # ownership transferred to _upgrade_audio
                if better is not None:
                    path, processing = better, Processing.MERGED
        finally:
            if alt_task is not None:
                alt_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await alt_task
                with contextlib.suppress(OSError):
                    await asyncio.to_thread(alternate_path.unlink, missing_ok=True)
        fetched = FetchedItem(
            source_item_id=item.source_item_id,
            position=0,
            kind=ItemKind.VIDEO,
            path=path,
            source_format=choice.video.format_id if choice.video else None,
            processing=processing,
            quality_note=note,
            probe_info=probed,
        )
        return FetchOutcome(items=[fetched], expected_count=1, count_verified=True)

    def _start_alternate_audio_check(
        self,
        found: Discovered,
        formats: list,
        alternate_path: Path,
        workspace: Path,
        deadline: Deadline,
    ) -> asyncio.Task[_Alternate] | None:
        """Look at TikTok's `downloadAddr` file while the chosen stream downloads.

        Most alternates carry worse audio than the chosen stream, so fetching the whole file only to
        discard it doubled the download. Its first bytes hold the MP4 header, which states the audio
        codec and bitrate exactly as the whole file does: read those first. The whole file is fetched
        right away only when that audio beats anything TikTok plays; otherwise the decision waits for
        the chosen stream's own audio and usually needs no second download at all.
        """
        source, downloader = found.tiktok_download_source, self.ctx.downloader
        if source is None or downloader is None or deadline.expired():
            return None
        try:
            top = select_format(formats)
        except BotError:
            return None
        top_src = found.yt_sources.get(top.video.format_id) if top.video else None
        if top_src is not None and top_src.url == source.url:
            return None
        runner = self.ctx.runner or SubprocessRunner()
        max_temp = self.ctx.max_temp_bytes
        may_prefetch = max_temp is None or max_temp >= _ALTERNATE_VIDEO_MAX_BYTES * 4
        head_path = alternate_path.with_name("tiktok-audio-alternate-head.mp4")

        async def _run() -> _Alternate:
            budget = Deadline(min(12.0, deadline.remaining()))
            try:
                async with asyncio.timeout(budget.total):
                    head = await downloader.read_head(
                        source.url,
                        budget,
                        headers=source.headers,
                        max_bytes=_ALTERNATE_HEAD_BYTES,
                        timeout=_ALTERNATE_HEAD_SECONDS,
                    )
                    if head is None:
                        return _Alternate(reachable=False)
                    await asyncio.to_thread(head_path.write_bytes, head[0])
                    try:
                        audio = await probe_audio_file(
                            head_path, runner=runner, allow_video=True, timeout=budget.cap(3.0)
                        )
                    except BotError:
                        return _Alternate(reachable=True)  # e.g. a header longer than the head
                    likely_better = audio.codec == "aac" and (audio.bit_rate or 0) >= _ALTERNATE_LIKELY_BETTER_BPS
                    if not (likely_better and may_prefetch):
                        return _Alternate(True, audio)
                    files = await downloader.download_many(
                        [DirectTarget(0, source.url, alternate_path, source.headers)],
                        workspace,
                        budget,
                        max_file_bytes=_ALTERNATE_VIDEO_MAX_BYTES,
                    )
                    return _Alternate(True, audio, files[0])
            except (BotError, DirectDownloadUnavailable, FileTooLargeDirect, OSError, TimeoutError):
                return _Alternate(reachable=False)
            finally:
                with contextlib.suppress(OSError):
                    head_path.unlink(missing_ok=True)

        return asyncio.create_task(_run())

    async def _upgrade_audio(
        self,
        request: ExtractionRequest,
        found: Discovered,
        path: Path,
        workspace: Path,
        deadline: Deadline,
        *,
        alt_task: asyncio.Task[_Alternate] | None = None,
        alt_path: Path | None = None,
        probed: ProbeInfo | None = None,
    ) -> tuple[Path | None, ProbeInfo | None]:
        source, downloader = found.tiktok_download_source, self.ctx.downloader
        if source is None or downloader is None or deadline.expired():
            if alt_task is not None:
                alt_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await alt_task
            return None, probed
        runner = self.ctx.runner or SubprocessRunner()
        max_file_bytes = self.ctx.file_cap_bytes
        if request.video_cap_bytes is not None:
            max_file_bytes = min(request.video_cap_bytes, max_file_bytes or request.video_cap_bytes)
        max_temp = self.ctx.max_temp_bytes
        alternate = alt_path or (workspace / "tiktok-audio-alternate.mp4")
        dest = workspace / "tiktok-better-audio.mp4"
        better: Path | None = None
        final_probe: ProbeInfo | None = probed
        budget = Deadline(min(12.0, deadline.remaining()))
        try:
            async with asyncio.timeout(budget.total):
                probe_coro = probe_video_and_audio(path, runner=runner, timeout=budget.cap(3.0), compute_hash=True)
                known: _Alternate | None = None
                if alt_task is not None:
                    (orig_video, original), known = await asyncio.gather(probe_coro, alt_task)
                    alt_task = None
                else:
                    orig_video, original = await probe_coro
                final_probe = orig_video
                if original is None or not original.bit_rate:
                    return None, final_probe
                if known is not None and (
                    not known.reachable or (known.audio is not None and audio_cannot_be_better(known.audio, original))
                ):
                    return None, final_probe  # ruled out by its header: the file itself is never fetched
                prefetched_alt = known.path if known is not None else None
                if prefetched_alt is None:
                    max_download = _ALTERNATE_VIDEO_MAX_BYTES
                    if max_temp is not None:
                        used = await asyncio.to_thread(WorkspaceManager.tree_size, workspace)
                        max_download = min(max_download, max_temp - used - orig_video.size_bytes)
                    if max_download <= 0:
                        return None, final_probe
                    files = await downloader.download_many(
                        [DirectTarget(0, source.url, alternate, source.headers)],
                        workspace,
                        budget,
                        max_file_bytes=max_download,
                    )
                    alt_file = files[0]
                else:
                    if max_temp is not None:
                        used = await asyncio.to_thread(WorkspaceManager.tree_size, workspace)
                        if used + orig_video.size_bytes > max_temp:
                            return None, final_probe
                    alt_file = prefetched_alt
                upgraded = await copy_better_tiktok_audio_with_probe(
                    path,
                    alt_file,
                    dest,
                    original,
                    budget,
                    runner=runner,
                    min_free_bytes=self.ctx.min_free_bytes,
                    max_file_bytes=max_file_bytes,
                    max_dir_bytes=max_temp,
                    original_video=orig_video,
                    compute_hash=True,
                )
                log_event(
                    log,
                    logging.INFO,
                    "tiktok alternate audio fetched",
                    used=upgraded is not None,
                    prefetched=prefetched_alt is not None,
                )
                if upgraded is not None:
                    better, final_probe = upgraded
        except (BotError, DirectDownloadUnavailable, FileTooLargeDirect, OSError, TimeoutError):
            return None, final_probe
        finally:
            if alt_task is not None:
                alt_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await alt_task
            for temporary in (alternate, dest, dest.with_suffix(".mkv")):
                if temporary != better:
                    with contextlib.suppress(OSError):
                        await asyncio.to_thread(temporary.unlink, missing_ok=True)
        if better:
            with contextlib.suppress(OSError):
                await asyncio.to_thread(path.unlink, missing_ok=True)
        return better, final_probe

    async def _fetch_gallerydl(
        self, request: ExtractionRequest, found: Discovered, workspace: Path, deadline: Deadline
    ) -> FetchOutcome:
        direct_files = await try_direct_gallerydl(
            self.ctx, found, workspace, deadline, extra_headers={"Referer": "https://www.tiktok.com/"}
        )
        if direct_files is not None:
            items, omissions = map_downloads(found, direct_files)
            manifest = found.manifest
            return FetchOutcome(
                items=items,
                omissions=omissions,
                expected_count=manifest.expected_count,
                count_verified=manifest.count_verified,
                skipped_media_warning=manifest.skipped_media_warning,
            )
        res = await self.ctx.gallerydl.download(
            request.extraction_url, workspace, deadline, options=GD_OPTIONS, hint="photo", session_supported=False
        )
        items, omissions = map_downloads(found, res.files)
        manifest = found.manifest
        return FetchOutcome(
            items=items,
            omissions=omissions,
            expected_count=manifest.expected_count,
            count_verified=manifest.count_verified and not res.warnings.skipped_media,
            skipped_media_warning=manifest.skipped_media_warning or res.warnings.skipped_media,
        )
