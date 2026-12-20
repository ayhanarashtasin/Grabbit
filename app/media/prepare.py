"""Media preparation (T04.2, FR-05, FR-07, architecture section 9).

Tries a lossless stream-copy remux into MP4 first whenever the source codecs are already
Telegram-compatible (H.264/AAC in MKV/TS/FLV...). In Media mode, if a video is still not natively
playable in Telegram (HEVC when `native_hevc=false`, 10-bit/non-yuv420p, VP9, AV1, Opus audio, or
a failed remux), falls back to transcoding to H.264 (`yuv420p`) + AAC `.mp4` (`+faststart`) so
Telegram plays it inline at full resolution. An explicit video size cap takes precedence over
these defaults and encodes only videos that exceed the requested size.

FFmpeg is told `-protocol_whitelist file` and `-nostdin`, takes only local absolute paths we generate,
and never receives a URL.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from weakref import WeakKeyDictionary

from app.core.contracts import DeliveryMode, ItemKind, MediaAsset, Processing, Soundtrack
from app.core.deadline import Deadline
from app.core.errors import BotError, ErrorCode
from app.logging_setup import log_event
from app.media.probe import ProbeInfo, probe_audio_file, probe_file
from app.media.quality import (
    CAPPED_VIDEO_MAX_EDGE,
    NATIVE_AUDIO_CODECS,
    _audio_family,
    can_remux_to_mp4,
    is_native_video,
)
from app.services.subprocess_runner import ProcessRunner, SubprocessRunner, sanitized_env

log = logging.getLogger(__name__)
DURATION_TOLERANCE = 0.5  # seconds: container rounding only; a bigger gap means something was cut
REMUX_CONCURRENCY = 2
TRANSCODE_CRF = "25"  # ~25% smaller uploads than CRF 23 while keeping clean mobile/desktop quality
NVENC_CQ = "33"  # matches libx264 CRF 25 file size while encoding ~2-3x faster on NVIDIA GPUs
_HW_ENCODER_CACHE: dict[str, str | None] = {}
_SW_TRANSCODE_THREADS = min(4, max(2, (os.cpu_count() or 2) // 2))
_MAX_CONCURRENT_TRANSCODES = min(8, max(2, (os.cpu_count() or 2) // 2))
_TRANSCODE_SEMS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakKeyDictionary()


def _transcode_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _TRANSCODE_SEMS.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_MAX_CONCURRENT_TRANSCODES)
        _TRANSCODE_SEMS[loop] = sem
    return sem


async def prepare_soundtrack(
    source: Path,
    deadline: Deadline,
    *,
    max_bytes: int,
    min_free_bytes: int,
    runner: ProcessRunner,
    from_video: bool = False,
    max_output_bytes: int | None = None,
) -> Soundtrack | None:
    """Keep standalone MP3 bytes; otherwise produce a verified MP3 from the audio stream."""
    size = await asyncio.to_thread(os.path.getsize, source)
    if not 0 < size <= max_bytes:
        return None
    probe_timeout = 15.0 if from_video else 3.0
    info = await probe_audio_file(source, runner=runner, timeout=deadline.cap(probe_timeout), allow_video=from_video)
    dest = source.with_name("video-audio.mp3") if from_video else source.with_suffix(".mp3")
    if not from_video and info.format_name == info.codec == "mp3":
        await asyncio.to_thread(source.replace, dest)
        return Soundtrack(local_path=dest, size_bytes=size, duration_seconds=info.duration_seconds)

    ffmpeg = shutil.which("ffmpeg")
    output_limit = max_bytes - size
    if max_output_bytes is not None:
        output_limit = min(output_limit, max_output_bytes)
    if not ffmpeg or output_limit <= 0:
        return None
    audio_args = ["-c:a", "copy"] if info.codec == "mp3" else ["-c:a", "libmp3lame", "-q:a", "2"]
    args = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-y",
        "-protocol_whitelist", "file", "-i", str(source),
        "-map", "0:a:0", *audio_args, "-fs", str(output_limit), "-f", "mp3", str(dest),
    ]  # fmt: skip
    result = await runner.run(
        args,
        cwd=source.parent,
        env=sanitized_env(source.parent),
        timeout=deadline.cap(60.0 if from_video else 5.0),
        watch_dir=source.parent,
        min_free_bytes=min_free_bytes,
    )
    if from_video and result.timed_out:
        raise BotError(ErrorCode.DOWNLOAD_TIMEOUT, "audio conversion timed out")
    if from_video and result.killed_for_budget:
        raise BotError(ErrorCode.LIMIT_EXCEEDED, "audio conversion exceeded the disk budget")
    if (
        result.returncode != 0
        or result.timed_out
        or result.killed_for_budget
        or not await asyncio.to_thread(dest.is_file)
    ):
        return None
    size = await asyncio.to_thread(os.path.getsize, dest)
    if max_output_bytes is not None and size >= max_output_bytes:
        raise BotError(ErrorCode.FILE_TOO_LARGE, reason="audio_too_large")
    if not 0 < size < output_limit:
        return None  # FFmpeg can succeed at -fs while truncating the track.
    prepared = await probe_audio_file(dest, runner=runner, timeout=deadline.cap(probe_timeout))
    if (
        prepared.format_name != "mp3"
        or prepared.codec != "mp3"
        or abs(prepared.duration_seconds - info.duration_seconds) > DURATION_TOLERANCE
    ):
        return None
    return Soundtrack(local_path=dest, size_bytes=size, duration_seconds=prepared.duration_seconds)


def _probe_hw_h264_sync(ffmpeg: str) -> str | None:
    """Return `'h264_nvenc'` if working on this host, else `None`. Result is cached per ffmpeg binary."""
    if ffmpeg in _HW_ENCODER_CACHE:
        return _HW_ENCODER_CACHE[ffmpeg]
    try:
        res = subprocess.run(
            [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:r=1", "-frames:v", "1",
                "-c:v", "h264_nvenc", "-preset", "p2", "-pix_fmt", "yuv420p", "-f", "null", "-",
            ],
            capture_output=True,
            timeout=5,
            check=False,
        )  # fmt: skip
        found = "h264_nvenc" if res.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        found = None
    _HW_ENCODER_CACHE[ffmpeg] = found
    return found


async def _hw_h264_encoder(ffmpeg: str, runner: ProcessRunner) -> str | None:
    if not isinstance(runner, SubprocessRunner):
        return None
    if ffmpeg in _HW_ENCODER_CACHE:
        return _HW_ENCODER_CACHE[ffmpeg]
    return await asyncio.to_thread(_probe_hw_h264_sync, ffmpeg)


def _transcode_encode_args(
    *,
    video_codec: str | None,
    audio_codec: str | None,
    duration_seconds: float | None,
    max_file_bytes: int | None,
    source_video_bytes: int | None = None,
    hw_encoder: str | None = None,
    width: int | None = None,
    height: int | None = None,
) -> list[str]:
    """Shared H.264 (yuv420p) + AAC encoding flags for single-file transcode and split-track merge."""
    audio_fam = _audio_family(audio_codec) if audio_codec else None
    keep_audio = audio_fam in NATIVE_AUDIO_CODECS
    audio_args = ["-c:a", "copy"] if keep_audio else ["-c:a", "aac", "-b:a", "128k", "-ac", "2"]
    video_max_kbps: int | None = None
    if max_file_bytes and duration_seconds and duration_seconds > 0:
        audio_kbps = 192 if keep_audio else (128 if audio_fam else 0)
        total_kbps = int((max_file_bytes * 0.88 * 8) / (duration_seconds * 1000))
        video_max_kbps = max(150, total_kbps - audio_kbps)
    # Prevent CRF transcode of low-bitrate VP9/AV1 clips from ballooning 3-4x in size and slowing uploads.
    if video_codec in {"vp9", "av1"} and source_video_bytes and duration_seconds and duration_seconds > 0:
        source_kbps = (source_video_bytes * 8) / (duration_seconds * 1000)
        bloat_cap_kbps = max(2500, int(source_kbps * 2.2))
        video_max_kbps = bloat_cap_kbps if video_max_kbps is None else min(video_max_kbps, bloat_cap_kbps)
    rate_args: list[str] = []
    # Only cap VBV when needed (< 50 Mbps); huge caps (e.g. 1.9 GB on short clips) overflow x264's 32-bit VBV.
    if video_max_kbps is not None and video_max_kbps < 50_000:
        rate_args = ["-maxrate", f"{video_max_kbps}k", "-bufsize", f"{video_max_kbps * 2}k"]
    if hw_encoder == "h264_nvenc":
        vcodec_args = [
            "-c:v", "h264_nvenc", "-preset", "p2", "-rc", "vbr", "-cq", NVENC_CQ, "-b:v", "0",
            *rate_args, "-pix_fmt", "yuv420p",
        ]  # fmt: skip
    else:
        # VP9-to-H.264 conversion is CPU-heavy on the VPS. Use a cheaper motion search
        # while retaining veryfast's rate control and the source resolution.
        motion_args = ["-x264-params", "me=dia:subme=1"] if video_codec == "vp9" else []
        vcodec_args = [
            "-c:v", "libx264", "-preset", "veryfast", *motion_args, "-crf", TRANSCODE_CRF,
            "-threads", str(_SW_TRANSCODE_THREADS),
            *rate_args, "-pix_fmt", "yuv420p",
        ]  # fmt: skip
    # Skip the no-op scale filter when ffprobe already confirmed even >= 2 dimensions (~11% faster CPU encode).
    dims_already_even = (
        width is not None and height is not None and width >= 2 and height >= 2 and width % 2 == 0 and height % 2 == 0
    )
    vf_args = [] if dims_already_even else ["-vf", "scale=max(2\\,trunc(iw/2)*2):max(2\\,trunc(ih/2)*2)"]
    return [
        *vf_args,
        *vcodec_args,
        *audio_args,
    ]


async def _run_ffmpeg_mp4(
    asset: MediaAsset,
    *,
    prefix: str,
    build_args: Callable[[Path, Path], list[str]],
    runner: ProcessRunner,
    timeout: float,
    min_free_bytes: int,
    valid_probe: Callable[[ProbeInfo], bool],
    processing: Processing,
    max_file_bytes: int | None = None,
) -> MediaAsset | None:
    src = asset.local_path
    dest = src.with_name(f"{prefix}_{asset.position:03d}.mp4")
    res = await runner.run(
        build_args(src, dest),
        cwd=src.parent,
        env=sanitized_env(src.parent),
        timeout=timeout,
        max_stderr=20_000,
        watch_dir=src.parent,  # second copy of the video: stop if the disk is running out
        min_free_bytes=min_free_bytes,
    )
    if res.returncode != 0 or res.timed_out or res.killed_for_budget or not dest.exists():
        log.warning(
            "ffmpeg %s failed (rc=%s, timeout=%s, budget=%s): %s",
            prefix,
            res.returncode,
            res.timed_out,
            res.killed_for_budget,
            res.stderr_text()[-200:].strip(),
        )
        dest.unlink(missing_ok=True)
        return None
    try:
        probed = await probe_file(dest, runner=runner)
    except Exception:
        dest.unlink(missing_ok=True)
        return None
    if not valid_probe(probed):
        dest.unlink(missing_ok=True)
        return None
    if max_file_bytes is not None and probed.size_bytes > max_file_bytes and asset.size_bytes <= max_file_bytes:
        dest.unlink(missing_ok=True)
        return None
    src.unlink(missing_ok=True)  # the prepared file replaces it; keep the job directory small
    return asset.model_copy(
        update={
            "local_path": dest.resolve(),
            "size_bytes": probed.size_bytes,
            "width": probed.width,
            "height": probed.height,
            "duration_seconds": probed.duration_seconds,
            "video_codec": probed.video_codec,
            "audio_codec": probed.audio_codec,
            "container": probed.container,
            "mime_type": probed.mime_type,
            "pix_fmt": probed.pix_fmt,
            "sha256": probed.sha256,
            "processing": processing,
        }
    )


async def remux_to_mp4(
    asset: MediaAsset, *, runner: ProcessRunner, ffmpeg: str, timeout: float = 120.0, min_free_bytes: int = 0
) -> MediaAsset | None:
    """Stream-copy `asset` into an MP4. Returns the new asset, or None if it cannot be done losslessly."""
    return await _run_ffmpeg_mp4(
        asset,
        prefix="rm",
        build_args=lambda src, dest: [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-protocol_whitelist",
            "file",
            "-i",
            str(src),
            "-map",
            "0:V",
            "-map",
            "0:a?",  # primary video (never attached pics) + optional audio
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(dest),
        ],
        runner=runner,
        timeout=timeout,
        min_free_bytes=min_free_bytes,
        processing=Processing.REMUXED,
        valid_probe=lambda probed: (
            probed.kind is ItemKind.VIDEO
            and probed.video_codec == asset.video_codec
            and probed.audio_codec == asset.audio_codec  # audio retained, bit-identical codec
            and (probed.width, probed.height) == (asset.width, asset.height)
            and (
                asset.duration_seconds is None
                or probed.duration_seconds is None
                or abs(probed.duration_seconds - asset.duration_seconds) <= DURATION_TOLERANCE
            )
        ),
    )


async def transcode_to_mp4(
    asset: MediaAsset,
    *,
    runner: ProcessRunner,
    ffmpeg: str,
    timeout: float = 120.0,
    min_free_bytes: int = 0,
    max_file_bytes: int | None = None,
) -> MediaAsset | None:
    """Transcode a non-native video to H.264 (`yuv420p`) + AAC `.mp4` (`+faststart`) for inline playback."""
    hw = await _hw_h264_encoder(ffmpeg, runner)
    encoders: tuple[str | None, ...] = (hw, None) if hw is not None else (None,)
    for enc in encoders:

        def _build_args(src: Path, dest: Path, _enc: str | None = enc) -> list[str]:
            encode_args = _transcode_encode_args(
                video_codec=asset.video_codec,
                audio_codec=asset.audio_codec,
                duration_seconds=asset.duration_seconds,
                max_file_bytes=max_file_bytes,
                source_video_bytes=asset.size_bytes,
                hw_encoder=_enc,
                width=asset.width,
                height=asset.height,
            )
            return [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-protocol_whitelist", "file", "-i", str(src),
                "-map", "0:V", "-map", "0:a?",
                *encode_args,
                "-movflags", "+faststart", "-f", "mp4", str(dest),
            ]  # fmt: skip

        async with _transcode_semaphore():
            out = await _run_ffmpeg_mp4(
                asset,
                prefix="tc",
                build_args=_build_args,
                runner=runner,
                timeout=timeout,
                min_free_bytes=min_free_bytes,
                max_file_bytes=max_file_bytes,
                processing=Processing.TRANSCODED,
                valid_probe=lambda probed: (
                    probed.kind is ItemKind.VIDEO
                    and is_native_video(
                        container=probed.container,
                        video_codec=probed.video_codec,
                        audio_codec=probed.audio_codec,
                        pix_fmt=probed.pix_fmt,
                        native_hevc=False,
                    )
                ),
            )
        if out is not None:
            return out
    return None


async def _compress_video(
    asset: MediaAsset,
    *,
    cap: int,
    runner: ProcessRunner,
    ffmpeg: str,
    min_free_bytes: int,
    deadline: Deadline | None,
) -> MediaAsset | None:
    """Fast one-pass H.264/AAC encoding with room for MP4 overhead. Never truncate to meet the cap."""
    duration = asset.duration_seconds
    if duration is None or not math.isfinite(duration) or duration <= 0:
        return None
    has_audio = asset.audio_codec is not None
    total_bps = int(min(30_000_000, cap * 8 * 0.91 / duration))
    over_bytes = 0

    def valid_probe(probed: ProbeInfo) -> bool:
        nonlocal over_bytes
        if (
            probed.kind is not ItemKind.VIDEO
            or probed.container != "mp4"
            or probed.video_codec != "h264"
            or probed.pix_fmt != "yuv420p"
            or (probed.audio_codec != "aac" if has_audio else probed.has_audio)
            or probed.duration_seconds is None
            or not math.isfinite(probed.duration_seconds)
            or abs(probed.duration_seconds - duration) > DURATION_TOLERANCE
        ):
            return False
        if probed.size_bytes > cap:
            over_bytes = probed.size_bytes
            return False
        return True

    for _ in range(2):
        audio_bps = min(64_000, total_bps // 4) if has_audio else 0
        video_bps = total_bps - audio_bps
        if video_bps < 16_000 or (has_audio and audio_bps < 12_000):
            return None
        if video_bps >= 500_000:
            edge, fps = CAPPED_VIDEO_MAX_EDGE, 24
        elif video_bps >= 220_000:
            edge, fps = 640, 20
        elif video_bps >= 100_000:
            edge, fps = 480, 16
        else:
            edge, fps = 320, 12
        # Drop surplus frames before scaling. Never enlarge smaller inputs.
        filters = (
            f"fps='if(gt(source_fps,0),min(source_fps,{fps}),{fps})',"
            f"scale=w='min(iw,{edge})':h='min(ih,{edge})':"
            "force_original_aspect_ratio=decrease:force_divisible_by=2:flags=fast_bilinear"
        )
        audio_args = (
            ["-map", "0:a:0", "-c:a", "aac", "-b:a", str(audio_bps), "-ac", "2" if audio_bps >= 48_000 else "1"]
            if has_audio
            else ["-an"]
        )
        args = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-y",
            "-protocol_whitelist", "file", "-threads", "3", "-i", str(asset.local_path),
            "-map", "0:V:0", "-map_metadata", "-1", "-map_chapters", "-1",
            "-filter_threads", "1", "-vf", filters,
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-threads:v", "3",
            "-b:v", str(video_bps), "-maxrate", str(video_bps), "-bufsize", str(video_bps // 2),
            *audio_args, "-movflags", "+faststart", "-f", "mp4",
        ]  # fmt: skip
        over_bytes = 0
        # Only spend a second pass if a complete, compatible output exceeded the byte limit.
        async with _transcode_semaphore():
            out = await _run_ffmpeg_mp4(
                asset,
                prefix="cap",
                build_args=lambda _src, dest, args=args: [*args, str(dest)],
                runner=runner,
                timeout=deadline.cap(120.0) if deadline is not None else 120.0,
                min_free_bytes=min_free_bytes,
                valid_probe=valid_probe,
                processing=Processing.TRANSCODED,
            )
        if out is not None or not over_bytes:
            return out
        total_bps = int(total_bps * cap / over_bytes * 0.9)
    return None


async def merge_tracks_to_mp4(
    video_path: Path,
    audio_path: Path,
    dest: Path,
    *,
    mode: DeliveryMode,
    video_codec: str | None = None,
    audio_codec: str | None = None,
    native_hevc: bool = False,
    runner: ProcessRunner | None = None,
    ffmpeg: str | None = None,
    timeout: float = 120.0,
    min_free_bytes: int = 0,
    max_file_bytes: int | None = None,
    audio_duration: float | None = None,
    max_dir_bytes: int | None = None,
) -> tuple[Path, Processing] | None:
    """Merge separate downloaded video + audio tracks in ONE FFmpeg pass."""
    merged = await merge_tracks_to_mp4_with_probe(
        video_path,
        audio_path,
        dest,
        mode=mode,
        video_codec=video_codec,
        audio_codec=audio_codec,
        native_hevc=native_hevc,
        runner=runner,
        ffmpeg=ffmpeg,
        timeout=timeout,
        min_free_bytes=min_free_bytes,
        max_file_bytes=max_file_bytes,
        audio_duration=audio_duration,
        max_dir_bytes=max_dir_bytes,
        compute_hash=False,
    )
    return (merged[0], merged[1]) if merged is not None else None


async def merge_tracks_to_mp4_with_probe(
    video_path: Path,
    audio_path: Path,
    dest: Path,
    *,
    mode: DeliveryMode,
    video_codec: str | None = None,
    audio_codec: str | None = None,
    native_hevc: bool = False,
    runner: ProcessRunner | None = None,
    ffmpeg: str | None = None,
    timeout: float = 120.0,
    min_free_bytes: int = 0,
    max_file_bytes: int | None = None,
    audio_duration: float | None = None,
    max_dir_bytes: int | None = None,
    compute_hash: bool = True,
) -> tuple[Path, Processing, ProbeInfo] | None:
    """Merge separate downloaded video + audio tracks in ONE FFmpeg pass and return its verified `ProbeInfo`.

    * `ORIGINAL` mode: stream-copy only into `.mp4` (falling back to `.mkv`), skipping any pre-probe.
    * `MEDIA` mode: stream-copy directly into `.mp4` when codecs are already Telegram-native (skipping
      pre-probe when `video_codec` + `audio_codec` hints are native; post-merge `ffprobe` remains
      authoritative and falls back to transcode on any mismatch), otherwise merge + transcode to
      H.264 (`yuv420p`) + AAC `.mp4` (`+faststart`) in one pass.
    """
    exe = shutil.which("ffmpeg") if ffmpeg is None else ffmpeg
    if not exe:
        return None
    run = runner or SubprocessRunner()
    t0 = time.monotonic()

    def _sizes() -> tuple[int, int]:
        try:
            v_sz = os.path.getsize(video_path)
        except OSError:
            v_sz = 0
        try:
            a_sz = os.path.getsize(audio_path)
        except OSError:
            a_sz = 0
        return v_sz, a_sz

    video_bytes, audio_bytes = await asyncio.to_thread(_sizes)
    in_bytes = video_bytes + audio_bytes
    audio_fam = _audio_family(audio_codec) if audio_codec else None

    async def _run_merge(
        out_path: Path, args: list[str], *, require_native: bool, native_hevc_ok: bool
    ) -> ProbeInfo | None:
        await asyncio.to_thread(out_path.unlink, missing_ok=True)
        res = await run.run(
            args,
            cwd=dest.parent,
            env=sanitized_env(dest.parent),
            timeout=timeout,
            max_stderr=20_000,
            watch_dir=dest.parent,
            max_dir_bytes=max_dir_bytes,
            min_free_bytes=min_free_bytes,
        )
        if (
            res.returncode != 0
            or res.timed_out
            or res.killed_for_budget
            or not await asyncio.to_thread(out_path.exists)
        ):
            log.warning(
                "ffmpeg merge failed (rc=%s, timeout=%s, budget=%s): %s",
                res.returncode,
                res.timed_out,
                res.killed_for_budget,
                res.stderr_text()[-200:].strip(),
            )
            await asyncio.to_thread(out_path.unlink, missing_ok=True)
            return None
        try:
            probed = await probe_file(out_path, runner=run, compute_hash=compute_hash)
        except Exception:
            probed = None
        if (
            probed is None
            or probed.kind is not ItemKind.VIDEO
            or not probed.has_audio
            or (
                require_native
                and not is_native_video(
                    container=probed.container,
                    video_codec=probed.video_codec,
                    audio_codec=probed.audio_codec,
                    pix_fmt=probed.pix_fmt,
                    native_hevc=native_hevc_ok,
                )
            )
        ):
            await asyncio.to_thread(out_path.unlink, missing_ok=True)
            return None
        return probed

    audio_limit = ["-t", str(audio_duration)] if audio_duration is not None else []
    base_inputs = [
        exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-protocol_whitelist", "file", "-i", str(video_path),
        "-protocol_whitelist", "file", *audio_limit, "-i", str(audio_path),
        "-map", "0:V", "-map", "1:a:0",
    ]  # fmt: skip
    mp4_out = dest.with_suffix(".mp4")

    if mode is DeliveryMode.ORIGINAL:
        copy_mp4 = [*base_inputs, "-c", "copy", "-movflags", "+faststart", "-f", "mp4", str(mp4_out)]
        probed = await _run_merge(mp4_out, copy_mp4, require_native=False, native_hevc_ok=True)
        if probed is not None:
            return mp4_out, Processing.MERGED, probed
        mkv_out = dest.with_suffix(".mkv")
        copy_mkv = [*base_inputs, "-c", "copy", "-f", "matroska", str(mkv_out)]
        probed = await _run_merge(mkv_out, copy_mkv, require_native=False, native_hevc_ok=True)
        return (mkv_out, Processing.MERGED, probed) if probed is not None else None

    # Optimistic native stream-copy when discovery codec hints are already Telegram-native: skips pre-probe;
    # the post-merge ffprobe (`require_native=True`) still enforces container/codec/8-bit yuv420p.
    hint_can_copy = (
        bool(video_codec)
        and can_remux_to_mp4(
            video_codec=video_codec,
            audio_codec=audio_fam,
            pix_fmt=None,
            native_hevc=native_hevc,
        )
        and (audio_fam is None or audio_fam in NATIVE_AUDIO_CODECS)
    )
    if hint_can_copy:
        copy_mp4 = [*base_inputs, "-c", "copy", "-movflags", "+faststart", "-f", "mp4", str(mp4_out)]
        probed = await _run_merge(mp4_out, copy_mp4, require_native=True, native_hevc_ok=native_hevc)
        if probed is not None:
            log_event(
                log,
                logging.INFO,
                "media prepared",
                processing=Processing.MERGED.value,
                prepare_s=round(time.monotonic() - t0, 2),
                in_bytes=in_bytes,
                out_bytes=probed.size_bytes,
                vcodec=probed.video_codec,
                acodec=probed.audio_codec,
            )
            return mp4_out, Processing.MERGED, probed

    try:
        v_info = await probe_file(video_path, runner=run, compute_hash=False)
    except Exception:
        return None
    if v_info.kind is not ItemKind.VIDEO:
        return None

    can_copy_mp4 = (
        not hint_can_copy
        and can_remux_to_mp4(
            video_codec=v_info.video_codec,
            audio_codec=audio_fam,
            pix_fmt=v_info.pix_fmt,
            native_hevc=native_hevc,
        )
        and (audio_fam is None or audio_fam in NATIVE_AUDIO_CODECS)
    )
    if can_copy_mp4:
        copy_mp4 = [*base_inputs, "-c", "copy", "-movflags", "+faststart", "-f", "mp4", str(mp4_out)]
        probed = await _run_merge(mp4_out, copy_mp4, require_native=True, native_hevc_ok=native_hevc)
        if probed is not None:
            log_event(
                log,
                logging.INFO,
                "media prepared",
                processing=Processing.MERGED.value,
                prepare_s=round(time.monotonic() - t0, 2),
                in_bytes=in_bytes,
                out_bytes=probed.size_bytes,
                vcodec=probed.video_codec,
                acodec=probed.audio_codec,
            )
            return mp4_out, Processing.MERGED, probed

    hw = await _hw_h264_encoder(exe, run)
    encoders: tuple[str | None, ...] = (hw, None) if hw is not None else (None,)
    probed = None
    for enc in encoders:
        encode_args = _transcode_encode_args(
            video_codec=v_info.video_codec,
            audio_codec=audio_codec,
            duration_seconds=v_info.duration_seconds,
            max_file_bytes=max_file_bytes,
            source_video_bytes=video_bytes,
            hw_encoder=enc,
            width=v_info.width,
            height=v_info.height,
        )
        tc_args = [*base_inputs, *encode_args, "-movflags", "+faststart", "-f", "mp4", str(mp4_out)]
        async with _transcode_semaphore():
            probed = await _run_merge(mp4_out, tc_args, require_native=True, native_hevc_ok=False)
        if probed is not None:
            break
    if probed is None:
        return None
    log_event(
        log,
        logging.INFO,
        "media prepared",
        processing=Processing.TRANSCODED.value,
        prepare_s=round(time.monotonic() - t0, 2),
        in_bytes=in_bytes,
        out_bytes=probed.size_bytes,
        vcodec=probed.video_codec,
        acodec=probed.audio_codec,
    )
    return mp4_out, Processing.TRANSCODED, probed


async def prepare_assets(
    assets: list[MediaAsset],
    *,
    mode: DeliveryMode,
    native_hevc: bool = False,
    runner: ProcessRunner | None = None,
    ffmpeg: str | None = None,
    min_free_bytes: int = 0,
    max_file_bytes: int | None = None,
    video_cap_bytes: int | None = None,
    deadline: Deadline | None = None,
) -> list[MediaAsset]:
    """Prepare for playback by default, or compress videos above an explicitly requested cap."""
    if mode is DeliveryMode.ORIGINAL and video_cap_bytes is None:
        return assets
    # `ffmpeg=None` -> look it up on PATH; an explicit empty string means "FFmpeg is unavailable".
    exe = shutil.which("ffmpeg") if ffmpeg is None else ffmpeg
    if not exe:
        return assets
    run = runner or SubprocessRunner()
    if video_cap_bytes is not None and max_file_bytes is not None:
        video_cap_bytes = min(video_cap_bytes, max_file_bytes)

    def _needs_prepare(asset: MediaAsset) -> bool:
        if asset.kind is not ItemKind.VIDEO:
            return False
        if video_cap_bytes is not None:
            return asset.size_bytes > video_cap_bytes
        return not is_native_video(
            container=asset.container,
            video_codec=asset.video_codec,
            audio_codec=asset.audio_codec,
            pix_fmt=asset.pix_fmt,
            native_hevc=native_hevc,
        )

    targets = [i for i, a in enumerate(assets) if _needs_prepare(a)]
    if not targets:
        return assets

    if deadline is not None:
        deadline.check()
    step_timeout = max(1.0, deadline.remaining()) if deadline is not None else 120.0
    sem = asyncio.Semaphore(min(REMUX_CONCURRENCY, len(targets)))

    async def _one(asset: MediaAsset) -> MediaAsset:
        async with sem:
            t0 = time.monotonic()
            if video_cap_bytes is not None:
                compressed = await _compress_video(
                    asset, cap=video_cap_bytes, runner=run, ffmpeg=exe,
                    min_free_bytes=min_free_bytes, deadline=deadline,
                )  # fmt: skip
                log_event(
                    log, logging.INFO, "video cap compression",
                    cap_bytes=video_cap_bytes,
                    in_bytes=asset.size_bytes,
                    out_bytes=compressed.size_bytes if compressed is not None else None,
                    prepare_s=round(time.monotonic() - t0, 2),
                )  # fmt: skip
                return compressed if compressed is not None else asset  # delivery rejects a remaining over-cap file
            if can_remux_to_mp4(
                video_codec=asset.video_codec,
                audio_codec=asset.audio_codec,
                pix_fmt=asset.pix_fmt,
                native_hevc=native_hevc,
            ):
                remuxed = await remux_to_mp4(
                    asset, runner=run, ffmpeg=exe, timeout=step_timeout, min_free_bytes=min_free_bytes
                )
                if remuxed is not None and (
                    max_file_bytes is None or remuxed.size_bytes <= max_file_bytes or asset.size_bytes > max_file_bytes
                ):
                    log_event(
                        log,
                        logging.INFO,
                        "media prepared",
                        processing=remuxed.processing.value,
                        prepare_s=round(time.monotonic() - t0, 2),
                        in_bytes=asset.size_bytes,
                        out_bytes=remuxed.size_bytes,
                        vcodec=remuxed.video_codec,
                        acodec=remuxed.audio_codec,
                    )
                    return remuxed
                log.info("lossless remux not possible; falling back to H.264/AAC transcode")
            transcoded = await transcode_to_mp4(
                asset,
                runner=run,
                ffmpeg=exe,
                timeout=step_timeout,
                min_free_bytes=min_free_bytes,
                max_file_bytes=max_file_bytes,
            )
            if transcoded is not None:
                log_event(
                    log,
                    logging.INFO,
                    "media prepared",
                    processing=transcoded.processing.value,
                    prepare_s=round(time.monotonic() - t0, 2),
                    in_bytes=asset.size_bytes,
                    out_bytes=transcoded.size_bytes,
                    vcodec=transcoded.video_codec,
                    acodec=transcoded.audio_codec,
                )
                return transcoded
            log.info("auto-transcode failed; keeping the original file (will be sent as a document)")
            return asset

    out = list(assets)
    if len(targets) == 1:
        idx = targets[0]
        out[idx] = await _one(assets[idx])
    else:
        converted = await asyncio.gather(*(_one(assets[idx]) for idx in targets))
        for idx, asset in zip(targets, converted, strict=True):
            out[idx] = asset
    return out
