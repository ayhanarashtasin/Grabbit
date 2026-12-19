"""Verify that a higher-bitrate TikTok track matches the original soundtrack before copying it."""

from __future__ import annotations

import asyncio
import math
import shutil
from array import array
from pathlib import Path

from app.core.contracts import ItemKind
from app.core.deadline import Deadline
from app.media.probe import AudioProbeInfo, ProbeInfo, probe_audio_file, probe_file, probe_video_and_audio
from app.services.subprocess_runner import ProcessRunner, sanitized_env

_SYNC_TOLERANCE = 0.08  # seconds; allows an AAC packet at either end without accepting a shifted track
_SAMPLE_RATE = 4_000
_BITRATE_GAIN = 1.1  # the other track must carry over 10% more bits to be worth swapping in


def audio_cannot_be_better(alternate: AudioProbeInfo, original: AudioProbeInfo) -> bool:
    """True when the alternate track is ruled out by its codec or bitrate alone.

    Both facts are stated in the MP4 header, so they read the same from the first bytes of the file as
    from the whole file: a caller can ask this before downloading the rest.
    """
    return (
        alternate.codec != "aac"
        or not alternate.bit_rate
        or not original.bit_rate
        or alternate.bit_rate <= original.bit_rate * _BITRATE_GAIN
    )


async def _audio_sample(
    ffmpeg: str, runner: ProcessRunner, path: Path, start: float, length: float, deadline: Deadline
) -> array:
    args = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file",
        "-ss", str(start), "-i", str(path), "-map", "0:a:0", "-t", str(length),
        "-ac", "1", "-ar", str(_SAMPLE_RATE), "-f", "s16le", "pipe:1",
    ]  # fmt: skip
    result = await runner.run(
        args,
        cwd=path.parent,
        env=sanitized_env(path.parent),
        timeout=deadline.cap(3.0),
        max_stdout=100_000,
    )
    return array("h", result.stdout) if result.returncode == 0 and not result.timed_out else array("h")


async def _matching_audio(
    ffmpeg: str, runner: ProcessRunner, original: Path, alternate: Path, duration: float, deadline: Deadline
) -> bool:
    # Check all of short clips and check the beginning, middle, and end of longer clips in parallel.
    length = min(duration, 7.0) if duration <= 7.0 else 1.5
    end = max(0.0, duration - length - 0.05)
    starts = (0.0,) if duration <= 7.0 else (0.0, end / 2, end)
    samples = await asyncio.gather(
        *(
            _audio_sample(ffmpeg, runner, path, start, length, deadline)
            for start in starts
            for path in (original, alternate)
        )
    )
    heard_audio = False
    for idx in range(0, len(samples), 2):
        left, right = samples[idx], samples[idx + 1]
        count = min(len(left), len(right))
        if count < length * _SAMPLE_RATE * 0.95:
            return False
        left, right = left[:count], right[:count]
        left_energy = sum(value * value for value in left)
        right_energy = sum(value * value for value in right)
        if max(left_energy, right_energy) < count * 32**2:
            continue
        power = math.sqrt(left_energy * right_energy)
        if not power or sum(a * b for a, b in zip(left, right, strict=True)) < 0.96 * power:
            return False
        heard_audio = True
    return heard_audio


async def _copy_audio_merge(
    ffmpeg: str,
    original: Path,
    alternate: Path,
    dest: Path,
    duration: float,
    deadline: Deadline,
    *,
    runner: ProcessRunner,
    min_free_bytes: int,
    max_dir_bytes: int | None,
    compute_hash: bool,
) -> tuple[Path, ProbeInfo, AudioProbeInfo] | None:
    base_inputs = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-protocol_whitelist", "file", "-i", str(original),
        "-protocol_whitelist", "file", "-t", str(duration), "-i", str(alternate),
        "-map", "0:V", "-map", "1:a:0",
    ]  # fmt: skip
    attempts = (
        (dest.with_suffix(".mp4"), [*base_inputs, "-c", "copy", "-movflags", "+faststart", "-f", "mp4"]),
        (dest.with_suffix(".mkv"), [*base_inputs, "-c", "copy", "-f", "matroska"]),
    )
    for out_path, args in attempts:
        await asyncio.to_thread(out_path.unlink, missing_ok=True)
        res = await runner.run(
            [*args, str(out_path)],
            cwd=dest.parent,
            env=sanitized_env(dest.parent),
            timeout=deadline.cap(4.0),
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
            await asyncio.to_thread(out_path.unlink, missing_ok=True)
            continue
        try:
            video_info, audio_info = await probe_video_and_audio(
                out_path, runner=runner, timeout=deadline.cap(3.0), compute_hash=compute_hash
            )
        except Exception:
            video_info, audio_info = None, None
        if video_info is not None and video_info.kind is ItemKind.VIDEO and video_info.has_audio and audio_info:
            return out_path, video_info, audio_info
        await asyncio.to_thread(out_path.unlink, missing_ok=True)
    return None


async def copy_better_tiktok_audio_with_probe(
    original: Path,
    alternate: Path,
    dest: Path,
    original_audio: AudioProbeInfo,
    deadline: Deadline,
    *,
    runner: ProcessRunner,
    min_free_bytes: int,
    max_file_bytes: int | None,
    max_dir_bytes: int | None,
    original_video: ProbeInfo | None = None,
    compute_hash: bool = True,
) -> tuple[Path, ProbeInfo] | None:
    """Keep the selected video, copying better audio only when content and timing agree."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not original_audio.bit_rate:
        return None
    alt = await probe_audio_file(alternate, runner=runner, allow_video=True, timeout=deadline.cap(3.0))
    if (
        audio_cannot_be_better(alt, original_audio)
        or (alt.channels or 0) < (original_audio.channels or 0)
        or (alt.sample_rate or 0) < (original_audio.sample_rate or 0)
        or alt.start_seconds is None
        or original_audio.start_seconds is None
        or abs(alt.start_seconds - original_audio.start_seconds) > _SYNC_TOLERANCE
        or alt.duration_seconds < original_audio.duration_seconds - _SYNC_TOLERANCE
    ):
        return None
    duration = original_audio.duration_seconds
    if not await _matching_audio(ffmpeg, runner, original, alternate, duration, deadline):
        return None
    merged = await _copy_audio_merge(
        ffmpeg,
        original,
        alternate,
        dest,
        duration,
        deadline,
        runner=runner,
        min_free_bytes=min_free_bytes,
        max_dir_bytes=max_dir_bytes,
        compute_hash=compute_hash,
    )
    if merged is None:
        return None
    path, after, output = merged
    before = (
        original_video
        if original_video is not None
        else await probe_file(original, runner=runner, timeout=deadline.cap(3.0), compute_hash=False)
    )
    if (
        before.duration_seconds is None
        or after.duration_seconds is None
        or abs(before.duration_seconds - after.duration_seconds) > _SYNC_TOLERANCE
        or abs(output.duration_seconds - duration) > _SYNC_TOLERANCE
        or output.start_seconds is None
        or abs(output.start_seconds - original_audio.start_seconds) > _SYNC_TOLERANCE
        or not output.bit_rate
        or output.bit_rate <= original_audio.bit_rate * _BITRATE_GAIN
        or (max_file_bytes is not None and after.size_bytes > max_file_bytes)
    ):
        return None
    return path, after


async def copy_better_tiktok_audio(
    original: Path,
    alternate: Path,
    dest: Path,
    original_audio: AudioProbeInfo,
    deadline: Deadline,
    *,
    runner: ProcessRunner,
    min_free_bytes: int,
    max_file_bytes: int | None,
    max_dir_bytes: int | None,
) -> Path | None:
    """Keep the selected video, copying better audio only when content and timing agree."""
    result = await copy_better_tiktok_audio_with_probe(
        original,
        alternate,
        dest,
        original_audio,
        deadline,
        runner=runner,
        min_free_bytes=min_free_bytes,
        max_file_bytes=max_file_bytes,
        max_dir_bytes=max_dir_bytes,
        compute_hash=False,
    )
    return result[0] if result is not None else None
