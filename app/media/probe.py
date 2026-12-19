"""FFprobe-based media validation (T04.1, FR-04, architecture section 9).

Probing is purely LOCAL: `-protocol_whitelist file` stops a malicious playlist/HLS/concat file
from making ffprobe reach out to the network, and the path is always an absolute file inside a
job workspace. (`-nostdin` is an ffmpeg-only flag - ffprobe aborts on it - so stdin is closed
by the process runner instead.)

Common still photos (baseline/progressive 8-bit JPEG, PNG, still WebP) are recognised from their
headers in-process instead: a carousel of 20 photos otherwise spends seconds starting 20 ffprobe
processes on a busy host. The header reader reports exactly what ffprobe reports for those files
(see the parity tests) and hands everything else - other formats, animation, transparency chunks,
unusual JPEG layouts, malformed headers - to ffprobe, which stays the authority.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from app.core.contracts import ItemKind
from app.core.errors import BotError, ErrorCode
from app.services.subprocess_runner import ProcessResult, ProcessRunner, SubprocessRunner, sanitized_env

_IMAGE_FORMATS = {
    "image2": "jpeg",
    "jpeg_pipe": "jpeg",
    "png_pipe": "png",
    "webp_pipe": "webp",
    "gif": "gif",
    "bmp_pipe": "bmp",
    "tiff_pipe": "tiff",
    "avif": "avif",
    "heif": "heif",
    "apng": "png",
}
_MIME = {
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "tiff": "image/tiff",
    "avif": "image/avif",
    "heif": "image/heif",
    "mp4": "video/mp4",
    "mov": "video/quicktime",
    "mkv": "video/x-matroska",
    "webm": "video/webm",
    "flv": "video/x-flv",
    "mpegts": "video/mp2t",
    "avi": "video/x-msvideo",
}
HASH_VIDEO_LIMIT = 50_000_000  # hashing a 2 GB video costs seconds; photos (the hash use-case) always hashed
# JPEG SOF / PNG IHDR / WebP frame headers sit far inside the first MiB; anything later goes to ffprobe.
PHOTO_HEADER_BYTES = 1 << 20
# SOF0 baseline, SOF1 extended, SOF2 progressive (Huffman): the layouts FFmpeg maps by subsampling.
_JPEG_SOF = frozenset({0xC0, 0xC1, 0xC2})
# Any other SOF (lossless, arithmetic, hierarchical): let ffprobe decide.
_JPEG_OTHER_SOF = frozenset({0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
# (horizontal, vertical) sampling factors per component after FFmpeg's normalisation -> its pix_fmt.
_JPEG_PIX_FMT = {
    ((1, 1, 1), (1, 1, 1)): "yuvj444p",
    ((2, 1, 1), (1, 1, 1)): "yuvj422p",
    ((2, 1, 1), (2, 1, 1)): "yuvj420p",
    ((1, 1, 1), (2, 1, 1)): "yuvj440p",
    ((4, 1, 1), (1, 1, 1)): "yuvj411p",
}
# (colour type, bit depth) -> FFmpeg's PNG pix_fmt. Sub-byte depths are left to ffprobe.
_PNG_PIX_FMT = {
    (0, 8): "gray",
    (0, 16): "gray16be",
    (2, 8): "rgb24",
    (2, 16): "rgb48be",
    (3, 8): "pal8",
    (4, 8): "ya8",
    (4, 16): "ya16be",
    (6, 8): "rgba",
    (6, 16): "rgba64be",
}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class ProbeInfo:
    kind: ItemKind
    container: str
    mime_type: str
    size_bytes: int
    width: int | None
    height: int | None
    duration_seconds: float | None
    video_codec: str | None
    audio_codec: str | None
    pix_fmt: str | None
    has_audio: bool
    sha256: str | None


@dataclass(frozen=True)
class AudioProbeInfo:
    format_name: str
    codec: str
    duration_seconds: float
    bit_rate: int | None = None
    sample_rate: int | None = None
    channels: int | None = None
    start_seconds: float | None = None


def _audio_int(value: object) -> int | None:
    text = str(value)
    return int(text) if len(text) <= 10 and text.isascii() and text.isdecimal() else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ in-process photo headers
def _jpeg_frame(segment: bytes, adobe_transform: int | None, itu601: bool) -> tuple[int, int, str] | None:
    """Mirror FFmpeg's mjpeg pix_fmt choice for the frame layouts it maps directly; None otherwise."""
    if len(segment) < 6:
        return None
    precision, count = segment[0], segment[5]
    height, width = int.from_bytes(segment[1:3], "big"), int.from_bytes(segment[3:5], "big")
    if precision != 8 or not width or not height or len(segment) < 6 + 3 * count:
        return None  # 12/16-bit samples, a height deferred to a DNL marker, or a truncated header
    ids = [segment[6 + 3 * k] for k in range(count)]
    hs = [segment[7 + 3 * k] >> 4 for k in range(count)]
    vs = [segment[7 + 3 * k] & 0x0F for k in range(count)]
    # FFmpeg halves all horizontal (vertical) sampling factors when every one of them is 2.
    if all(h == 2 for h in hs):
        hs = [1] * count
    if all(v == 2 for v in vs):
        vs = [1] * count
    if count == 1:
        return (width, height, "gray") if (hs, vs) == ([1], [1]) else None
    if count != 3 or adobe_transform == 0 or ids in ([0x52, 0x47, 0x42], [0x51, 0x46, 0x41]):
        return None  # CMYK/YCCK, or RGB-coded ("RGB", "QFA", Adobe transform 0): FFmpeg uses other formats
    pix_fmt = _JPEG_PIX_FMT.get((tuple(hs), tuple(vs)))
    if pix_fmt is None:
        return None
    return width, height, pix_fmt.replace("yuvj", "yuv") if itu601 else pix_fmt


def _jpeg_header(data: bytes) -> tuple[int, int, str] | None:
    """(width, height, pix_fmt) from the frame header of a JPEG, or None to let ffprobe decide."""
    if not data.startswith(b"\xff\xd8"):
        return None
    pos, end = 2, len(data)
    adobe_transform: int | None = None
    itu601 = False
    while pos < end:
        if data[pos] != 0xFF:
            return None  # not at a marker: an unusual layout that ffprobe should judge
        while pos < end and data[pos] == 0xFF:  # optional fill bytes before a marker
            pos += 1
        if pos >= end:
            return None
        marker = data[pos]
        pos += 1
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue  # stand-alone markers carry no length
        if marker in (0x00, 0xD8, 0xD9, 0xDA) or marker in _JPEG_OTHER_SOF:
            return None  # stuffing, a second SOI, EOI, a scan before a usable frame header, other coding
        if pos + 2 > end:
            return None
        length = int.from_bytes(data[pos : pos + 2], "big")
        if length < 2 or pos + length > end:
            return None
        segment = data[pos + 2 : pos + length]
        if marker in _JPEG_SOF:
            return _jpeg_frame(segment, adobe_transform, itu601)
        if marker == 0xEE and segment.startswith(b"Adobe") and len(segment) >= 12:
            adobe_transform = segment[11]
        elif marker == 0xFE and segment.startswith(b"CS=ITU601"):
            itu601 = True  # FFmpeg then reports limited-range yuv* instead of yuvj*
        pos += length
    return None


def _png_header(data: bytes) -> tuple[int, int, str] | None:
    if len(data) < 33 or not data.startswith(_PNG_SIGNATURE):
        return None
    if int.from_bytes(data[8:12], "big") != 13 or data[12:16] != b"IHDR":
        return None
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    pix_fmt = _PNG_PIX_FMT.get((data[25], data[24]))
    if not width or not height or pix_fmt is None:
        return None
    pos = 8
    while pos + 8 <= len(data):
        kind = data[pos + 4 : pos + 8]
        if kind == b"IDAT":
            return width, height, pix_fmt
        if kind in (b"acTL", b"tRNS"):
            return None  # APNG, or transparency that changes FFmpeg's reported format
        pos += 12 + int.from_bytes(data[pos : pos + 4], "big")
    return None


def _webp_header(data: bytes) -> tuple[int, int, str] | None:
    if len(data) < 20 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    pos, canvas, alpha_flag, alpha_chunk = 12, None, False, False

    def result(width: int, height: int, pix_fmt: str) -> tuple[int, int, str] | None:
        if not width or not height or (canvas is not None and canvas != (width, height)):
            return None
        return width, height, pix_fmt

    while pos + 8 <= len(data):
        fourcc, size = data[pos : pos + 4], int.from_bytes(data[pos + 4 : pos + 8], "little")
        body = data[pos + 8 : pos + 8 + min(size, 16)]  # only the frame headers are needed
        if fourcc == b"VP8X":
            if size < 10 or len(body) < 10 or body[0] & 0x02:
                return None  # truncated, or animated: ffprobe decides
            alpha_flag = bool(body[0] & 0x10)
            canvas = (1 + int.from_bytes(body[4:7], "little"), 1 + int.from_bytes(body[7:10], "little"))
        elif fourcc == b"ALPH":
            alpha_chunk = True
        elif fourcc == b"VP8 ":
            if len(body) < 10 or body[0] & 0x01 or body[3:6] != b"\x9d\x01\x2a" or alpha_flag != alpha_chunk:
                return None  # not a key frame, a bad start code, or an inconsistent alpha declaration
            width = int.from_bytes(body[6:8], "little") & 0x3FFF
            height = int.from_bytes(body[8:10], "little") & 0x3FFF
            return result(width, height, "yuva420p" if alpha_chunk else "yuv420p")
        elif fourcc == b"VP8L":
            if len(body) < 5 or body[0] != 0x2F:
                return None
            bits = int.from_bytes(body[1:5], "little")
            return result((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1, "argb")
        elif fourcc in (b"ANIM", b"ANMF"):
            return None
        pos += 8 + size + (size & 1)
    return None


def photo_from_header(path: Path, size: int, *, compute_hash: bool = True) -> ProbeInfo | None:
    """Recognise a common still photo from its first bytes. None hands the file to ffprobe."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as handle:
        data = handle.read(PHOTO_HEADER_BYTES)
    for container, reader in (("jpeg", _jpeg_header), ("png", _png_header), ("webp", _webp_header)):
        try:
            found = reader(data)
        except (IndexError, ValueError):
            found = None  # defensive: a malformed header is ffprobe's call, never a crash
        if found is None:
            continue
        width, height, pix_fmt = found
        return ProbeInfo(
            kind=ItemKind.PHOTO,
            container=container,
            mime_type=_MIME[container],
            size_bytes=size,
            width=width,
            height=height,
            duration_seconds=None,
            video_codec=None,
            audio_codec=None,
            pix_fmt=pix_fmt,
            has_audio=False,
            sha256=_sha256(path) if compute_hash else None,
        )
    return None


# ------------------------------------------------------------------ in-process MP4 track header
def _mp4_boxes(data: bytes, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """(type, body start, body end) of each box in `data[start:end]`. A box cut short by the end of a
    prefix is still yielded (clamped), so the children at its start stay readable."""
    pos = start
    while pos + 8 <= end:
        size = int.from_bytes(data[pos : pos + 4], "big")
        kind = data[pos + 4 : pos + 8]
        header = 8
        if size == 1:  # a 64-bit size follows the type
            if pos + 16 > end:
                return
            size = int.from_bytes(data[pos + 8 : pos + 16], "big")
            header = 16
        elif size == 0:  # the box runs to the end of the file
            size = end - pos
        if size < header:
            return
        yield kind, pos + header, min(end, pos + size)
        pos += size


def _mp4_child(data: bytes, parent: tuple[int, int] | None, kind: bytes) -> tuple[int, int] | None:
    if parent is None:
        return None
    for found, start, end in _mp4_boxes(data, *parent):
        if found == kind:
            return start, end
    return None


def mp4_video_track(data: bytes) -> tuple[int, int, str] | None:
    """(display width, display height, sample-entry fourcc) of the first video track of an MP4, read
    from the START of the file.

    A "fast start" file keeps `moov` in front of the media data and the track's sample description
    in front of its sample tables, so a prefix of a few kilobytes is enough when the video track
    comes first. None means not found or unusual: the caller then knows nothing more than before.
    """
    try:
        moov = _mp4_child(data, (0, len(data)), b"moov")
        if moov is None:
            return None
        for kind, start, end in _mp4_boxes(data, *moov):
            if kind != b"trak":
                continue
            mdia = _mp4_child(data, (start, end), b"mdia")
            hdlr = _mp4_child(data, mdia, b"hdlr")
            if hdlr is None or data[hdlr[0] + 8 : hdlr[0] + 12] != b"vide":
                continue
            stbl = _mp4_child(data, _mp4_child(data, mdia, b"minf"), b"stbl")
            stsd = _mp4_child(data, stbl, b"stsd")
            if stsd is None or stsd[1] - stsd[0] < 8 + 36:
                return None
            entry = stsd[0] + 8  # version/flags and entry count, then the first sample entry
            fourcc = data[entry + 4 : entry + 8]
            width = int.from_bytes(data[entry + 32 : entry + 34], "big")
            height = int.from_bytes(data[entry + 34 : entry + 36], "big")
            if not width or not height or not (fourcc.isascii() and fourcc.isalnum()):
                return None
            tkhd = _mp4_child(data, (start, end), b"tkhd")
            if tkhd is not None and tkhd[1] > tkhd[0]:
                matrix = tkhd[0] + (52 if data[tkhd[0]] == 1 else 40)
                if matrix + 20 <= tkhd[1]:
                    a, b, c, d = (
                        int.from_bytes(data[matrix + off : matrix + off + 4], "big", signed=True)
                        for off in (0, 4, 12, 16)
                    )
                    if a == 0 and d == 0 and abs(b) == 0x10000 and abs(c) == 0x10000:
                        width, height = height, width  # stored sideways: report the display orientation
            return width, height, fourcc.decode("ascii")
    except (IndexError, ValueError):
        return None  # defensive: a malformed header is simply not understood
    return None


def _rotation(stream: dict) -> int:
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                return round(float(side["rotation"])) % 360
            except (TypeError, ValueError):
                return 0
    try:
        return int(stream.get("tags", {}).get("rotate", 0)) % 360
    except (TypeError, ValueError):
        return 0


def _container(format_name: str, ext: str, brand: str | None) -> str:
    names = set(format_name.split(","))
    if names & set(_IMAGE_FORMATS):
        return next(_IMAGE_FORMATS[n] for n in format_name.split(",") if n in _IMAGE_FORMATS)
    if "mov" in names or "mp4" in names:
        return "mov" if (brand or "").strip().lower() == "qt" or ext == ".mov" else "mp4"
    if "matroska" in names or "webm" in names:
        return "webm" if ext == ".webm" else "mkv"
    if "flv" in names:
        return "flv"
    if "mpegts" in names:
        return "mpegts"
    if "avi" in names:
        return "avi"
    return "other"


def parse_probe(data: dict, path: Path, size: int) -> ProbeInfo:
    """Turn ffprobe JSON into a `ProbeInfo`; raise MEDIA_INVALID for anything we must not send."""
    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    video = next(
        (s for s in streams if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")),
        None,
    )
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    container = _container(
        str(fmt.get("format_name", "")), path.suffix.lower(), (fmt.get("tags") or {}).get("major_brand")
    )

    if container in {v for v in _IMAGE_FORMATS.values()}:
        kind = ItemKind.PHOTO
    elif video is not None:
        kind = ItemKind.VIDEO
    else:
        raise BotError(ErrorCode.MEDIA_INVALID, "no video stream (audio-only or unrecognised file)")
    if video is None:
        raise BotError(ErrorCode.MEDIA_INVALID, "no decodable image/video stream")

    width, height = video.get("width"), video.get("height")
    if not width or not height:
        raise BotError(ErrorCode.MEDIA_INVALID, "missing dimensions")
    if _rotation(video) in {90, 270}:
        width, height = height, width  # display orientation, so aspect ratio is preserved
    duration = None
    if kind is ItemKind.VIDEO:
        raw = fmt.get("duration") or video.get("duration")
        try:
            duration = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            duration = None
        if duration is not None and duration <= 0:
            raise BotError(ErrorCode.MEDIA_INVALID, "zero-length video")
    return ProbeInfo(
        kind=kind,
        container=container,
        mime_type=_MIME.get(container, "application/octet-stream"),
        size_bytes=size,
        width=int(width),
        height=int(height),
        duration_seconds=duration,
        video_codec=(video.get("codec_name") if kind is ItemKind.VIDEO else None),
        audio_codec=(audio.get("codec_name") if audio else None),
        pix_fmt=video.get("pix_fmt"),
        has_audio=audio is not None,
        sha256=None,
    )


async def _run_probe(
    path: Path,
    *,
    runner: ProcessRunner | None,
    ffprobe: str | None,
    timeout: float,
) -> ProcessResult:
    exe = ffprobe or shutil.which("ffprobe")
    if not exe:
        raise BotError(ErrorCode.EXTRACTOR_CHANGED, "ffprobe is not installed")
    return await (runner or SubprocessRunner()).run(
        [
            exe,
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        cwd=path.parent,
        env=sanitized_env(path.parent),
        timeout=timeout,
        max_stdout=2_000_000,
    )


def _probe_json(result: ProcessResult) -> dict:
    if result.timed_out:
        raise BotError(ErrorCode.DOWNLOAD_TIMEOUT, "ffprobe timed out")
    if result.returncode != 0:
        raise BotError(ErrorCode.MEDIA_INVALID, f"ffprobe rejected the file: {result.stderr_text()[-200:]}")
    try:
        return json.loads(result.stdout_text())
    except ValueError:
        raise BotError(ErrorCode.MEDIA_INVALID, "ffprobe output was not JSON") from None


def _parse_audio_probe(data: dict, *, allow_video: bool = False) -> AudioProbeInfo:
    audio = None
    for stream in data.get("streams") or []:
        if (
            not allow_video
            and stream.get("codec_type") == "video"
            and not (stream.get("disposition") or {}).get("attached_pic")
        ):
            raise BotError(ErrorCode.MEDIA_INVALID, "soundtrack contains a video stream")
        if stream.get("codec_type") == "audio" and audio is None:
            audio = stream
    if not audio or not audio.get("codec_name"):
        raise BotError(ErrorCode.MEDIA_INVALID, "soundtrack has no audio stream")
    fmt = data.get("format") or {}
    duration_hint = audio.get("duration") if allow_video else fmt.get("duration")
    fallback = fmt.get("duration") if allow_video else audio.get("duration")
    try:
        duration = float(duration_hint or fallback or 0)
    except (TypeError, ValueError):
        duration = 0
    if not math.isfinite(duration) or duration <= 0:
        raise BotError(ErrorCode.MEDIA_INVALID, "soundtrack has no usable duration")
    try:
        start = float(audio.get("start_time"))
    except (TypeError, ValueError):
        start = math.nan
    return AudioProbeInfo(
        str(fmt.get("format_name", "")),
        str(audio["codec_name"]),
        duration,
        bit_rate=_audio_int(audio.get("bit_rate")),
        sample_rate=_audio_int(audio.get("sample_rate")),
        channels=_audio_int(audio.get("channels")),
        start_seconds=start if math.isfinite(start) else None,
    )


async def probe_audio_file(
    path: Path, *, runner: ProcessRunner | None = None, timeout: float = 30.0, allow_video: bool = False
) -> AudioProbeInfo:
    """Inspect the first audio stream. Standalone audio may contain cover art."""
    data = _probe_json(await _run_probe(path, runner=runner, ffprobe=None, timeout=timeout))
    return _parse_audio_probe(data, allow_video=allow_video)


async def probe_video_and_audio(
    path: Path,
    *,
    runner: ProcessRunner | None = None,
    ffprobe: str | None = None,
    timeout: float = 30.0,
    compute_hash: bool = False,
) -> tuple[ProbeInfo, AudioProbeInfo | None]:
    """Run one `ffprobe` pass and return both `ProbeInfo` and optional `AudioProbeInfo`."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        raise BotError(ErrorCode.MEDIA_INVALID, "file missing") from None
    if size == 0:
        raise BotError(ErrorCode.MEDIA_INVALID, "empty file")
    probe_coro = _run_probe(path, runner=runner, ffprobe=ffprobe, timeout=timeout)
    if compute_hash and size <= HASH_VIDEO_LIMIT:
        result, digest = await asyncio.gather(probe_coro, asyncio.to_thread(_sha256, path))
    else:
        result = await probe_coro
        digest = None
    data = _probe_json(result)
    info = parse_probe(data, path, size)
    if digest is not None:
        info = ProbeInfo(**{**info.__dict__, "sha256": digest})
    audio_info: AudioProbeInfo | None = None
    if info.has_audio:
        try:
            audio_info = _parse_audio_probe(data, allow_video=True)
        except BotError:
            audio_info = None
    return info, audio_info


async def probe_file(
    path: Path,
    *,
    runner: ProcessRunner | None = None,
    ffprobe: str | None = None,
    timeout: float = 30.0,
    compute_hash: bool = True,
) -> ProbeInfo:
    """Probe one local photo or video."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        raise BotError(ErrorCode.MEDIA_INVALID, "file missing") from None
    if size == 0:
        raise BotError(ErrorCode.MEDIA_INVALID, "empty file")
    photo = await asyncio.to_thread(photo_from_header, path, size, compute_hash=compute_hash)
    if photo is not None:
        return photo
    probe_coro = _run_probe(path, runner=runner, ffprobe=ffprobe, timeout=timeout)
    if compute_hash and size <= HASH_VIDEO_LIMIT:
        # Overlap disk hashing with ffprobe startup/execution so hashing adds ~0 ms wall time.
        result, digest = await asyncio.gather(probe_coro, asyncio.to_thread(_sha256, path))
    else:
        result = await probe_coro
        digest = None
    info = parse_probe(_probe_json(result), path, size)
    if compute_hash and digest is None and info.kind is ItemKind.PHOTO:
        digest = await asyncio.to_thread(_sha256, path)
    if digest is not None:
        info = ProbeInfo(**{**info.__dict__, "sha256": digest})
    return info


def file_name_is_safe(name: str) -> bool:
    """Extractor-produced file names are only ever used inside the workspace, but reject the
    obviously hostile anyway (path separators, control characters, option-looking names)."""
    return (
        bool(name) and name == os.path.basename(name) and not name.startswith("-") and all(ord(c) >= 32 for c in name)
    )
