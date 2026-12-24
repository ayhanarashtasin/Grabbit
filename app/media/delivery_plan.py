"""Delivery planning (T04.3, T04.5, T04.6; PRD sections 4 and 6; architecture section 10).

A PURE function: ordered assets in, an ordered send plan out. No I/O, so every rule is testable.

Rules encoded here
* Source-only photos are documents. Send inline photos when selected and they fit Telegram's limits.
* A video is native only if Telegram's own player will handle it (H.264/AAC in MP4/MOV,
  see media.quality); otherwise a document.
* A video above the user's explicit cap after preparation is rejected with VIDEO_CAP_EXCEEDED.
* A file that exceeds the upload cap even as a document is REJECTED with FILE_TOO_LARGE - it is reported,
  never shrunk.
* Source order is the send order. The sequence is cut into contiguous runs of compatible album types
  (inline photos and native videos share one media group; documents stay separate), each run into
  batches of at most 10; a batch of one is sent individually (albums need 2-10 items).
* Attribution uses the submitted URL without query parameters or fragments. TikTok photo carousels
   have one source-link message after their last batch. X albums also use a separate source-link
   message for the `Download Caption` button. Photo results can show an optional `Original files` button.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import batched, groupby
from typing import Protocol
from unicodedata import category

from app.core.contracts import DeliveryMode, ItemKind, MediaAsset, Platform, PostDetails, PostView
from app.core.errors import ErrorCode
from app.media.quality import is_native_video

GROUP_MAX = 10
CAPTION_LIMIT = 1024  # Telegram: 0-1024 characters after entity parsing
_DETAIL_PLATFORMS = {Platform.TIKTOK: "TikTok", Platform.INSTAGRAM: "Instagram"}
_HASHTAG_OR_URL = re.compile(r"https?://\S+|[ \t]*#\w[^\s#]*", re.IGNORECASE)
type QuoteSpan = tuple[int, int]  # offset and length in UTF-16 units (Telegram entities)


@dataclass(frozen=True)
class CaptionLink:
    url: str
    label: str
    offset: int | None  # None means the link goes in a button attached to the media message.


class SendAs(StrEnum):
    VIDEO = "video"
    ANIMATION = "animation"
    PHOTO = "photo"
    DOCUMENT = "document"


@dataclass(frozen=True)
class Caps:
    file_bytes: int
    native_hevc: bool = False
    video_bytes: int | None = None
    photo_bytes: int = 0  # zero uses documents for photos


@dataclass(frozen=True)
class PlannedItem:
    asset: MediaAsset
    send_as: SendAs
    reason: str | None = None  # why a document was chosen over a native send (for logs / explanations)


@dataclass(frozen=True)
class Step:
    """One Telegram send: a single item (`len == 1`) or an album (2..10 items of one family)."""

    items: tuple[PlannedItem, ...]
    caption: str | None
    quote: QuoteSpan | None = None
    caption_link: CaptionLink | None = None

    @property
    def is_group(self) -> bool:
        return len(self.items) > 1

    @property
    def positions(self) -> list[int]:
        return [i.asset.position for i in self.items]


@dataclass(frozen=True)
class Rejected:
    position: int
    source_item_id: str
    code: ErrorCode
    reason: str


@dataclass(frozen=True)
class DeliveryPlan:
    steps: tuple[Step, ...]
    rejected: tuple[Rejected, ...]
    link_message: str | None  # text of the separate source-link message, or None when not needed
    button_on_media: bool  # 'Original files' button on the single media message itself
    button_on_link: bool  # ...or on the final link message
    overflow_quote: str | None = None


@dataclass(frozen=True)
class Attribution:
    captions: tuple[str | None, ...]
    link_message: str | None
    button_on_media: bool
    button_on_link: bool
    quote: QuoteSpan | None = None
    overflow_quote: str | None = None
    caption_link: CaptionLink | None = None


def utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def display_url(url: str) -> str:
    """Strip tracking query parameters and fragments (keep everything before `?` / `#`)."""
    return url.split("?", 1)[0].split("#", 1)[0]


def caption_for(url: str) -> str | None:
    clean = display_url(url)
    return clean if len(clean) <= CAPTION_LIMIT else None


def _compact_count(count: int) -> str:
    for scale, suffix in ((10**15, "Q"), (10**12, "T"), (10**9, "B"), (10**6, "M"), (10**3, "k")):
        # Round 999.95k to 1M instead of displaying 1000k.
        if count >= scale - scale // 20_000:
            whole, decimal = divmod((count * 10 + scale // 2) // scale, 10)
            return f"{whole}.{decimal}{suffix}" if decimal else f"{whole}{suffix}"
    return str(count)


def _stats_line(stats: PostDetails) -> str:
    counts = (("💬", stats.comments), ("🔁", stats.shares), ("❤️", stats.likes), ("👁️", stats.views))
    return "  ".join(f"{icon} {_compact_count(count)}" for icon, count in counts if count is not None)


def fits_inline_photo(size_bytes: int | None, width: int | None, height: int | None, cap: int) -> bool:
    if not cap or (size_bytes is not None and size_bytes > cap):
        return False
    return not (width and height) or (width + height <= 10_000 and max(width, height) <= 20 * min(width, height))


def _without_tiktok_hashtags(description: str) -> str:
    def remove_tag(match: re.Match[str]) -> str:
        token = match[0].lstrip(" \t")
        if not token.startswith("#"):
            return match[0]  # A fragment inside a URL is not a hashtag.
        for index, char in enumerate(token[1:], start=1):
            # Include combining marks and joiners in multilingual hashtags.
            if not (char.isalnum() or char in "_\u200c\u200d" or category(char).startswith("M")):
                return token[index:]  # Keep punctuation and prose following the hashtag.
        return ""

    lines = []
    for line in description.split("\n"):
        cleaned = _HASHTAG_OR_URL.sub(remove_tag, line)
        if cleaned == line or cleaned.strip(" \t,;|·，、"):
            lines.append(cleaned.strip() if cleaned != line else line)
    return "\n".join(lines).strip()


def plan_attribution(
    url: str,
    batch_sizes: Sequence[int],
    *,
    platform: Platform | None,
    mode: DeliveryMode,
    has_photo: bool,
    original_button_enabled: bool,
    expected_count: int | None = None,
    post_details: PostDetails | None = None,
    post_view: PostView = PostView.DETAIL,
) -> Attribution:
    """Choose the same captions and Original files placement for files, cached IDs and URLs."""
    if not batch_sizes:
        return Attribution((), None, False, False)
    link_text = display_url(url)
    button_allowed = mode is DeliveryMode.MEDIA and has_photo and original_button_enabled
    album = len(batch_sizes) > 1 or batch_sizes[0] > 1
    tiktok_carousel = platform is Platform.TIKTOK and has_photo and max(expected_count or 0, sum(batch_sizes)) > 1
    # Keep the separate source link for TikTok carousels and albums with a keyboard.
    closing_link = tiktok_carousel or (album and (button_allowed or platform is Platform.X))
    base_caption = None if closing_link else caption_for(url)
    caption = base_caption
    needs_link = len(batch_sizes) > 1 or base_caption is None
    quote = None
    overflow_quote = None
    label = _DETAIL_PLATFORMS.get(platform) if platform is not None else None
    if label and post_view is PostView.DETAIL and post_details is not None:
        stats = _stats_line(post_details)
        prefix = f"{stats}\n" if stats else ""
        description = post_details.description
        if platform is Platform.TIKTOK and description:
            description = _without_tiktok_hashtags(description)
        if description:
            if utf16_length(prefix + description) <= CAPTION_LIMIT:
                quote = (utf16_length(prefix), utf16_length(description))
            else:
                overflow_quote = description
        details = "\n".join(part for part in (stats, description if quote else None) if part)
        if details:
            caption = details
            if not closing_link:
                with_link = f"{details}\n{link_text}"
                if utf16_length(with_link) <= CAPTION_LIMIT:
                    caption = with_link
                else:
                    needs_link = True
    caption_link = None
    tiktok_video = platform is Platform.TIKTOK and not album and not has_photo
    if (
        label
        and not closing_link
        and len(batch_sizes) == 1
        and needs_link
        and (caption != base_caption or tiktok_video)
    ):
        # A text-link entity keeps the original destination without spending caption space on the URL.
        prefix = f"{caption}\n" if caption else ""
        if utf16_length(prefix + label) <= CAPTION_LIMIT:
            caption = prefix + label
            caption_link = CaptionLink(link_text, label, utf16_length(prefix))
        elif not album:
            caption_link = CaptionLink(link_text, label, None)
        if caption_link is not None:
            needs_link = False
    return Attribution(
        (caption,) + (base_caption,) * (len(batch_sizes) - 1),
        link_text if needs_link else None,
        button_allowed and not needs_link,
        button_allowed and needs_link,
        quote,
        overflow_quote,
        caption_link,
    )


def decide(asset: MediaAsset, caps: Caps) -> PlannedItem | Rejected:
    """Choose a native video, an unmodified file, or a rejection."""

    def reject() -> Rejected:
        return Rejected(
            asset.position, asset.source_item_id, ErrorCode.FILE_TOO_LARGE,
            f"{asset.size_bytes} bytes exceeds the {caps.file_bytes}-byte upload limit",
        )  # fmt: skip

    if asset.kind is ItemKind.PHOTO:
        if fits_inline_photo(asset.size_bytes, asset.width, asset.height, min(caps.file_bytes, caps.photo_bytes)):
            return PlannedItem(asset, SendAs.PHOTO)
        return (
            PlannedItem(asset, SendAs.DOCUMENT, "preserve the downloaded photo")
            if asset.size_bytes <= caps.file_bytes
            else reject()
        )

    if caps.video_bytes is not None and asset.size_bytes > caps.video_bytes:
        return Rejected(
            asset.position, asset.source_item_id, ErrorCode.VIDEO_CAP_EXCEEDED,
            f"{asset.size_bytes} bytes exceeds the user's {caps.video_bytes}-byte video cap",
        )  # fmt: skip

    native = asset.size_bytes <= caps.file_bytes and is_native_video(
        container=asset.container, video_codec=asset.video_codec, audio_codec=asset.audio_codec,
        pix_fmt=asset.pix_fmt, native_hevc=caps.native_hevc,
    )  # fmt: skip
    if native:
        return PlannedItem(asset, SendAs.VIDEO)
    if asset.size_bytes > caps.file_bytes:
        return reject()
    return PlannedItem(
        asset, SendAs.DOCUMENT,
        f"{asset.video_codec or 'unknown video codec'}/{asset.audio_codec or 'no audio'} in "
        f"{asset.container or 'unknown container'} is not natively playable in Telegram; "
        "sent as a file to keep quality",
    )  # fmt: skip


class _HasSendType(Protocol):
    @property
    def send_as(self) -> str: ...


def _album_family(send_as: str) -> str:
    """Telegram `sendMediaGroup` allows inline photos and videos in one album; documents stay separate."""
    return "media" if send_as in {SendAs.PHOTO, SendAs.VIDEO} else send_as


def chunk[T: _HasSendType](items: Sequence[T]) -> list[tuple[T, ...]]:
    """Split contiguous runs of compatible album types into batches of at most ten.

    Telegram's `sendMediaGroup` does not accept animations, so each animation stays a single-item batch.
    """
    out: list[tuple[T, ...]] = []
    for family, run in groupby(items, key=lambda item: _album_family(item.send_as)):
        size = 1 if family == SendAs.ANIMATION else GROUP_MAX
        out.extend(batched(run, size))
    return out


def plan_delivery(
    assets: list[MediaAsset],
    *,
    mode: DeliveryMode,
    caps: Caps,
    url: str,
    platform: Platform | None = None,
    original_button_enabled: bool = False,
    expected_count: int | None = None,
    post_details: PostDetails | None = None,
    post_view: PostView = PostView.DETAIL,
) -> DeliveryPlan:
    decisions = [decide(a, caps) for a in sorted(assets, key=lambda a: a.position)]
    planned = [d for d in decisions if isinstance(d, PlannedItem)]
    rejected = tuple(d for d in decisions if isinstance(d, Rejected))
    batches = chunk(planned)
    has_photo = any(i.asset.kind is ItemKind.PHOTO for i in planned)
    attribution = plan_attribution(
        url,
        [len(batch) for batch in batches],
        platform=platform,
        mode=mode,
        has_photo=has_photo,
        original_button_enabled=original_button_enabled,
        expected_count=expected_count,
        post_details=post_details,
        post_view=post_view,
    )
    return DeliveryPlan(
        steps=tuple(
            Step(
                batch,
                caption,
                attribution.quote if index == 0 else None,
                attribution.caption_link if index == 0 else None,
            )
            for index, (batch, caption) in enumerate(zip(batches, attribution.captions, strict=True))
        ),
        rejected=rejected,
        link_message=attribution.link_message,
        button_on_media=attribution.button_on_media,
        button_on_link=attribution.button_on_link,
        overflow_quote=attribution.overflow_quote,
    )
