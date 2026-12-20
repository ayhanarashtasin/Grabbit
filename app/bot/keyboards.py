"""Inline keyboards and the compact callback-data protocol.

Callback data carries only an opaque 32-hex job id (or a fixed token) - never a URL - and is
always re-verified against the stored job (owner, chat, TTL) before anything happens.
"""

from __future__ import annotations

import re

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from app.bot import messages
from app.bot.i18n import DEFAULT_LANG, LANGUAGE_LABELS, LANGUAGES, t
from app.core.contracts import CaptionExpansion, DeliveryMode, JobRecord, Platform, PostView

ORIGINAL_PREFIX = "orig:"
ORIG_CMD_PREFIX = "/orig_"
RETRY_PREFIX = "retry:"
CAPTION_PREFIX = "caption:"
SOUNDTRACK_PREFIX = "sound:"
EXPAND_CAPTION_PREFIX = "expand-caption:"
COLLAPSE_CAPTION_PREFIX = "collapse-caption:"
SETTINGS_PREFIX = "set:"
LANG_PREFIX = "lang:"
INLINE_WAIT_DATA = "inl:wait"
INLINE_NAV_PREFIX = "inl:"
_JOB_ID = re.compile(r"^[0-9a-f]{32}$")
_INLINE_NAV = re.compile(r"^inl:([tix]):([mo]):([A-Za-z0-9_-]{1,48}):(\d{1,2})$")
_PLATFORM_CODES = {Platform.TIKTOK: "t", Platform.INSTAGRAM: "i", Platform.X: "x"}
_CODES_PLATFORM = {v: k for k, v in _PLATFORM_CODES.items()}
_MODE_CODES = {DeliveryMode.MEDIA: "m", DeliveryMode.ORIGINAL: "o"}
_CODES_MODE = {v: k for k, v in _MODE_CODES.items()}


def original_data(job_id: str) -> str:
    return ORIGINAL_PREFIX + job_id


def retry_data(job_id: str) -> str:
    return RETRY_PREFIX + job_id


def inline_wait_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="Grabbing...", callback_data=INLINE_WAIT_DATA)]]
    )


def inline_carousel_keyboard(
    platform: Platform, mode: DeliveryMode, post_id: str, index: int, total: int
) -> InlineKeyboardMarkup | None:
    if total <= 1:
        return None
    p = _PLATFORM_CODES[platform]
    m = _MODE_CODES[mode]
    buttons: list[InlineKeyboardButton] = []
    if index > 0:
        buttons.append(InlineKeyboardButton(text="‹ Prev", callback_data=f"inl:{p}:{m}:{post_id}:{index - 1}"))
    buttons.append(InlineKeyboardButton(text=f"{index + 1}/{total}", callback_data=f"inl:{p}:{m}:{post_id}:{index}"))
    if index < total - 1:
        buttons.append(InlineKeyboardButton(text="Next ›", callback_data=f"inl:{p}:{m}:{post_id}:{index + 1}"))
    if any(len(b.callback_data.encode("utf-8")) > 64 for b in buttons if b.callback_data):
        return None
    return InlineKeyboardMarkup(inline_keyboard=[buttons])


def parse_inline_nav(data: str | None) -> tuple[Platform, DeliveryMode, str, int] | None:
    """Parse `inl:<p>:<m>:<post_id>:<index>` or return None if malformed."""
    match = _INLINE_NAV.fullmatch(data or "")
    if not match:
        return None
    return _CODES_PLATFORM[match[1]], _CODES_MODE[match[2]], match[3], int(match[4])


def parse_job_callback(data: str | None, prefix: str) -> str | None:
    """Return the job id from `prefix<32 hex>` or None if the payload is malformed."""
    if not data or not data.startswith(prefix):
        return None
    job_id = data[len(prefix) :]
    return job_id if _JOB_ID.fullmatch(job_id) else None


def original_keyboard(job_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[_original_button(job_id)]])


def _original_button(job_id: str, *, lang: str | None = None) -> InlineKeyboardButton:
    return InlineKeyboardButton(
        text=messages.tr(lang, "original_files", messages.ORIGINAL_BUTTON), callback_data=original_data(job_id)
    )


def media_keyboard(
    job: JobRecord, *, original: bool, soundtrack: bool = False, lang: str | None = None
) -> InlineKeyboardMarkup | None:
    buttons = []
    if original:
        buttons.append(_original_button(job.id, lang=lang))
    if soundtrack:
        buttons.append(
            InlineKeyboardButton(
                text=messages.tr(lang, "soundtrack_button", messages.SOUNDTRACK_BUTTON),
                callback_data=SOUNDTRACK_PREFIX + job.id,
            )
        )
    if job.platform is Platform.X:
        buttons.append(
            InlineKeyboardButton(
                text=messages.tr(lang, "caption_button", messages.CAPTION_BUTTON), callback_data=CAPTION_PREFIX + job.id
            )
        )
    return InlineKeyboardMarkup(inline_keyboard=[buttons]) if buttons else None


def caption_view_keyboard(
    job: JobRecord,
    caption: CaptionExpansion,
    *,
    original: bool,
    expanded: bool = False,
    lang: str | None = None,
) -> InlineKeyboardMarkup:
    base = media_keyboard(job, original=original, lang=lang)
    rows = list(base.inline_keyboard) if base else []
    if caption.source_button_url:
        rows.append([InlineKeyboardButton(text="Open TikTok", url=caption.source_button_url)])
    prefix = COLLAPSE_CAPTION_PREFIX if expanded else EXPAND_CAPTION_PREFIX
    rows.append([InlineKeyboardButton(text="…", callback_data=prefix + job.id)])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def retry_keyboard(job_id: str, *, lang: str | None = None) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=messages.tr(lang, "retry", messages.RETRY_BUTTON), callback_data=retry_data(job_id)
                )
            ]
        ]
    )


def language_keyboard(*, source: str = "start", back: bool = False, lang: str | None = None) -> InlineKeyboardMarkup:
    """15x2 grid of all 30 supported languages, matching the onboarding screenshot."""
    rows = [
        [
            InlineKeyboardButton(text=label, callback_data=f"{LANG_PREFIX}{code}:{source}")
            for code, label in LANGUAGES[i : i + 2]
        ]
        for i in range(0, len(LANGUAGES), 2)
    ]
    if back:
        rows.append([InlineKeyboardButton(text=t(lang, "back"), callback_data=SETTINGS_PREFIX + "menu")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def settings_keyboard(
    current: DeliveryMode,
    inline_photos: bool,
    view: PostView,
    *,
    section: str | None = None,
    lang: str | None = None,
) -> InlineKeyboardMarkup:
    def button(text: str, choice: str, selected: bool = False) -> InlineKeyboardButton:
        return InlineKeyboardButton(text=("✓ " if selected else "") + text, callback_data=SETTINGS_PREFIX + choice)

    if section == "language":
        return language_keyboard(source="set", back=True, lang=lang)

    video_is_playable = current is DeliveryMode.MEDIA
    detailed = view is PostView.DETAIL
    playable_label, original_video_label = t(lang, "playable_media"), t(lang, "original_files")
    inline_label, original_photo_label = t(lang, "inline_photos"), t(lang, "original_photo_files")
    simple_label, detailed_label = t(lang, "simple"), t(lang, "detailed")
    if section is None:
        video = playable_label if video_is_playable else original_video_label
        photo = inline_label if inline_photos else original_photo_label
        reply = detailed_label if detailed else simple_label
        current_lang_label = LANGUAGE_LABELS.get(lang or DEFAULT_LANG, LANGUAGE_LABELS[DEFAULT_LANG])
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [button(f"{t(lang, 'video_delivery')}: {video} ›", "section:video")],
                [button(f"{t(lang, 'photo_delivery')}: {photo} ›", "section:photo")],
                [button(f"{t(lang, 'view_setting')}: {reply} ›", "section:view")],
                [button(f"{t(lang, 'language_label')}: {current_lang_label} ›", "section:language")],
            ]
        )

    options = {
        "video": [
            button(playable_label, "media", video_is_playable),
            button(original_video_label, "original", not video_is_playable),
        ],
        "photo": [
            button(inline_label, "photo:inline", inline_photos),
            button(original_photo_label, "photo:source", not inline_photos),
        ],
        "view": [
            button(simple_label, "view:simple", not detailed),
            button(detailed_label, "view:detail", detailed),
        ],
    }
    return InlineKeyboardMarkup(inline_keyboard=[options[section], [button(t(lang, "all_settings"), "menu")]])
