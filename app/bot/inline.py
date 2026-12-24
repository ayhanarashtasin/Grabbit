"""Telegram Inline Mode handlers (`@bot <link>` without adding the bot to a chat).

Cached public posts return immediately as `InlineQueryResultCached*`. Uncached posts return a
placeholder card with a button so Telegram supplies `inline_message_id` in `chosen_inline_result`;
the existing queue/runner then stages the upload once in `INLINE_CACHE_CHAT_ID` and swaps the
placeholder in place with `edit_message_media`.
"""

from __future__ import annotations

import hashlib
import logging

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.types import (
    ChosenInlineResult,
    InlineQuery,
    InlineQueryResultArticle,
    InlineQueryResultCachedDocument,
    InlineQueryResultCachedMpeg4Gif,
    InlineQueryResultCachedPhoto,
    InlineQueryResultCachedVideo,
    InlineQueryResultsButton,
    InputMediaAnimation,
    InputMediaDocument,
    InputMediaPhoto,
    InputMediaVideo,
    InputTextMessageContent,
)

from app.bot import messages
from app.bot.context import AppContext, InlineTarget
from app.bot.keyboards import inline_carousel_keyboard, inline_wait_keyboard
from app.bot.messages import original_link_line
from app.core.contracts import DeliveryMode, Platform
from app.core.errors import BotError, ErrorCode
from app.core.job_queue import SubmitStatus
from app.core.url_validator import find_urls, validate_url
from app.logging_setup import log_event
from app.media.delivery_plan import SendAs
from app.storage.db import CachedMediaItem

log = logging.getLogger(__name__)
INLINE_GRAB_PREFIX = "grab:"
INLINE_CAPTION_LIMIT = 1024
_PLATFORM_LABELS = {Platform.INSTAGRAM: "Instagram", Platform.TIKTOK: "TikTok", Platform.X: "X"}


def _short_hash(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def build_input_media(
    item: CachedMediaItem, caption: str | None
) -> InputMediaPhoto | InputMediaVideo | InputMediaAnimation | InputMediaDocument:
    """Build an `InputMedia*` object backed by an existing Telegram `file_id`."""
    text = caption[:INLINE_CAPTION_LIMIT] if caption else None
    if item.send_as == SendAs.VIDEO.value:
        return InputMediaVideo(
            media=item.file_id,
            caption=text,
            width=item.width,
            height=item.height,
            duration=round(item.duration_seconds) if item.duration_seconds else None,
            supports_streaming=True,
        )
    if item.send_as == SendAs.ANIMATION.value:
        return InputMediaAnimation(
            media=item.file_id,
            caption=text,
            width=item.width,
            height=item.height,
            duration=round(item.duration_seconds) if item.duration_seconds else None,
        )
    if item.send_as == SendAs.PHOTO.value:
        return InputMediaPhoto(media=item.file_id, caption=text)
    return InputMediaDocument(media=item.file_id, caption=text)


def _cached_inline_result(
    item: CachedMediaItem,
    *,
    total: int,
    url: str,
    platform: Platform,
    post_id: str,
) -> (
    InlineQueryResultCachedVideo
    | InlineQueryResultCachedMpeg4Gif
    | InlineQueryResultCachedPhoto
    | InlineQueryResultCachedDocument
):
    rid = f"cache:{_short_hash(url)}"
    caption = (f"1 / {total}\n{original_link_line(url)}" if total > 1 else original_link_line(url))[
        :INLINE_CAPTION_LIMIT
    ]
    kb = inline_carousel_keyboard(platform, DeliveryMode.MEDIA, post_id, 0, total)
    title = f"{_PLATFORM_LABELS[platform]} media"
    if item.send_as == SendAs.VIDEO.value:
        return InlineQueryResultCachedVideo(
            id=rid, video_file_id=item.file_id, title=title, caption=caption, reply_markup=kb
        )
    if item.send_as == SendAs.ANIMATION.value:
        return InlineQueryResultCachedMpeg4Gif(
            id=rid, mpeg4_file_id=item.file_id, title=title, caption=caption, reply_markup=kb
        )
    if item.send_as == SendAs.PHOTO.value:
        return InlineQueryResultCachedPhoto(id=rid, photo_file_id=item.file_id, caption=caption, reply_markup=kb)
    return InlineQueryResultCachedDocument(
        id=rid, document_file_id=item.file_id, title=title, caption=caption, reply_markup=kb
    )


async def _edit_inline_text(bot: Bot, inline_message_id: str, text: str) -> None:
    try:
        await bot.edit_message_text(text, inline_message_id=inline_message_id, reply_markup=None)
    except TelegramAPIError as exc:
        log_event(log, logging.DEBUG, "inline status edit failed", error_type=type(exc).__name__)


async def _answer_inline(iq: InlineQuery, results: list, *, button: InlineQueryResultsButton | None = None) -> None:
    try:
        await iq.answer(results, cache_time=0, is_personal=True, button=button)
    except TelegramBadRequest as exc:
        log_event(log, logging.DEBUG, "inline query answer failed", error_type=type(exc).__name__)


async def on_inline_query(iq: InlineQuery, ctx: AppContext, owner_id: int, lang: str | None = None) -> None:
    query = (iq.query or "").strip()
    if not query:
        await _answer_inline(iq, [], button=InlineQueryResultsButton(text="Open Grabbit", start_parameter="inline"))
        return
    urls = find_urls(query)
    if not urls:
        await _answer_inline(iq, [])
        return
    try:
        validated = validate_url(urls[0], extra_hosts=ctx.extra_hosts)
    except BotError:
        await _answer_inline(iq, [])
        return

    if validated.post_id and validated.post_hint != "story" and ctx.settings.media_cache_ttl_seconds > 0:
        cached = await ctx.db.get_media_cache(validated.platform, validated.post_id, DeliveryMode.MEDIA)
        if cached is not None and cached.items:
            items = sorted(cached.items, key=lambda i: i.position)
            try:
                await iq.answer(
                    [
                        _cached_inline_result(
                            items[0],
                            total=len(items),
                            url=validated.original_url,
                            platform=validated.platform,
                            post_id=validated.post_id,
                        )
                    ],
                    cache_time=0,
                    is_personal=True,
                )
                return
            except TelegramBadRequest as exc:
                low = exc.message.lower()
                log_event(log, logging.DEBUG, "cached inline query answer failed", error_type=type(exc).__name__)
                if "query is too old" in low or "query_id_invalid" in low:
                    return
                await ctx.db.delete_media_cache(validated.platform, validated.post_id, DeliveryMode.MEDIA)

    if ctx.settings.inline_cache_chat_id is None:
        await _answer_inline(
            iq,
            [
                InlineQueryResultArticle(
                    id=f"uncfg:{_short_hash(validated.original_url)}",
                    title="Open Grabbit DM to download this link",
                    description=validated.original_url[:120],
                    input_message_content=InputTextMessageContent(
                        message_text="This link isn't cached yet. Send it to Grabbit in a private chat to grab it."
                    ),
                )
            ],
        )
        return

    await _answer_inline(
        iq,
        [
            InlineQueryResultArticle(
                id=f"{INLINE_GRAB_PREFIX}{_short_hash(validated.original_url)}",
                title=f"Grab {_PLATFORM_LABELS[validated.platform]} media",
                description=validated.original_url[:120],
                input_message_content=InputTextMessageContent(message_text="Grabbing media..."),
                reply_markup=inline_wait_keyboard(),
            )
        ],
    )


async def on_chosen_inline_result(
    cir: ChosenInlineResult,
    bot: Bot,
    ctx: AppContext,
    owner_id: int,
    is_admin: bool = False,
    lang: str | None = None,
) -> None:
    if not (cir.result_id or "").startswith(INLINE_GRAB_PREFIX):
        return
    inline_msg_id = cir.inline_message_id
    if not inline_msg_id:
        log_event(log, logging.DEBUG, "inline_message_id missing; enable /setinlinefeedback 100% in BotFather")
        return
    staging_chat_id = ctx.settings.inline_cache_chat_id
    if staging_chat_id is None:
        await _edit_inline_text(
            bot, inline_msg_id, "Inline downloads aren't configured yet. Send this link to Grabbit in DM."
        )
        return
    urls = find_urls(cir.query or "")
    if not urls:
        await _edit_inline_text(bot, inline_msg_id, messages.error_text(BotError(ErrorCode.INVALID_URL)))
        return
    try:
        validated = validate_url(urls[0], extra_hosts=ctx.extra_hosts)
    except BotError as err:
        await _edit_inline_text(bot, inline_msg_id, messages.error_text(err))
        return
    if not is_admin:
        allowed, retry_after = ctx.rate_limiter.check(owner_id)
        if not allowed:
            await _edit_inline_text(bot, inline_msg_id, messages.rate_limited_text(retry_after))
            return

    target = InlineTarget(
        inline_message_id=inline_msg_id,
        post_id=validated.post_id,
        is_story=validated.post_hint == "story",
    )
    result = await ctx.enqueue(
        owner_id=owner_id,
        chat_id=staging_chat_id,
        origin_message_id=0,
        validated=validated,
        mode=DeliveryMode.MEDIA,
        request_key=f"inline:{inline_msg_id}",
        inline_photos=True,
        inline_target=target,
    )
    if result.status is SubmitStatus.USER_BUSY:
        await _edit_inline_text(bot, inline_msg_id, messages.tr(lang, "already_running", messages.ALREADY_RUNNING))
    elif result.status is SubmitStatus.QUEUE_FULL:
        await _edit_inline_text(bot, inline_msg_id, messages.tr(lang, "queue_full", messages.QUEUE_FULL))
    elif result.status is SubmitStatus.ACCEPTED and result.handle is not None:
        log_event(
            log,
            logging.INFO,
            "inline job accepted",
            job_id=result.handle.job.id,
            platform=validated.platform.value,
        )


def create_router() -> Router:
    r = Router(name="inline")
    r.inline_query.register(on_inline_query)
    r.chosen_inline_result.register(on_chosen_inline_result, F.result_id.startswith(INLINE_GRAB_PREFIX))
    return r
