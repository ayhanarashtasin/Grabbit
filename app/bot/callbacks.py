"""Inline-button callbacks (T04.7, T05.9, FR-17): settings, 'Original files', 'Download Caption', and 'Retry'.

Callback payloads are untrusted. Each one is re-verified against the stored job: it must exist,
belong to the pressing user, live in the chat the button was pressed in, and be inside its TTL.
A duplicate delivery of the same callback is absorbed by the (chat, message, mode, callback-id)
unique key, so it can never start a second job or deliver anything twice.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import CallbackQuery, Message

from app.bot import messages
from app.bot.context import AppContext
from app.bot.i18n import LANGUAGE_LABELS, SUPPORTED_LANGS, t
from app.bot.inline import build_input_media
from app.bot.keyboards import (
    CAPTION_PREFIX,
    COLLAPSE_CAPTION_PREFIX,
    EXPAND_CAPTION_PREFIX,
    INLINE_NAV_PREFIX,
    INLINE_WAIT_DATA,
    LANG_PREFIX,
    ORIGINAL_PREFIX,
    RETRY_PREFIX,
    SETTINGS_PREFIX,
    SOUNDTRACK_PREFIX,
    caption_view_keyboard,
    inline_carousel_keyboard,
    language_keyboard,
    parse_inline_nav,
    parse_job_callback,
    settings_keyboard,
)
from app.core.contracts import DeliveryMode, JobRecord, JobState, Platform, PostView
from app.core.errors import BotError, ErrorCode
from app.core.job_queue import SubmitResult, SubmitStatus
from app.core.url_validator import validate_url
from app.logging_setup import log_event
from app.storage.db import Database, parse_iso, utcnow

log = logging.getLogger(__name__)

_ORIGINAL_ELIGIBLE = frozenset({JobState.COMPLETED, JobState.PARTIAL, JobState.UNVERIFIED})


async def authorize_job_callback(
    db: Database, job_id: str, *, user_id: int, chat_id: int, now: datetime | None = None
) -> JobRecord:
    """Load the job behind a callback and prove the presser may use it. Raises BotError."""
    job = await db.get_job(job_id)
    if job is None:
        raise BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, "unknown or purged job", reason="callback_expired")
    if job.owner_id != user_id or job.chat_id != chat_id:
        raise BotError(ErrorCode.UNAUTHORIZED, "callback owner/chat mismatch")
    if parse_iso(job.expires_at) <= (now or utcnow()):
        raise BotError(ErrorCode.NOT_FOUND_OR_EXPIRED, "job metadata expired", reason="callback_expired")
    return job


def retry_allowed(job: JobRecord) -> bool:
    """Only failures that the error contract marks retryable (plus restarts / unknown sends)."""
    if job.state in {JobState.INTERRUPTED, JobState.DELIVERY_UNKNOWN}:
        return True
    if job.state is JobState.FAILED and job.error_code:
        try:
            return BotError(ErrorCode(job.error_code)).owner_retryable
        except ValueError:
            return False
    return False


async def _answer(cq: CallbackQuery, text: str | None = None, *, alert: bool = False) -> None:
    try:
        await cq.answer(text, show_alert=alert)
    except Exception as exc:
        log_event(log, logging.DEBUG, "callback answer failed", error_type=type(exc).__name__)


async def _resolve_callback_owner(
    cq: CallbackQuery, owner_id: int, *, is_admin: bool = False, lang: str | None = None
) -> int | None:
    """Return the effective owner id for a callback; in channels, require a channel or bot admin."""
    msg = cq.message
    if msg is None or str(getattr(msg.chat, "type", "")) != "channel":
        return owner_id
    if not is_admin:
        allowed = False
        bot = getattr(cq, "bot", None) or getattr(msg, "bot", None)
        if bot is not None:
            try:
                member = await bot.get_chat_member(msg.chat.id, owner_id)
                allowed = getattr(member, "status", None) in {"creator", "administrator"}
            except Exception as exc:
                log_event(log, logging.DEBUG, "channel admin check failed", error_type=type(exc).__name__)
        if not allowed:
            await _answer(cq, messages.tr(lang, "action_not_allowed", messages.ACTION_NOT_ALLOWED), alert=True)
            return None
    return msg.chat.id


# --------------------------------------------------------------------------------------
async def on_settings(
    cq: CallbackQuery, ctx: AppContext, owner_id: int, is_admin: bool = False, lang: str | None = None
) -> None:
    target_owner = await _resolve_callback_owner(cq, owner_id, is_admin=is_admin, lang=lang)
    if target_owner is None:
        return
    owner_id = target_owner
    choice = (cq.data or "")[len(SETTINGS_PREFIX) :]
    if choice == "section:language":
        await _answer(cq)
        if cq.message is not None and hasattr(cq.message, "edit_text"):
            try:
                await cq.message.edit_text(
                    messages.choose_language_text(lang),
                    reply_markup=language_keyboard(source="set", back=True, lang=lang),
                )
            except Exception as exc:
                log_event(log, logging.DEBUG, "language menu not edited", error_type=type(exc).__name__)
        return
    section = None
    notice: str | None = messages.tr(lang, "saved", messages.SETTINGS_SAVED)
    if choice == "menu":
        notice = None
    elif choice.startswith("section:"):
        section = choice.removeprefix("section:")
        if section not in messages.SETTINGS_SECTION_TEXT:
            await _answer(cq, messages.tr(lang, "action_not_allowed", messages.ACTION_NOT_ALLOWED))
            return
        notice = None
    elif choice in {"photo:source", "photo:inline", "photo:both"}:
        # Old settings messages also turn on inline photos.
        await ctx.db.set_inline_photos_enabled(owner_id, choice != "photo:source")
    elif choice in {"view:simple", "view:detail"}:
        await ctx.db.set_post_view(owner_id, PostView(choice.removeprefix("view:")))
    else:
        try:
            mode = DeliveryMode(choice)
        except ValueError:
            await _answer(cq, messages.tr(lang, "action_not_allowed", messages.ACTION_NOT_ALLOWED))
            return
        await ctx.db.set_delivery_mode(owner_id, mode)
    mode = await ctx.db.get_delivery_mode(owner_id, ctx.settings.default_delivery_mode)
    inline_photos = await ctx.db.inline_photos_enabled(owner_id)
    view = await ctx.db.get_post_view(owner_id)
    await _answer(cq, notice)
    if cq.message is not None and hasattr(cq.message, "edit_text"):
        try:
            await cq.message.edit_text(
                messages.SETTINGS_SECTION_TEXT[section] if section is not None else messages.settings_text(lang),
                reply_markup=settings_keyboard(mode, inline_photos, view, section=section, lang=lang),
            )
        except Exception as exc:
            log_event(log, logging.DEBUG, "settings message not edited", error_type=type(exc).__name__)


async def on_language(
    cq: CallbackQuery, ctx: AppContext, owner_id: int, is_admin: bool = False, lang: str | None = None
) -> None:
    target_owner = await _resolve_callback_owner(cq, owner_id, is_admin=is_admin, lang=lang)
    if target_owner is None:
        return
    owner_id = target_owner
    payload = (cq.data or "")[len(LANG_PREFIX) :]
    code, sep, source = payload.partition(":")
    if not sep or code not in SUPPORTED_LANGS or source not in {"start", "set", "pick"}:
        await _answer(cq, messages.ACTION_NOT_ALLOWED)
        return
    await ctx.db.set_language(owner_id, code)
    await _answer(cq, t(code, "saved"))
    if cq.message is None or not hasattr(cq.message, "edit_text"):
        return
    try:
        if source == "start":
            await cq.message.edit_text(messages.start_text(code), reply_markup=None)
        elif source == "set":
            mode = await ctx.db.get_delivery_mode(owner_id, ctx.settings.default_delivery_mode)
            inline_photos = await ctx.db.inline_photos_enabled(owner_id)
            view = await ctx.db.get_post_view(owner_id)
            await cq.message.edit_text(
                messages.settings_text(code),
                reply_markup=settings_keyboard(mode, inline_photos, view, lang=code),
            )
        else:
            await cq.message.edit_text(f"✓ {LANGUAGE_LABELS[code]}\n{t(code, 'saved')}", reply_markup=None)
    except Exception as exc:
        log_event(log, logging.DEBUG, "language confirmation not edited", error_type=type(exc).__name__)


async def on_original(
    cq: CallbackQuery, ctx: AppContext, owner_id: int, is_admin: bool = False, lang: str | None = None
) -> None:
    await _follow_up(cq, ctx, owner_id, prefix=ORIGINAL_PREFIX, original=True, is_admin=is_admin, lang=lang)


async def on_retry(
    cq: CallbackQuery, ctx: AppContext, owner_id: int, is_admin: bool = False, lang: str | None = None
) -> None:
    await _follow_up(cq, ctx, owner_id, prefix=RETRY_PREFIX, original=False, is_admin=is_admin, lang=lang)


async def on_caption(
    cq: CallbackQuery, ctx: AppContext, owner_id: int, is_admin: bool = False, lang: str | None = None
) -> None:
    await _follow_up(
        cq, ctx, owner_id, prefix=CAPTION_PREFIX, original=False, caption=True, is_admin=is_admin, lang=lang
    )


async def on_soundtrack(
    cq: CallbackQuery, ctx: AppContext, owner_id: int, is_admin: bool = False, lang: str | None = None
) -> None:
    await _follow_up(
        cq, ctx, owner_id, prefix=SOUNDTRACK_PREFIX, original=False, soundtrack=True, is_admin=is_admin, lang=lang
    )


async def on_caption_view(
    cq: CallbackQuery, ctx: AppContext, owner_id: int, is_admin: bool = False, lang: str | None = None
) -> None:
    data = cq.data or ""
    expanded = data.startswith(EXPAND_CAPTION_PREFIX)
    job_id = parse_job_callback(data, EXPAND_CAPTION_PREFIX if expanded else COLLAPSE_CAPTION_PREFIX)
    if job_id is None or not isinstance(cq.message, Message):
        await _answer(cq, messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
        return
    target_owner = await _resolve_callback_owner(cq, owner_id, is_admin=is_admin, lang=lang)
    if target_owner is None:
        return
    try:
        job = await authorize_job_callback(ctx.db, job_id, user_id=target_owner, chat_id=cq.message.chat.id)
    except BotError as err:
        denied = err.code is ErrorCode.UNAUTHORIZED
        await _answer(
            cq,
            messages.tr(lang, "action_not_allowed", messages.ACTION_NOT_ALLOWED)
            if denied
            else messages.tr(lang, "action_expired", messages.ACTION_EXPIRED),
            alert=denied,
        )
        return
    saved = await ctx.db.get_caption_expansion(job.id, cq.message.message_id)
    if saved is None:
        await _answer(cq, messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
        return
    caption, original = saved
    keyboard = caption_view_keyboard(job, caption, original=original, expanded=expanded, lang=lang)
    text = caption.full if expanded else caption.preview
    try:
        if caption.on_media:
            await cq.message.edit_caption(caption=text, reply_markup=keyboard)
        else:
            await cq.message.edit_text(text, reply_markup=keyboard)
    except TelegramBadRequest as exc:
        if "message is not modified" not in exc.message.lower():
            await _answer(cq, messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
            return
    await _answer(cq)


async def on_inline_wait(cq: CallbackQuery) -> None:
    await _answer(cq, "Grabbing media, please wait...")


async def on_inline_nav(cq: CallbackQuery, bot: Bot, ctx: AppContext, lang: str | None = None) -> None:
    parsed = parse_inline_nav(cq.data)
    inline_msg_id = cq.inline_message_id
    if parsed is None or not inline_msg_id:
        await _answer(cq, messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
        return
    platform, mode, post_id, idx = parsed
    cached = await ctx.db.get_media_cache(platform, post_id, mode)
    if cached is None or not cached.items:
        await _answer(cq, messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
        return
    items = sorted(cached.items, key=lambda i: i.position)
    if idx >= len(items):
        await _answer(cq, messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
        return
    kb = inline_carousel_keyboard(platform, mode, post_id, idx, len(items))
    try:
        await bot.edit_message_media(
            inline_message_id=inline_msg_id,
            media=build_input_media(items[idx], f"{idx + 1} / {len(items)}"),
            reply_markup=kb,
        )
    except TelegramBadRequest as exc:
        if "message is not modified" not in exc.message.lower():
            await _answer(cq, messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
            return
    await _answer(cq)


async def on_unknown(cq: CallbackQuery, lang: str | None = None) -> None:
    await _answer(cq, messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))


@dataclass(frozen=True)
class FollowUpOutcome:
    result: SubmitResult | None = None
    error_text: str | None = None
    alert: bool = False


async def trigger_follow_up(
    ctx: AppContext,
    *,
    job_id: str | None,
    user_id: int,
    chat_id: int,
    request_key: str,
    original: bool,
    caption: bool = False,
    soundtrack: bool = False,
    is_admin: bool = False,
    lang: str | None = None,
) -> FollowUpOutcome:
    """Validate and enqueue an Original files, caption, soundtrack, or Retry request."""
    if job_id is None:
        return FollowUpOutcome(error_text=messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
    try:
        job = await authorize_job_callback(ctx.db, job_id, user_id=user_id, chat_id=chat_id)
    except BotError as err:
        text = (
            messages.tr(lang, "action_not_allowed", messages.ACTION_NOT_ALLOWED)
            if err.code is ErrorCode.UNAUTHORIZED
            else messages.tr(lang, "action_expired", messages.ACTION_EXPIRED)
        )
        return FollowUpOutcome(error_text=text, alert=err.code is ErrorCode.UNAUTHORIZED)

    if caption:
        if job.platform is not Platform.X or job.audio_only or job.caption_only or not job.delivered_count:
            return FollowUpOutcome(
                error_text=messages.tr(lang, "action_not_allowed", messages.ACTION_NOT_ALLOWED), alert=True
            )
    elif soundtrack:
        if (
            job.platform is not Platform.TIKTOK
            or job.delivery_mode is not DeliveryMode.MEDIA
            or job.audio_only
            or job.caption_only
            or job.delivered_count != 1
        ):
            return FollowUpOutcome(
                error_text=messages.tr(lang, "action_not_allowed", messages.ACTION_NOT_ALLOWED), alert=True
            )
    elif original:
        if job.state not in _ORIGINAL_ELIGIBLE:
            return FollowUpOutcome(error_text=messages.NOT_RETRYABLE, alert=True)
        if job.delivery_mode is not DeliveryMode.MEDIA or job.caption_only or job.audio_only:
            return FollowUpOutcome(
                error_text=messages.tr(lang, "action_not_allowed", messages.ACTION_NOT_ALLOWED), alert=True
            )
        if not await ctx.db.original_button_enabled(job.owner_id, job.platform):
            return FollowUpOutcome(error_text=messages.original_button_disabled(job.platform), alert=True)
    elif not retry_allowed(job):
        return FollowUpOutcome(error_text=messages.NOT_RETRYABLE, alert=True)
    try:
        validated = validate_url(job.original_url, extra_hosts=ctx.extra_hosts)  # never trust stored data blindly
    except BotError:
        return FollowUpOutcome(error_text=messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
    if caption and (validated.platform is not Platform.X or validated.post_id is None):
        return FollowUpOutcome(error_text=messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))

    if not is_admin:
        allowed, retry_after = ctx.rate_limiter.check(user_id)
        if not allowed:
            return FollowUpOutcome(error_text=messages.rate_limited_text(retry_after), alert=True)

    mode = DeliveryMode.MEDIA if soundtrack else (DeliveryMode.ORIGINAL if original else job.delivery_mode)
    result = await ctx.enqueue(
        owner_id=user_id,
        chat_id=job.chat_id,
        origin_message_id=job.origin_message_id,
        validated=validated,
        mode=mode,
        request_key=request_key,
        parent_job_id=job.id,
        video_cap_bytes=None if (caption or soundtrack) else job.video_cap_bytes,
        inline_photos=False if soundtrack else (job.inline_photos and not original),
        audio_only=soundtrack or job.audio_only,
        caption_only=caption or job.caption_only,
    )
    return FollowUpOutcome(result=result)


async def _follow_up(
    cq: CallbackQuery,
    ctx: AppContext,
    owner_id: int,
    *,
    prefix: str,
    original: bool,
    caption: bool = False,
    soundtrack: bool = False,
    is_admin: bool = False,
    lang: str | None = None,
) -> None:
    if cq.message is None:
        await _answer(cq, messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
        return
    target_owner = await _resolve_callback_owner(cq, owner_id, is_admin=is_admin, lang=lang)
    if target_owner is None:
        return
    outcome = await trigger_follow_up(
        ctx,
        job_id=parse_job_callback(cq.data, prefix),
        user_id=target_owner,
        chat_id=cq.message.chat.id,
        request_key=cq.id,  # fresh logical request id; a re-delivered callback becomes DUPLICATE
        original=original,
        caption=caption,
        soundtrack=soundtrack,
        is_admin=is_admin,
        lang=lang,
    )
    if outcome.error_text is not None or outcome.result is None:
        await _answer(
            cq, outcome.error_text or messages.tr(lang, "action_expired", messages.ACTION_EXPIRED), alert=outcome.alert
        )
        return
    result = outcome.result
    if result.status is SubmitStatus.ACCEPTED and result.handle is not None:
        if caption:
            await _answer(
                cq,
                "Caption queued."
                if result.waiting
                else messages.tr(lang, "fetching_caption", messages.FETCHING_CAPTION),
            )
        elif soundtrack:
            await _answer(cq, messages.tr(lang, "fetching_audio", messages.FETCHING_AUDIO))
            await ctx.notifier.ack(result.handle.job)
        else:
            await _answer(cq, "Fetching original files..." if original else "Retrying...")
            await ctx.notifier.ack(result.handle.job)
    elif result.status is SubmitStatus.DUPLICATE:
        await _answer(cq)
    elif result.status is SubmitStatus.USER_BUSY:
        await _answer(cq, messages.tr(lang, "already_running", messages.ALREADY_RUNNING), alert=True)
    else:
        await _answer(cq, messages.tr(lang, "queue_full", messages.QUEUE_FULL), alert=True)


def create_router() -> Router:
    r = Router(name="callbacks")
    r.callback_query.register(on_settings, F.data.startswith(SETTINGS_PREFIX))
    r.callback_query.register(on_language, F.data.startswith(LANG_PREFIX))
    r.callback_query.register(on_original, F.data.startswith(ORIGINAL_PREFIX))
    r.callback_query.register(on_retry, F.data.startswith(RETRY_PREFIX))
    r.callback_query.register(on_caption, F.data.startswith(CAPTION_PREFIX))
    r.callback_query.register(on_soundtrack, F.data.startswith(SOUNDTRACK_PREFIX))
    r.callback_query.register(on_caption_view, F.data.startswith((EXPAND_CAPTION_PREFIX, COLLAPSE_CAPTION_PREFIX)))
    r.callback_query.register(on_inline_wait, F.data == INLINE_WAIT_DATA)
    r.callback_query.register(on_inline_nav, F.data.startswith(INLINE_NAV_PREFIX))
    r.callback_query.register(on_unknown)  # catch-all: must stay last
    return r
