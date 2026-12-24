"""Message handlers (T02.3): bot commands, admin commands, and the URL handler.

Handlers never touch the network and never download anything: they validate, reserve a queue
slot and acknowledge. All real work happens in the job runner, so incoming updates are never
blocked by a slow platform.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import Any

from aiogram import F, Router
from aiogram.dispatcher.flags import get_flag
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import Message

from app.bot import messages
from app.bot.callbacks import trigger_follow_up
from app.bot.context import AppContext
from app.bot.keyboards import ORIG_CMD_PREFIX, language_keyboard, parse_job_callback, settings_keyboard
from app.bot.messages import FinalReport
from app.core.contracts import DeliveryMode, JobState, Platform
from app.core.errors import BotError, ErrorCode
from app.core.job_queue import MAX_BATCH_LINKS, CancelKind, SubmitStatus
from app.core.url_validator import ValidatedUrl, find_urls, validate_url
from app.logging_setup import log_event

log = logging.getLogger(__name__)
_CAP_MB = re.compile(r"([0-9]{1,4}(?:\.[0-9]{1,6})?)(?:\s*mb)?")


def _is_group(message: Message) -> bool:
    return message.chat.type in {"group", "supergroup", "channel"}


def _message_urls(message: Message) -> list[str]:
    text = message.text or message.caption or ""
    entities = message.entities or message.caption_entities or []
    return find_urls(text, text_links=((e.offset, e.url) for e in entities if e.type == "text_link" and e.url))


async def _track_activity(
    handler: Callable[[Message, dict[str, Any]], Awaitable[Any]],
    message: Message,
    data: dict[str, Any],
) -> Any:
    activity = get_flag(data, "activity")
    if activity is None or message.sender_chat is not None or message.message_id <= 0:
        return await handler(message, data)

    ctx: AppContext = data["ctx"]
    counts: Counter[str] = Counter()
    if activity == "start":
        counts["start"] = 1
    else:
        urls = _message_urls(message)
        if activity != "audio" or len(urls) == 1:
            for url in urls:
                try:
                    counts[validate_url(url, extra_hosts=ctx.extra_hosts).platform.value] += 1
                except BotError:
                    continue
    if counts:
        try:
            async with asyncio.timeout(1.0):
                await ctx.db.record_activity(
                    chat_id=message.chat.id,
                    message_id=message.message_id,
                    user_id=data["owner_id"],
                    occurred_at=message.date,
                    counts=counts,
                )
        except Exception as exc:
            log_event(log, logging.WARNING, "activity tracking failed", error_type=type(exc).__name__)
    return await handler(message, data)


async def cmd_start(message: Message, lang: str | None = None) -> None:
    if lang is None and not _is_group(message):
        await message.answer(
            messages.choose_language_text(None), reply_markup=language_keyboard(source="start", back=False)
        )
        return
    await message.answer(messages.start_text(lang))


async def cmd_language(message: Message, lang: str | None = None) -> None:
    await message.answer(
        messages.choose_language_text(lang), reply_markup=language_keyboard(source="pick", back=False, lang=lang)
    )


async def cmd_help(message: Message) -> None:
    await message.answer(messages.HELP_TEXT)


async def cmd_settings(message: Message, ctx: AppContext, owner_id: int, lang: str | None = None) -> None:
    mode = await ctx.db.get_delivery_mode(owner_id, ctx.settings.default_delivery_mode)
    inline_photos = await ctx.db.inline_photos_enabled(owner_id)
    view = await ctx.db.get_post_view(owner_id)
    await message.answer(
        messages.settings_text(lang), reply_markup=settings_keyboard(mode, inline_photos, view, lang=lang)
    )


async def cmd_original_button(message: Message, command: CommandObject, ctx: AppContext, owner_id: int) -> None:
    name = (command.args or "x").strip().lower()
    try:
        platform = Platform.INSTAGRAM if name == "ig" else Platform(name)
    except ValueError:
        await message.answer(messages.ORIGINAL_BUTTON_USAGE)
        return
    enabled = command.command.lower() == "enable"
    await ctx.db.set_original_button_enabled(owner_id, platform, enabled)
    await message.answer(messages.original_button_text(platform, enabled))


async def cmd_maxcap(message: Message, command: CommandObject, ctx: AppContext, owner_id: int) -> None:
    arg = (command.args or "").strip().lower()
    if not arg:
        await message.answer(messages.video_cap_text(await ctx.db.get_video_cap(owner_id)))
        return
    max_bytes = None
    if arg != "off":
        match = _CAP_MB.fullmatch(arg)
        max_bytes = int(Decimal(match[1]) * 1_000_000) if match else 0
        if not 0 < max_bytes <= ctx.settings.file_cap_bytes:
            await message.answer(messages.video_cap_usage(ctx.settings.file_cap_bytes))
            return
    await ctx.db.set_video_cap(owner_id, max_bytes)
    await message.answer(messages.video_cap_text(max_bytes))


async def cmd_audio(
    message: Message, ctx: AppContext, owner_id: int, is_admin: bool = False, lang: str | None = None
) -> None:
    urls = _message_urls(message)
    if len(urls) != 1:
        await message.answer(messages.tr(lang, "audio_usage", messages.AUDIO_USAGE))
        return
    validated = validate_url(urls[0], extra_hosts=ctx.extra_hosts)
    in_burst = False
    if not is_admin:
        allowed, in_burst, retry_after = ctx.rate_limiter.check_or_defer(owner_id)
        if not allowed:
            if ctx.rate_limiter.should_notify(owner_id, f"daily:{message.chat.id}"):
                await message.reply(messages.daily_limit_text(ctx.rate_limiter.per_day, lang=lang))
            log_event(log, logging.INFO, "user daily limit reached", user_id=owner_id, retry_after=retry_after)
            return
    await _submit_link(
        message, ctx, owner_id, urls[0], audio_only=True, validated=validated, in_burst=in_burst, lang=lang
    )


async def cmd_cancel(message: Message, ctx: AppContext, owner_id: int, lang: str | None = None) -> None:
    result = await ctx.queue.cancel_for_owner(owner_id)
    if result.kind is CancelKind.NOTHING or result.handle is None:
        await message.answer(messages.tr(lang, "nothing_to_cancel", messages.NOTHING_TO_CANCEL))
    elif result.handle.batch is not None:
        if result.queued_cancelled:
            await message.answer(messages.batch_cancelled(queued=result.queued_cancelled))
    elif result.kind is CancelKind.QUEUED:
        job = await ctx.db.get_job(result.handle.job.id) or result.handle.job
        await ctx.notifier.finish(job, FinalReport(state=JobState.CANCELLED, original_url=job.original_url))
    # The runner updates the existing status when a running download finishes cancelling.


async def cmd_original(
    message: Message, ctx: AppContext, owner_id: int, is_admin: bool = False, lang: str | None = None
) -> None:
    raw = (message.text or "").strip().split(maxsplit=1)[0]
    job_id = parse_job_callback(raw.split("@", 1)[0], ORIG_CMD_PREFIX)
    outcome = await trigger_follow_up(
        ctx,
        job_id=job_id,
        user_id=owner_id,
        chat_id=message.chat.id,
        request_key=f"cmd:{message.message_id}",
        original=True,
        is_admin=is_admin,
        lang=lang,
    )
    if outcome.error_text is not None or outcome.result is None:
        await message.answer(outcome.error_text or messages.tr(lang, "action_expired", messages.ACTION_EXPIRED))
        return
    res = outcome.result
    if res.status is SubmitStatus.ACCEPTED and res.handle is not None:
        await ctx.notifier.ack(res.handle.job)
    elif res.status is SubmitStatus.DUPLICATE:
        log_event(log, logging.INFO, "duplicate telegram event ignored", message_id=message.message_id)
    elif res.status is SubmitStatus.USER_BUSY:
        await message.answer(messages.tr(lang, "already_running", messages.ALREADY_RUNNING))
    else:
        await message.answer(messages.tr(lang, "queue_full", messages.QUEUE_FULL))


# ------------------------------------------------------------------ admin commands
async def cmd_stats(message: Message, ctx: AppContext, is_admin: bool = False) -> None:
    if not is_admin:
        return
    stats = await ctx.db.get_stats()
    free = ctx.workspaces.free_bytes() if ctx.workspaces is not None else None
    await message.answer(
        messages.stats_text(
            stats,
            running=ctx.queue.running_count,
            waiting=ctx.queue.waiting_count,
            free_bytes=free,
        )
    )


async def cmd_ban(message: Message, command: CommandObject, ctx: AppContext, is_admin: bool = False) -> None:
    if not is_admin:
        return
    raw = (command.args or "").strip()
    try:
        target_id = int(raw)
        if target_id == 0 or abs(target_id) >= 2**63:
            raise ValueError
    except ValueError:
        await message.answer(f"Usage: /{command.command} <user_id>")
        return
    banned = command.command.lower() == "ban"
    if banned and target_id in set(ctx.settings.effective_admin_ids()):
        await message.answer("Cannot ban an admin user.")
        return
    await ctx.db.set_user_banned(target_id, banned)
    await message.answer(messages.ban_text(target_id, banned))


# ------------------------------------------------------------------ URL handling
async def on_text(
    message: Message, ctx: AppContext, owner_id: int, is_admin: bool = False, lang: str | None = None
) -> None:
    urls = _message_urls(message)
    is_group = _is_group(message)
    if not urls:
        if is_group:
            return
        raise BotError(ErrorCode.INVALID_URL, reason="no_url")
    validated_urls: list[ValidatedUrl] | None = None
    if is_group:
        # Silently ignore non-video chat links so groups never get error spam or rate-limit charges.
        validated_urls = []
        for url in urls:
            try:
                validated_urls.append(validate_url(url, extra_hosts=ctx.extra_hosts))
            except BotError:
                continue
        if not validated_urls:
            return
        urls = [v.original_url for v in validated_urls]
    if len(urls) > MAX_BATCH_LINKS:
        await message.reply(messages.BATCH_TOO_LARGE)
        return
    single: ValidatedUrl | None = None
    links: list[tuple[int, ValidatedUrl]] | None = None
    skipped: list[tuple[int, BotError]] = []
    if len(urls) == 1:
        single = validated_urls[0] if validated_urls else validate_url(urls[0], extra_hosts=ctx.extra_hosts)
        cost = 1
    else:
        if validated_urls is not None:
            links = list(enumerate(validated_urls, start=1))
        else:
            links = []
            for number, url in enumerate(urls, start=1):
                try:
                    links.append((number, validate_url(url, extra_hosts=ctx.extra_hosts)))
                except BotError as error:
                    skipped.append((number, error))
            if not links:
                await message.reply(messages.batch_receipt(queued=0, total=len(urls), skipped=skipped))
                return
        cost = len(links)
    in_burst = False
    if not is_admin:
        allowed, in_burst, retry_after = ctx.rate_limiter.check_or_defer(owner_id, cost=cost)
        if not allowed:
            if ctx.rate_limiter.should_notify(owner_id, f"daily:{message.chat.id}"):
                await message.reply(messages.daily_limit_text(ctx.rate_limiter.per_day, lang=lang))
            log_event(log, logging.INFO, "user daily limit reached", user_id=owner_id, retry_after=retry_after)
            return
    if links is not None:
        await _submit_batch(message, ctx, owner_id, urls, links=links, skipped=skipped, lang=lang)
        return
    await _submit_link(
        message,
        ctx,
        owner_id,
        urls[0],
        validated=single,
        in_burst=in_burst,
        lang=lang,
    )


async def _submit_link(
    message: Message,
    ctx: AppContext,
    owner_id: int,
    url: str,
    *,
    audio_only: bool = False,
    validated: ValidatedUrl | None = None,
    in_burst: bool = False,
    lang: str | None = None,
) -> None:
    validated = validated or validate_url(url, extra_hosts=ctx.extra_hosts)
    mode = (
        DeliveryMode.ORIGINAL
        if audio_only
        else await ctx.db.get_delivery_mode(owner_id, ctx.settings.default_delivery_mode)
    )
    result = await ctx.enqueue(
        owner_id=owner_id,
        chat_id=message.chat.id,
        origin_message_id=message.message_id,
        validated=validated,
        mode=mode,
        video_cap_bytes=None if audio_only else await ctx.db.get_video_cap(owner_id),
        inline_photos=False if audio_only else None,
        audio_only=audio_only,
    )
    if result.status is SubmitStatus.ACCEPTED and result.handle is not None:
        if result.waiting:
            if in_burst:
                if ctx.rate_limiter.should_notify(owner_id, f"burst:{message.chat.id}"):
                    await message.reply(messages.burst_queued_text(lang=lang))
            else:
                await ctx.notifier.status(result.handle.job, messages.LINK_QUEUED)
        else:
            await ctx.notifier.ack(result.handle.job)
        log_event(
            log,
            logging.INFO,
            "job accepted",
            job_id=result.handle.job.id,
            platform=validated.platform.value,
            mode=mode.value,
            audio_only=audio_only,
        )
    elif result.status is SubmitStatus.DUPLICATE:
        log_event(log, logging.INFO, "duplicate telegram event ignored", message_id=message.message_id)
    elif result.status is SubmitStatus.USER_BUSY:
        if ctx.rate_limiter.should_notify(owner_id, f"busy:{message.chat.id}"):
            await message.reply(messages.tr(lang, "already_running", messages.ALREADY_RUNNING))
    elif result.status is SubmitStatus.QUEUE_FULL:
        if ctx.rate_limiter.should_notify(owner_id, f"full:{message.chat.id}"):
            await message.reply(messages.tr(lang, "queue_full", messages.QUEUE_FULL))


async def _submit_batch(
    message: Message,
    ctx: AppContext,
    owner_id: int,
    urls: list[str],
    *,
    prevalidated: list[ValidatedUrl] | None = None,
    links: list[tuple[int, ValidatedUrl]] | None = None,
    skipped: list[tuple[int, BotError]] = (),
    lang: str | None = None,
) -> None:
    total = len(urls)
    if total > MAX_BATCH_LINKS:
        await message.reply(messages.BATCH_TOO_LARGE)
        return

    resolved_links: list[tuple[int, ValidatedUrl]] = []
    resolved_skipped: list[tuple[int, BotError]] = list(skipped)
    if links is not None:
        resolved_links = links
    elif prevalidated is not None:
        resolved_links = list(enumerate(prevalidated, start=1))
    else:
        for number, url in enumerate(urls, start=1):
            try:
                validated = validate_url(url, extra_hosts=ctx.extra_hosts)
            except BotError as error:
                resolved_skipped.append((number, error))
            else:
                resolved_links.append((number, validated))

    if not resolved_links:
        await message.reply(messages.batch_receipt(queued=0, total=total, skipped=resolved_skipped))
        return
    mode = await ctx.db.get_delivery_mode(owner_id, ctx.settings.default_delivery_mode)
    result = await ctx.enqueue_batch(
        owner_id=owner_id,
        chat_id=message.chat.id,
        origin_message_id=message.message_id,
        links=resolved_links,
        total=total,
        mode=mode,
        video_cap_bytes=await ctx.db.get_video_cap(owner_id),
    )
    if result.status is SubmitStatus.ACCEPTED:
        log_event(
            log,
            logging.INFO,
            "link batch accepted",
            queued=len(resolved_links),
            skipped=len(resolved_skipped),
            mode=mode.value,
        )
        await message.reply(messages.batch_receipt(queued=len(resolved_links), total=total, skipped=resolved_skipped))
    elif result.status is SubmitStatus.USER_BUSY:
        if ctx.rate_limiter.should_notify(owner_id, f"busy:{message.chat.id}"):
            await message.reply(messages.tr(lang, "already_running", messages.ALREADY_RUNNING))
    elif result.status is SubmitStatus.QUEUE_FULL:
        if ctx.rate_limiter.should_notify(owner_id, f"full:{message.chat.id}"):
            await message.reply(messages.tr(lang, "queue_full", messages.QUEUE_FULL))


async def on_other(message: Message, lang: str | None = None) -> None:
    """Photos, stickers, voice notes, ... : silent in groups, polite reminder in private chats."""
    if _is_group(message):
        return
    await message.answer(messages.tr(lang, "unsupported_type", messages.UNSUPPORTED_MESSAGE_TYPE))


def create_router() -> Router:
    """A fresh router per dispatcher (an aiogram Router can only be attached once)."""
    r = Router(name="user-messages")
    r.message.middleware(_track_activity)
    r.message.register(cmd_start, CommandStart(), flags={"activity": "start"})
    r.message.register(cmd_language, Command("language", "lang", ignore_case=True))
    r.message.register(cmd_help, Command("help"))
    r.message.register(cmd_settings, Command("settings"))
    r.message.register(cmd_audio, Command("audio", ignore_case=True), flags={"activity": "audio"})
    r.message.register(cmd_maxcap, Command("maxcap", ignore_case=True))
    r.message.register(cmd_original_button, Command("enable", "disable", ignore_case=True))
    r.message.register(cmd_cancel, Command("cancel"))
    r.message.register(cmd_stats, Command("stats"))
    r.message.register(cmd_ban, Command("ban", "unban", ignore_case=True))
    r.message.register(cmd_original, F.text.regexp(r"^/orig(?:_|@|$)"))
    r.message.register(on_text, F.text | F.caption, flags={"activity": "links"})
    r.message.register(on_other)  # catch-all: must stay last

    # Channel posts: silent on normal posts & non-supported links, auto-download supported links,
    # and support per-channel commands (/audio, /settings, /language, /maxcap, /enable, /disable, /cancel).
    r.channel_post.register(cmd_start, CommandStart())
    r.channel_post.register(cmd_language, Command("language", "lang", ignore_case=True))
    r.channel_post.register(cmd_help, Command("help"))
    r.channel_post.register(cmd_settings, Command("settings"))
    r.channel_post.register(cmd_audio, Command("audio", ignore_case=True))
    r.channel_post.register(cmd_maxcap, Command("maxcap", ignore_case=True))
    r.channel_post.register(cmd_original_button, Command("enable", "disable", ignore_case=True))
    r.channel_post.register(cmd_cancel, Command("cancel"))
    r.channel_post.register(cmd_original, F.text.regexp(r"^/orig(?:_|@|$)"))
    r.channel_post.register(on_text, F.text | F.caption)
    return r
