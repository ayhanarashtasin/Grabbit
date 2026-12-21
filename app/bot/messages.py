"""All user-facing text. Plain text only (no parse_mode), so untrusted strings can never inject
markup. The error wording follows PRD section 9."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from app.bot.i18n import DEFAULT_LANG, t
from app.core.contracts import JobRecord, JobState, Platform
from app.core.errors import BotError, ErrorCode
from app.core.job_queue import MAX_BATCH_LINKS, BatchPosition

FETCHING = "🐇 Grabbing your media..."
FETCHING_AUDIO = "🎧 Grabbing the audio..."
FETCHING_CAPTION = "📝 Grabbing the caption..."
LINK_QUEUED = "📋 Added to my queue."
BURST_QUEUED = "You're sending links fast — I've queued them and will send the rest over the next few minutes."
SENDING = "📤 Bringing it back to you..."
AUDIO_USAGE = "Send /audio followed by one TikTok, Instagram, or X video link."

START_TEXT = (
    "Ready when you are 🐇💨\n\n"
    "Just send or forward me a link from Instagram, TikTok or X (Twitter), and I'll grab the media for you.\n\n"
    f"Got a few things to save? Send me up to {MAX_BATCH_LINKS} links at once, one per line, "
    "and I'll take care of the rest.\n\n"
    "Quick Shortcuts:\n"
    "/help See everything I can do\n"
    "/settings Customise how I deliver your media\n"
    "/language Choose your language\n\n"
    "Let's get grabbing!"
)

HELP_TEXT = (
    "Need a hand? Here's everything you need to know about me 🐰\n\n"
    "🔗 How it works\n"
    f"Send or forward me a link, or paste up to {MAX_BATCH_LINKS} links in one message, one per line. "
    "I'll work through them and send each result as soon as it's ready, along with its original link.\n\n"
    "📦 What I can grab\n"
    "• Instagram: Photos, Reels, carousels and individual public Stories.\n"
    "• TikTok: Videos and photo posts.\n"
    "• X (Twitter): Photos, videos and caption screenshots.\n\n"
    "For Instagram Stories, send me a link to the specific Story. "
    "I can't fetch expired Stories, Highlights, entire profiles or hashtags.\n\n"
    "⚙️ Customize how your media is delivered\n"
    "Head to /settings to customise how I deliver your media.\n"
    "• Playable media: Watch videos and view photos directly in Telegram. Telegram may compress or resize photos.\n"
    "• Original files: Receive unmodified photos and videos at their source quality.\n"
    "• Audio only: Extract MP3 audio from videos.\n"
    "• Size limit: Set a maximum video file size. Otherwise, I won't compress videos to meet a size limit.\n"
    "For X posts, tap Download Caption to grab a screenshot of the original post text and username.\n\n"
    "⌨️ Commands\n"
    "/settings Customise media delivery and layout.\n"
    "/audio Followed by a video link to grab its audio.\n"
    "/maxcap View your current video size limit.\n"
    "/maxcap 5MB Set a 5 MB limit per video.\n"
    "/maxcap off Remove the size limit.\n"
    "/enable ig Show the Original files button for Instagram.\n"
    "/disable ig Hide the button.\n"
    "You can also use tiktok or x instead of ig.\n"
    "/language Choose from 30 languages.\n"
    "/cancel Stop the current download and its remaining batch.\n"
    "/help Find your way back here.\n\n"
    "❓ Common issues and what it means\n"
    "• Private or restricted: I can only fetch publicly accessible posts.\n"
    "• Unavailable or expired: The post may have been deleted or the Story may have expired.\n"
    "• Platform limiting requests: Give me a little time and try again later.\n"
    "Please only download content you're permitted to save. I cannot bypass private or restricted posts.\n\n"
    "Happy grabbing!"
)

UNSUPPORTED_MESSAGE_TYPE = "Please send a TikTok, Instagram, or X post link as text."
ALREADY_RUNNING = "A download is already in progress. Send /cancel to stop it, or wait until it finishes."
QUEUE_FULL = "🐾 I'm a little busy right now. Please try again shortly."
BATCH_TOO_LARGE = f"📋 I can handle up to {MAX_BATCH_LINKS} links per message."
NOTHING_TO_CANCEL = "✨ All caught up!"
CANCELLED_QUEUED = "Cancelled. Nothing was downloaded."
ACTION_EXPIRED = "This action has expired. Please send the link again."
ACTION_NOT_ALLOWED = "This action isn't available."
ORIGINAL_BUTTON_USAGE = (
    "Choose a platform: /enable ig, /enable tiktok, or /enable x. Use /disable with the same platform to turn it off."
)
NOT_RETRYABLE = "This request can't be retried automatically. Please send the link again."
INTERNAL_ERROR = "⚠️ Something went wrong on my end. Please try again."
RETRY_BUTTON = "Retry"
ORIGINAL_BUTTON = "Original files"
CAPTION_BUTTON = "Download Caption"
SOUNDTRACK_BUTTON = "Download Soundtrack"
SETTINGS_SAVED = "Saved."
SETTINGS_TEXT = "Link settings\n\nChoose a category to change your settings for new links."
SETTINGS_SECTION_TEXT = {
    "video": (
        "Video delivery\n\n"
        "Playable media: Prepare videos to play in the chat.\n"
        "Original files: Keep source video quality unless you set a size cap."
    ),
    "photo": (
        "Photo delivery\n\n"
        "Inline photos: Show photos directly in the chat.\n"
        "Original photo files: Send photos as unmodified files."
    ),
    "view": (
        "TikTok & Instagram view\n\n"
        "Simple: Show the media and source link.\n"
        "Detailed: Also show the original caption and available engagement counts."
    ),
}


def tr(lang: str | None, key: str, default: str) -> str:
    """Use the exact English constant unless a non-English language is selected."""
    return default if lang in (None, DEFAULT_LANG) else t(lang, key)


def start_text(lang: str | None = None) -> str:
    return tr(lang, "start", START_TEXT)


def settings_text(lang: str | None = None) -> str:
    return tr(lang, "settings_text", SETTINGS_TEXT)


def choose_language_text(lang: str | None = None) -> str:
    return t(lang, "choose_language")


_STATUS_KEYS = {
    FETCHING: "fetching",
    FETCHING_AUDIO: "fetching_audio",
    FETCHING_CAPTION: "fetching_caption",
    LINK_QUEUED: "link_queued",
    SENDING: "sending",
}


def localize_status(text: str, lang: str | None) -> str:
    if lang in (None, DEFAULT_LANG):
        return text
    key = _STATUS_KEYS.get(text)
    if key is not None:
        return t(lang, key)
    if ": " in text and text.startswith("Processing "):
        prefix, sep, tail = text.partition(": ")
        tail_key = _STATUS_KEYS.get(tail)
        if tail_key is not None:
            return f"{prefix}{sep}{t(lang, tail_key)}"
    return text


def fetching_text(job: JobRecord, *, lang: str | None = None) -> str:
    if job.caption_only:
        return tr(lang, "fetching_caption", FETCHING_CAPTION)
    return tr(lang, "fetching_audio", FETCHING_AUDIO) if job.audio_only else tr(lang, "fetching", FETCHING)


def batch_receipt(*, queued: int, total: int, skipped: Sequence[tuple[int, BotError]]) -> str:
    if queued:
        count = f"{queued} of {total}" if skipped else str(queued)
        text = f"Queued {count} links. I'll send the results in order."
    else:
        text = "No supported links to queue."
    return "\n".join([text, *(f"Skipped link {number}: {error_text(error)}" for number, error in skipped)])


def batch_cancelled(*, queued: int) -> str:
    return f"Batch stopped. Removed {queued} queued link{'s' if queued != 1 else ''}."


_PLATFORM_NAMES = {Platform.INSTAGRAM: "Instagram", Platform.TIKTOK: "TikTok", Platform.X: "X"}


def original_button_text(platform: Platform, enabled: bool) -> str:
    return f"Original files button for {_PLATFORM_NAMES[platform]}: {'enabled' if enabled else 'disabled'}."


def original_button_disabled(platform: Platform) -> str:
    target = "ig" if platform is Platform.INSTAGRAM else platform.value
    return f"The Original files button for {_PLATFORM_NAMES[platform]} is off. Send /enable {target} to turn it on."


def _mb(max_bytes: int) -> str:
    return f"{max_bytes / 1_000_000:.6f}".rstrip("0").rstrip(".")


def video_cap_text(max_bytes: int | None) -> str:
    if max_bytes is None:
        return "Video size cap is off. Send /maxcap 5MB to set it."
    return f"Video size cap: {_mb(max_bytes)} MB ({max_bytes:,} bytes) per video. Send /maxcap off to disable it."


def video_cap_usage(max_bytes: int) -> str:
    return f"Send a positive limit up to {_mb(max_bytes)} MB, e.g. /maxcap 5MB, or /maxcap off."


def original_link_line(url: str) -> str:
    return f"Original link: {url}"


# --------------------------------------------------------------------------------------
# Errors (PRD section 9)
# --------------------------------------------------------------------------------------
_REASON_TEXT = {
    ("INVALID_URL", "multiple_urls"): "Please send one link at a time.",
    ("INVALID_URL", "host_not_allowed"): "🐰 I can't grab from that platform just yet.",
    ("ACCESS_RESTRICTED", "http_unauthorized"): (
        "The platform denied the bot access to this media (HTTP 401). The post may still be visible in your browser."
    ),
    ("ACCESS_RESTRICTED", "tiktok_post_unavailable"): "TikTok did not make this post available to the bot.",
    ("UNSUPPORTED_POST", "story_id_required"): (
        "Story links must point to one specific Story. Open the Story, copy its link and send that."
    ),
    ("UNSUPPORTED_POST", "highlights_unsupported"): (
        "Highlights are not supported. Please send a link to an individual Story."
    ),
    ("UNSUPPORTED_POST", "unresolved"): (
        "I couldn't resolve that short link to one specific post. Please send the direct link to the post."
    ),
    ("UNSUPPORTED_POST", "no_media"): "🔍 I couldn't find any media in that post.",
    ("UNSUPPORTED_POST", "audio_requires_video"): "Send /audio with a link to a post containing a single video.",
    ("UNSUPPORTED_POST", "no_audio_stream"): "🎧 I couldn't find any audio in that video.",
    ("MEDIA_INVALID", "audio_conversion_failed"): "I couldn't extract a complete MP3 from this video.",
    ("FILE_TOO_LARGE", "audio_too_large"): "The MP3 exceeds the Telegram upload limit.",
    ("NOT_FOUND_OR_EXPIRED", "story_expired"): "⏳ Looks like that Story has expired.",
    ("NOT_FOUND_OR_EXPIRED", "caption_unavailable"): "I couldn't retrieve a caption image for this X post.",
    ("NOT_FOUND_OR_EXPIRED", "soundtrack_unavailable"): "No soundtrack is available for this post.",
    ("AUTH_REQUIRED", "story"): (
        "This public Story requires an authorized Instagram session. The bot owner needs to configure it."
    ),
    ("AUTH_REQUIRED", "reel_login"): (
        "Instagram requires a sign-in for this Reel. Signed-in access isn't available here."
    ),
}

_CODE_TEXT = {
    ErrorCode.INVALID_URL: "🔗 Hmm, that link doesn't look quite right.",
    ErrorCode.UNSUPPORTED_POST: "🔗 Send me a link to a specific post or video.",
    ErrorCode.NOT_FOUND_OR_EXPIRED: "🔍 I couldn't find that post. It may have been removed.",
    ErrorCode.ACCESS_RESTRICTED: "🔒 I can only grab publicly accessible posts.",
    ErrorCode.AUTH_REQUIRED: (
        "This public Story requires an authorized Instagram session. The bot owner needs to configure it."
    ),
    ErrorCode.RATE_LIMITED: "⏳ The platform is slowing me down. Try again in a little while.",
    ErrorCode.EXTRACTOR_CHANGED: "🐰 Oops, I couldn't grab that one. Give it another try.",
    ErrorCode.DOWNLOAD_TIMEOUT: "Fetching took too long and was stopped. Please try again later.",
    ErrorCode.LIMIT_EXCEEDED: "This post is larger than the configured limits (items or size). Nothing was sent.",
    ErrorCode.FILE_TOO_LARGE: "📦 This one's a little too big for Telegram.",
    ErrorCode.VIDEO_CAP_EXCEEDED: "I couldn't fit this video under your /maxcap limit. Raise it or use /maxcap off.",
    ErrorCode.MEDIA_INVALID: "The downloaded file was not valid media, so I did not send it.",
    ErrorCode.UPLOAD_FAILED: "Telegram rejected the upload. Please try again later.",
    ErrorCode.DELIVERY_UNKNOWN: "Sending was interrupted and I can't tell whether it arrived. I did not resend it.",
    ErrorCode.CANCELLED: "Cancelled.",
    ErrorCode.INTERRUPTED: "The bot restarted while this was running. Tap Retry to try again.",
    ErrorCode.UNAUTHORIZED: ACTION_NOT_ALLOWED,
    ErrorCode.INTERNAL_ERROR: INTERNAL_ERROR,
}


_LOCALIZED_CODES = {
    ErrorCode.INVALID_URL: "err_invalid_url",
    ErrorCode.UNSUPPORTED_POST: "err_unsupported_post",
    ErrorCode.NOT_FOUND_OR_EXPIRED: "err_not_found",
    ErrorCode.ACCESS_RESTRICTED: "err_access_restricted",
    ErrorCode.RATE_LIMITED: "err_rate_limited",
    ErrorCode.DOWNLOAD_TIMEOUT: "err_timeout",
    ErrorCode.FILE_TOO_LARGE: "err_too_large",
    ErrorCode.UPLOAD_FAILED: "err_upload_failed",
    ErrorCode.CANCELLED: "cancelled",
    ErrorCode.UNAUTHORIZED: "action_not_allowed",
    ErrorCode.INTERNAL_ERROR: "internal_error",
}


def error_text(err: BotError, *, lang: str | None = None) -> str:
    """User-facing text for an error. Never includes `err.detail` (internal, may hold URLs)."""
    if lang not in (None, DEFAULT_LANG):
        code_key = _LOCALIZED_CODES.get(err.code)
        if code_key is not None:
            return t(lang, code_key)
    if err.reason:
        special = _REASON_TEXT.get((err.code.value, err.reason))
        if special:
            return special
    if err.code is ErrorCode.RATE_LIMITED and err.reason == "tiktok_cooldown" and err.retry_after:
        seconds = max(1, math.ceil(err.retry_after))
        wait = f"{math.ceil(seconds / 60)} min" if seconds >= 60 else f"{seconds} s"
        return f"TikTok is limiting requests. Please try this link again in about {wait}."
    if err.code is ErrorCode.RATE_LIMITED and err.retry_after and err.retry_after >= 60:
        minutes = int(err.retry_after // 60)
        return f"The platform is limiting requests. Please try again in about {minutes} min."
    return _CODE_TEXT.get(err.code, INTERNAL_ERROR)


# --------------------------------------------------------------------------------------
# Final outcome reports
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FinalReport:
    state: JobState
    original_url: str
    delivered: int = 0
    expected: int | None = None
    omitted_positions: Sequence[int] = ()
    failed_positions: Sequence[int] = ()
    unknown_positions: Sequence[int] = ()
    failure_codes: Sequence[ErrorCode] = ()
    error: BotError | None = None
    retry_offered: bool = False
    batch: BatchPosition | None = None


def _human_positions(positions: Sequence[int]) -> str:
    nums = sorted({p + 1 for p in positions})  # users count from 1
    if len(nums) == 1:
        return f"Item {nums[0]}"
    return "Items " + ", ".join(str(n) for n in nums)


def final_text(r: FinalReport, *, lang: str | None = None) -> str | None:
    """Text for the final status message, or None when the status message should just be removed."""
    link = original_link_line(r.original_url)
    s = r.state
    if s is JobState.COMPLETED:
        return None
    if s is JobState.UNVERIFIED:
        return (
            f"Delivered {r.delivered} item{'s' if r.delivered != 1 else ''}. "
            f"I could not verify whether the source contains additional media.\n{link}"
        )
    if s is JobState.PARTIAL:
        if r.expected is not None:
            head = f"Delivered {r.delivered} of {r.expected} items."
        else:
            head = f"Delivered {r.delivered} item{'s' if r.delivered != 1 else ''}."
        omitted = sorted(set(r.omitted_positions))
        failed = sorted(set(r.failed_positions) - set(omitted))
        if omitted:
            head += f" {_human_positions(omitted)} could not be retrieved."
        if failed:
            head += f" {_human_positions(failed)} could not be sent."
        if ErrorCode.FILE_TOO_LARGE in r.failure_codes:
            head += " Some files exceed the Telegram upload limit; no quality was reduced."
        if ErrorCode.VIDEO_CAP_EXCEEDED in r.failure_codes:
            head += " Some videos could not fit under your /maxcap limit."
        if not omitted and not failed:
            head += " I could not verify whether the source contains additional media."
        return f"{head}\n{link}"
    if s is JobState.DELIVERY_UNKNOWN:
        n = len(r.unknown_positions)
        confirmed = f" {r.delivered} item{'s' if r.delivered != 1 else ''} arrived for certain." if r.delivered else ""
        return (
            f"Sending was interrupted and I can't tell whether {n} item{'s' if n != 1 else ''} arrived. "
            f"I did not resend them.{confirmed} Check this chat, then tap Retry if something is missing.\n{link}"
        )
    if s is JobState.CANCELLED:
        if lang not in (None, DEFAULT_LANG) and not r.delivered:
            return t(lang, "cancelled")
        tail = f" {r.delivered} item{'s' if r.delivered != 1 else ''} had already been sent." if r.delivered else ""
        return f"Cancelled.{tail}"
    if s is JobState.INTERRUPTED:
        tail = f" {r.delivered} item{'s' if r.delivered != 1 else ''} had already been sent." if r.delivered else ""
        return f"The bot restarted while this was running.{tail} Tap Retry to try again.\n{link}"
    # FAILED
    text = error_text(r.error, lang=lang) if r.error else tr(lang, "internal_error", INTERNAL_ERROR)
    if r.delivered:
        text += f" {r.delivered} item{'s' if r.delivered != 1 else ''} had already been sent."
    return text


# --------------------------------------------------------------------------------------
# Rate limiting & admin status (plain text only)
# --------------------------------------------------------------------------------------
def burst_queued_text(*, lang: str | None = None) -> str:
    return tr(lang, "burst_queued", BURST_QUEUED)


def daily_limit_text(limit: int, *, lang: str | None = None) -> str:
    template = tr(lang, "daily_limit", "You've reached today's limit ({limit} links). Please try again tomorrow.")
    return template.format(limit=limit)


def rate_limited_text(retry_after: int) -> str:
    if retry_after >= 60:
        minutes = max(1, math.ceil(retry_after / 60))
        return f"You are sending links too fast. Please wait about {minutes} min and try again."
    return f"You are sending links too fast. Please wait {max(1, retry_after)} s and try again."


def format_size(size_bytes: int | None) -> str:
    if size_bytes is None or size_bytes < 0:
        return "unknown"
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size_bytes} B"


def stats_text(stats: object, *, running: int, waiting: int, free_bytes: int | None = None) -> str:
    total_users = getattr(stats, "total_users", 0)
    dau_24h = getattr(stats, "dau_24h", 0)
    mau_30d = getattr(stats, "mau_30d", 0)
    banned_users = getattr(stats, "banned_users", 0)
    jobs_24h = getattr(stats, "jobs_24h", 0)
    completed_24h = getattr(stats, "completed_24h", 0)
    failed_24h = getattr(stats, "failed_24h", 0)
    cached_posts = getattr(stats, "cached_posts", 0)
    lines = [
        "Bot stats",
        f"- Users: {total_users:,} total | {dau_24h:,} DAU (24h) | {mau_30d:,} MAU (30d) | {banned_users:,} banned",
        f"- Jobs (24h): {jobs_24h:,} total | {completed_24h:,} completed | {failed_24h:,} failed",
        f"- Queue: {running} running | {waiting} waiting",
        f"- Cached posts: {cached_posts:,}",
    ]
    if free_bytes is not None:
        lines.append(f"- Disk free: {format_size(free_bytes)}")
    return "\n".join(lines)


def ban_text(user_id: int, banned: bool) -> str:
    return f"User {user_id} has been {'banned' if banned else 'unbanned'}."
