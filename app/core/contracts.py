"""Internal data contracts (architecture section 7).

These are plain pydantic models, not public APIs. They are also the wire format between the
trusted bot process and the isolated extractor worker, so everything here must stay JSON
serialisable and must never carry credentials or signed CDN URLs.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.errors import ErrorCode


class Platform(StrEnum):
    TIKTOK = "tiktok"
    INSTAGRAM = "instagram"
    X = "x"


class DeliveryMode(StrEnum):
    MEDIA = "media"
    ORIGINAL = "original"


class PostView(StrEnum):
    SIMPLE = "simple"
    DETAIL = "detail"


class PostType(StrEnum):
    PHOTO = "photo"
    VIDEO = "video"
    CAROUSEL = "carousel"
    STORY = "story"


class Access(StrEnum):
    PERMITTED_PUBLIC = "permitted_public"
    PERMITTED_OWNER = "permitted_owner"
    RESTRICTED = "restricted"
    UNKNOWN = "unknown"


class ItemKind(StrEnum):
    PHOTO = "photo"
    VIDEO = "video"


class Processing(StrEnum):
    UNCHANGED = "unchanged"
    MERGED = "merged"
    REMUXED = "remuxed"
    TRANSCODED = "transcoded"


class Completeness(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    UNVERIFIED = "unverified"
    FAILED = "failed"  # DeliveryOutcome only


class JobState(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PREPARING = "PREPARING"
    UPLOADING = "UPLOADING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    UNVERIFIED = "UNVERIFIED"
    DELIVERY_UNKNOWN = "DELIVERY_UNKNOWN"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    INTERRUPTED = "INTERRUPTED"


TERMINAL_STATES = frozenset(
    {
        JobState.COMPLETED,
        JobState.PARTIAL,
        JobState.UNVERIFIED,
        JobState.DELIVERY_UNKNOWN,
        JobState.FAILED,
        JobState.CANCELLED,
        JobState.INTERRUPTED,
    }
)
ACTIVE_STATES = frozenset(set(JobState) - TERMINAL_STATES)

# Lifecycle diagram (architecture section 11). QUEUED -> INTERRUPTED is added because startup
# recovery must also mark jobs that were still waiting in the (non-persistent) queue.
ALLOWED_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.QUEUED: frozenset({JobState.RUNNING, JobState.CANCELLED, JobState.INTERRUPTED}),
    JobState.RUNNING: frozenset({JobState.PREPARING, JobState.FAILED, JobState.CANCELLED, JobState.INTERRUPTED}),
    JobState.PREPARING: frozenset({JobState.UPLOADING, JobState.FAILED, JobState.CANCELLED, JobState.INTERRUPTED}),
    JobState.UPLOADING: frozenset(
        {
            JobState.COMPLETED,
            JobState.PARTIAL,
            JobState.UNVERIFIED,
            JobState.DELIVERY_UNKNOWN,
            JobState.FAILED,
            JobState.CANCELLED,
            JobState.INTERRUPTED,
        }
    ),
}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)


# --------------------------------------------------------------------------------------
# Extraction side
# --------------------------------------------------------------------------------------


class FormatDescriptor(_Model):
    """Transient description of one provider format. `format_id` is an opaque provider id."""

    format_id: str
    has_video: bool
    has_audio: bool
    width: int | None = None
    height: int | None = None
    vcodec: str | None = None
    acodec: str | None = None
    ext: str | None = None
    tbr: float | None = None
    filesize: int | None = None
    note: str | None = None


class ItemDescriptor(_Model):
    source_item_id: str
    position: Annotated[int, Field(ge=0)]
    kind: ItemKind
    width: int | None = None
    height: int | None = None
    candidate_formats: list[FormatDescriptor] = Field(default_factory=list)


_MAX_ENGAGEMENT_COUNT = 10**18 - 1
_EngagementCount = Annotated[int, Field(strict=True, ge=0, le=_MAX_ENGAGEMENT_COUNT)]


def parse_engagement_count(value: object) -> int | None:
    """Source counts can be JSON integers or decimal strings."""
    if isinstance(value, str) and len(value) <= 18 and value.isascii() and value.isdecimal():
        value = int(value)
    return value if type(value) is int and 0 <= value <= _MAX_ENGAGEMENT_COUNT else None


class PostDetails(_Model):
    """Creator caption and the engagement counts exposed by the source."""

    model_config = ConfigDict(frozen=True)

    comments: _EngagementCount | None = None
    shares: _EngagementCount | None = None
    likes: _EngagementCount | None = None
    views: _EngagementCount | None = None
    description: str | None = None  # None = older metadata; "" = checked but no caption.


class CaptionExpansion(_Model):
    """The two forms of one TikTok caption, including any attached source link."""

    preview: str
    full: str
    on_media: bool
    source_button_url: str | None = None


def clean_post_description(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = value.encode("utf-8", errors="replace").decode("utf-8").replace("\x00", "")
    return "\n".join(text.splitlines()).strip()


def clean_audio_tag(value: object, *, max_len: int = 128) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.encode("utf-8", errors="replace").decode("utf-8")
    text = " ".join("".join(" " if (ord(c) < 0x20 or ord(c) == 0x7F) else c for c in text).split())
    if not text:
        return None
    return text[:max_len].rstrip() or None


class PostManifest(_Model):
    platform: Platform
    post_id: str
    post_type: PostType
    access: Access
    expected_count: int | None = None
    items: list[ItemDescriptor]
    # True when the source itself (not our filtering) established expected_count.
    count_verified: bool = False
    # Extractor warnings that signal silently skipped media (see gallery-dl "Missing media").
    skipped_media_warning: bool = False
    post_details: PostDetails | None = Field(
        default=None, validation_alias=AliasChoices("post_details", "tiktok_stats"), serialization_alias="tiktok_stats"
    )

    @property
    def is_verified_single_photo(self) -> bool:
        return (
            self.access is Access.PERMITTED_PUBLIC
            and self.post_type is PostType.PHOTO
            and self.count_verified
            and not self.skipped_media_warning
            and self.expected_count == len(self.items) == 1
            and self.items[0].kind is ItemKind.PHOTO
        )

    @model_validator(mode="after")
    def _items_ordered(self) -> PostManifest:
        positions = [i.position for i in self.items]
        if positions != sorted(set(positions)):
            raise ValueError("manifest item positions must be strictly increasing")
        return self


class ExtractionRequest(_Model):
    job_id: UUID
    owner_id: int
    chat_id: int
    origin_message_id: int
    original_url: str
    extraction_url: str
    resolved_url: str | None = None
    platform: Platform
    delivery_mode: DeliveryMode = DeliveryMode.MEDIA
    post_hint: str | None = None
    video_cap_bytes: Annotated[int, Field(gt=0, strict=True)] | None = None

    @property
    def source_merge_mode(self) -> DeliveryMode:
        # Stream-copy split tracks before opt-in compression, so the video is encoded only once.
        return DeliveryMode.ORIGINAL if self.video_cap_bytes is not None else self.delivery_mode


class MediaAsset(_Model):
    source_item_id: str
    position: Annotated[int, Field(ge=0)]
    local_path: Path
    kind: ItemKind
    mime_type: str
    size_bytes: Annotated[int, Field(ge=0)]
    width: int | None = None
    height: int | None = None
    duration_seconds: float | None = None
    video_codec: str | None = None
    audio_codec: str | None = None
    sha256: str | None = None
    source_format: str | None = None
    processing: Processing = Processing.UNCHANGED
    container: str | None = None
    pix_fmt: str | None = None
    quality_note: str | None = None

    @field_validator("local_path")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        if not v.is_absolute():
            raise ValueError("local_path must be absolute")
        return v


class ItemFailure(_Model):
    position: int | None = None
    source_item_id: str | None = None
    code: ErrorCode
    message: str


class ExtractionResult(_Model):
    assets: list[MediaAsset]
    expected_count: int | None = None
    omissions: list[ItemFailure] = Field(default_factory=list)
    completeness: Literal["complete", "partial", "unverified"] = "unverified"
    post_details: PostDetails | None = Field(
        default=None, validation_alias=AliasChoices("post_details", "tiktok_stats"), serialization_alias="tiktok_stats"
    )

    @model_validator(mode="after")
    def _ordered(self) -> ExtractionResult:
        positions = [a.position for a in self.assets]
        if positions != sorted(set(positions)):
            raise ValueError("result assets must be unique and ordered by source position")
        return self


class Soundtrack(_Model):
    """A verified local MP3 extracted from a video or accompanying a photo."""

    local_path: Path
    size_bytes: Annotated[int, Field(gt=0)]
    duration_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    title: str | None = None
    performer: str | None = None
    thumbnail_path: Path | None = None
    thumbnail_size_bytes: Annotated[int, Field(gt=0)] | None = None

    @field_validator("title", "performer", mode="before")
    @classmethod
    def _clean_tag(cls, v: object) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("audio tag must be a string")
        return clean_audio_tag(v)

    @field_validator("thumbnail_path")
    @classmethod
    def _thumb_absolute(cls, v: Path | None) -> Path | None:
        if v is not None and not v.is_absolute():
            raise ValueError("thumbnail_path must be absolute")
        return v

    @model_validator(mode="after")
    def _thumb_pair(self) -> Soundtrack:
        if (self.thumbnail_path is None) != (self.thumbnail_size_bytes is None):
            raise ValueError("thumbnail_path and thumbnail_size_bytes must be set together")
        return self


def derive_completeness(
    *,
    expected_count: int | None,
    delivered_or_extracted: int,
    omissions: int,
    count_verified: bool,
    skipped_media_warning: bool = False,
) -> Literal["complete", "partial", "unverified"]:
    """Source-completeness rule shared by all adapters.

    `complete` requires that the *source* told us how many items exist (not merely how many
    survived our own filtering), that every one of them was retrieved, and that the extractor
    did not warn about silently skipped media. Anything we cannot prove is `unverified`.
    """
    if omissions > 0 or skipped_media_warning:
        return "partial"
    if expected_count is None or not count_verified:
        return "unverified"
    if delivered_or_extracted == expected_count:
        return "complete"
    return "partial"


# --------------------------------------------------------------------------------------
# Delivery side
# --------------------------------------------------------------------------------------


class DeliveryOutcome(_Model):
    confirmed_positions: list[int] = Field(default_factory=list)
    telegram_message_ids: list[int] = Field(default_factory=list)
    failed_positions: list[int] = Field(default_factory=list)
    unknown_positions: list[int] = Field(default_factory=list)
    completeness: Completeness = Completeness.FAILED
    # Why each failed position failed (additive to the architecture contract; used for messages).
    failure_codes: dict[int, ErrorCode] = Field(default_factory=dict)


class JobRecord(_Model):
    """Row of the `jobs` table. Holds the submitted URL, so it is purged after the TTL."""

    id: str
    owner_id: int
    chat_id: int
    origin_message_id: int
    original_url: str
    platform: Platform
    delivery_mode: DeliveryMode
    state: JobState
    request_key: str = ""
    expected_count: int | None = None
    delivered_count: int = 0
    result_message_ids: list[int] = Field(default_factory=list)
    error_code: str | None = None
    parent_job_id: str | None = None
    status_message_id: int | None = None
    created_at: str
    updated_at: str
    expires_at: str
    video_cap_bytes: Annotated[int, Field(gt=0, strict=True)] | None = None
    inline_photos: bool = False
    audio_only: bool = False
    caption_only: bool = False
    post_view: PostView = PostView.DETAIL
