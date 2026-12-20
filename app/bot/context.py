"""Shared application context injected into handlers (`ctx` workflow-data key)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.config import Settings
from app.core.contracts import DeliveryMode, ExtractionRequest, JobRecord, Platform, PostView
from app.core.job_queue import BatchPosition, JobHandle, JobQueue, SubmitResult
from app.core.ports import Notifier
from app.core.rate_limit import RateLimiter
from app.core.url_validator import ValidatedUrl
from app.services.cleanup import WorkspaceManager
from app.storage.db import Database


@dataclass
class InlineTarget:
    inline_message_id: str
    post_id: str | None = None
    is_story: bool = False
    media_edited: bool = False


@dataclass
class AppContext:
    settings: Settings
    db: Database
    queue: JobQueue
    notifier: Notifier
    rate_limiter: RateLimiter = field(default_factory=RateLimiter)
    workspaces: WorkspaceManager | None = None
    extra_hosts: dict[str, Platform] = field(default_factory=dict)
    inline_targets: dict[str, InlineTarget] = field(default_factory=dict)

    async def enqueue(
        self,
        *,
        owner_id: int,
        chat_id: int,
        origin_message_id: int,
        validated: ValidatedUrl,
        mode: DeliveryMode,
        request_key: str = "",
        parent_job_id: str | None = None,
        video_cap_bytes: int | None = None,
        inline_photos: bool | None = None,
        audio_only: bool = False,
        caption_only: bool = False,
        inline_target: InlineTarget | None = None,
    ) -> SubmitResult:
        """Create a job for an already-validated URL and try to reserve a queue slot."""
        resolved_inline = await self.db.inline_photos_enabled(owner_id) if inline_photos is None else inline_photos
        post_view = await self.db.get_post_view(owner_id)
        job, request = self._new_job(
            owner_id=owner_id,
            chat_id=chat_id,
            origin_message_id=origin_message_id,
            validated=validated,
            mode=mode,
            request_key=request_key,
            parent_job_id=parent_job_id,
            video_cap_bytes=video_cap_bytes,
            inline_photos=resolved_inline,
            audio_only=audio_only,
            caption_only=caption_only,
            post_view=post_view,
        )
        if inline_target is not None:
            self.inline_targets[job.id] = inline_target
        result = await self.queue.submit(job, request, validated)
        if inline_target is not None and result.status.value != "accepted":
            self.inline_targets.pop(job.id, None)
        return result

    async def enqueue_batch(
        self,
        *,
        owner_id: int,
        chat_id: int,
        origin_message_id: int,
        links: Sequence[tuple[int, ValidatedUrl]],
        total: int,
        mode: DeliveryMode,
        video_cap_bytes: int | None = None,
    ) -> SubmitResult:
        handles = []
        inline_photos = await self.db.inline_photos_enabled(owner_id)
        post_view = await self.db.get_post_view(owner_id)
        for number, validated in links:
            job, request = self._new_job(
                owner_id=owner_id,
                chat_id=chat_id,
                origin_message_id=origin_message_id,
                validated=validated,
                mode=mode,
                request_key=f"batch:{number}",
                video_cap_bytes=video_cap_bytes,
                inline_photos=inline_photos,
                post_view=post_view,
            )
            handles.append(JobHandle(job, request, validated, batch=BatchPosition(number, total)))
        return await self.queue.submit_batch(handles)

    def _new_job(
        self,
        *,
        owner_id: int,
        chat_id: int,
        origin_message_id: int,
        validated: ValidatedUrl,
        mode: DeliveryMode,
        request_key: str,
        parent_job_id: str | None = None,
        video_cap_bytes: int | None = None,
        inline_photos: bool,
        audio_only: bool = False,
        caption_only: bool = False,
        post_view: PostView = PostView.DETAIL,
    ) -> tuple[JobRecord, ExtractionRequest]:
        job_id = uuid.uuid4()
        job = self.db.new_job_record(
            job_id=job_id.hex,
            owner_id=owner_id,
            chat_id=chat_id,
            origin_message_id=origin_message_id,
            original_url=validated.original_url,
            platform=validated.platform,
            delivery_mode=mode,
            ttl_hours=self.settings.job_metadata_ttl_hours,
            request_key=request_key,
            parent_job_id=parent_job_id,
            video_cap_bytes=video_cap_bytes,
            inline_photos=inline_photos,
            audio_only=audio_only,
            caption_only=caption_only,
            post_view=post_view,
        )
        request = ExtractionRequest(
            job_id=job_id,
            owner_id=owner_id,
            chat_id=chat_id,
            origin_message_id=origin_message_id,
            original_url=validated.original_url,
            extraction_url=validated.extraction_url,
            platform=validated.platform,
            delivery_mode=mode,
            post_hint=validated.post_hint,
            video_cap_bytes=video_cap_bytes,
        )
        return job, request
