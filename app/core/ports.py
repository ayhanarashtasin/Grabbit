"""Interfaces between the orchestrator and its collaborators.

`JobRunner` only knows these protocols, which keeps the state machine free of aiogram, subprocess
and filesystem-layout details and makes it testable with in-memory fakes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from app.bot.messages import FinalReport
from app.core.contracts import (
    DeliveryOutcome,
    ExtractionRequest,
    ExtractionResult,
    JobRecord,
    PostManifest,
    Soundtrack,
)
from app.core.deadline import Deadline
from app.core.url_validator import ValidatedUrl
from app.storage.db import CachedScreenshot


class ExtractionBackend(Protocol):
    """Untrusted-world side: resolves, discovers and downloads. Runs in-process by default
    (`LocalExtractionBackend`) or behind the optional separate worker service (`RemoteExtractionBackend`)."""

    async def resolve(self, validated: ValidatedUrl, deadline: Deadline) -> ValidatedUrl:
        """Follow a short link safely and return the validated exact-post URL."""

    async def discover(self, request: ExtractionRequest, workspace: Path, deadline: Deadline) -> PostManifest: ...

    async def fetch(
        self, request: ExtractionRequest, manifest: PostManifest, workspace: Path, deadline: Deadline
    ) -> ExtractionResult: ...

    async def fetch_soundtrack(
        self,
        request: ExtractionRequest,
        workspace: Path,
        deadline: Deadline,
        *,
        max_bytes: int,
        from_video: bool = False,
    ) -> Soundtrack | None: ...

    async def health(self) -> bool: ...

    async def aclose(self) -> None: ...


class Deliverer(Protocol):
    """Plans and performs the Telegram sends for an extraction result.

    Must record each batch outcome in the database as soon as it is known, and must report a
    cancellation that interrupts an in-flight send as `unknown` for that batch.
    """

    async def deliver(
        self, job: JobRecord, request: ExtractionRequest, result: ExtractionResult, workspace: Path
    ) -> DeliveryOutcome: ...

    async def deliver_audio(self, job: JobRecord, soundtrack: Soundtrack, workspace: Path) -> DeliveryOutcome: ...

    async def cached_post_screenshot(self, job: JobRecord, post_id: str) -> CachedScreenshot | None: ...

    async def prepare_post_screenshot(self, job: JobRecord, post_id: str, workspace: Path) -> bytes | None: ...

    async def deliver_post_screenshot(self, job: JobRecord, image: bytes, *, post_id: str) -> DeliveryOutcome: ...

    async def deliver_cached_post_screenshot(
        self, job: JobRecord, shot: CachedScreenshot, *, post_id: str
    ) -> DeliveryOutcome | None: ...


class Notifier(Protocol):
    async def ack(self, job: JobRecord) -> None:
        """Send the prompt acknowledgement ('Fetching media...')."""

    async def status(self, job: JobRecord, text: str) -> None:
        """Coarse, throttled progress update (edits the acknowledgement)."""

    async def finish(self, job: JobRecord, report: FinalReport) -> None:
        """Replace the status message with the final outcome (or remove it on full success)."""
