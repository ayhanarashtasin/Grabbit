"""Platform router (T03.1): URL platform -> adapter. No generic fallback for unknown platforms."""

from __future__ import annotations

from app.core.contracts import Platform
from app.core.errors import BotError, ErrorCode
from app.extractors.base import DiscoveryCache, ExtractionContext, PlatformAdapter
from app.extractors.gallerydl_runner import GalleryDlRunner
from app.extractors.instagram import InstagramAdapter
from app.extractors.tiktok import TikTokAdapter
from app.extractors.twitter import TwitterAdapter


def build_adapters(
    ctx: ExtractionContext,
    *,
    reel_gallerydl: GalleryDlRunner | None = None,
    reel_owner_ids: frozenset[int] = frozenset(),
    public_session_gallerydl: GalleryDlRunner | None = None,
    cache_capacity: int = 128,
) -> dict[Platform, PlatformAdapter]:
    return {
        Platform.TIKTOK: TikTokAdapter(ctx, DiscoveryCache(capacity=cache_capacity)),
        Platform.INSTAGRAM: InstagramAdapter(
            ctx,
            DiscoveryCache(capacity=cache_capacity),
            reel_gallerydl=reel_gallerydl,
            reel_owner_ids=reel_owner_ids,
            public_session_gallerydl=public_session_gallerydl,
        ),
        Platform.X: TwitterAdapter(ctx, DiscoveryCache(capacity=cache_capacity)),
    }


def route(adapters: dict[Platform, PlatformAdapter], platform: Platform) -> PlatformAdapter:
    try:
        return adapters[platform]
    except KeyError:
        raise BotError(ErrorCode.INVALID_URL, f"no adapter for {platform}") from None
