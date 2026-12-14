-- 002_tiktok_bot_parity: audio-only jobs, X caption-only jobs, post view preferences,
-- cached post details (captions & engagement counts), and caption expansion persistence.

ALTER TABLE jobs ADD COLUMN IF NOT EXISTS audio_only BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS caption_only BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS post_view TEXT NOT NULL DEFAULT 'detail'
    CHECK (post_view IN ('simple', 'detail'));

ALTER TABLE media_cache ADD COLUMN IF NOT EXISTS post_details_json TEXT;

-- Rebuild old TikTok video renditions on demand so they can use the improved soundtrack selection.
DELETE FROM media_cache
WHERE platform = 'tiktok'
  AND (items_json LIKE '%"kind": "video"%' OR items_json LIKE '%"kind":"video"%');

CREATE TABLE IF NOT EXISTS post_view_preferences (
    owner_id  BIGINT PRIMARY KEY,
    post_view TEXT NOT NULL CHECK (post_view IN ('simple', 'detail'))
);

CREATE TABLE IF NOT EXISTS caption_expansions (
    job_id          TEXT PRIMARY KEY REFERENCES jobs (id) ON DELETE CASCADE,
    message_id      BIGINT NOT NULL,
    caption_json    TEXT NOT NULL,
    original_button BOOLEAN NOT NULL
);

ALTER TABLE photo_quality_preferences ALTER COLUMN photo_sd SET DEFAULT TRUE;
