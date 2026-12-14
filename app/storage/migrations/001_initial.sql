-- 001_initial: Grabbit PostgreSQL schema.
-- All Telegram IDs (user_id, owner_id, chat_id, message_ids) and byte ceilings use BIGINT
-- because Telegram numeric IDs exceed signed 32-bit INTEGER range.

CREATE TABLE IF NOT EXISTS users (
    user_id          BIGINT PRIMARY KEY,
    username         TEXT,
    first_seen_at    TIMESTAMPTZ NOT NULL,
    last_seen_at     TIMESTAMPTZ NOT NULL,
    downloads_count  BIGINT NOT NULL DEFAULT 0,
    is_banned        BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS idx_users_last_seen ON users (last_seen_at);
CREATE INDEX IF NOT EXISTS idx_users_banned ON users (is_banned) WHERE is_banned = TRUE;

CREATE TABLE IF NOT EXISTS jobs (
    id                 TEXT PRIMARY KEY,
    owner_id           BIGINT NOT NULL,
    chat_id            BIGINT NOT NULL,
    origin_message_id  BIGINT NOT NULL,
    original_url       TEXT NOT NULL,
    platform           TEXT NOT NULL,
    delivery_mode      TEXT NOT NULL CHECK (delivery_mode IN ('media', 'original')),
    state              TEXT NOT NULL,
    request_key        TEXT NOT NULL DEFAULT '',
    expected_count     INTEGER,
    delivered_count    INTEGER NOT NULL DEFAULT 0,
    result_message_ids TEXT NOT NULL DEFAULT '[]',
    error_code         TEXT,
    parent_job_id      TEXT,
    status_message_id  BIGINT,
    video_cap_bytes    BIGINT CHECK (video_cap_bytes IS NULL OR video_cap_bytes > 0),
    photo_sd           BOOLEAN NOT NULL DEFAULT FALSE,
    created_at         TIMESTAMPTZ NOT NULL,
    updated_at         TIMESTAMPTZ NOT NULL,
    expires_at         TIMESTAMPTZ NOT NULL,
    UNIQUE (chat_id, origin_message_id, delivery_mode, request_key)
);
CREATE INDEX IF NOT EXISTS idx_jobs_expiry ON jobs (expires_at);
CREATE INDEX IF NOT EXISTS idx_jobs_owner_state ON jobs (owner_id, state);
CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs (created_at);

CREATE TABLE IF NOT EXISTS job_deliveries (
    job_id      TEXT NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    batch_index INTEGER NOT NULL,
    positions   TEXT NOT NULL,
    outcome     TEXT NOT NULL CHECK (outcome IN ('sent', 'failed', 'unknown')),
    message_ids TEXT NOT NULL DEFAULT '[]',
    error_code  TEXT,
    created_at  TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (job_id, batch_index)
);

CREATE TABLE IF NOT EXISTS media_cache (
    platform        TEXT NOT NULL,
    post_id         TEXT NOT NULL,
    delivery_mode   TEXT NOT NULL CHECK (delivery_mode IN ('media', 'original')),
    video_cap_bytes BIGINT NOT NULL DEFAULT 0 CHECK (video_cap_bytes >= 0),
    expected_count  INTEGER,
    items_json      TEXT NOT NULL,
    post_text       TEXT,
    created_at      TIMESTAMPTZ NOT NULL,
    expires_at      TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (platform, post_id, delivery_mode, video_cap_bytes)
);
CREATE INDEX IF NOT EXISTS idx_media_cache_expiry ON media_cache (expires_at);

CREATE TABLE IF NOT EXISTS post_screenshots (
    platform   TEXT NOT NULL,
    post_id    TEXT NOT NULL,
    file_id    TEXT NOT NULL CHECK (length(file_id) > 0),
    send_as    TEXT NOT NULL CHECK (send_as IN ('photo', 'document')),
    created_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (platform, post_id)
);
CREATE INDEX IF NOT EXISTS idx_post_screenshots_expiry ON post_screenshots (expires_at);

CREATE TABLE IF NOT EXISTS preferences (
    owner_id      BIGINT PRIMARY KEY,
    delivery_mode TEXT NOT NULL DEFAULT 'media' CHECK (delivery_mode IN ('media', 'original'))
);

CREATE TABLE IF NOT EXISTS video_cap_preferences (
    owner_id  BIGINT PRIMARY KEY,
    max_bytes BIGINT NOT NULL CHECK (max_bytes > 0)
);

CREATE TABLE IF NOT EXISTS photo_quality_preferences (
    owner_id BIGINT PRIMARY KEY,
    photo_sd BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS original_button_preferences (
    owner_id BIGINT NOT NULL,
    platform TEXT NOT NULL CHECK (platform IN ('instagram', 'tiktok', 'x')),
    enabled  BOOLEAN NOT NULL,
    PRIMARY KEY (owner_id, platform)
);
