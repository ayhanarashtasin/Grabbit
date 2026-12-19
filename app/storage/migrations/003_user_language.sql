-- 003_user_language: per-user UI language preference (absent row = not chosen yet).

CREATE TABLE IF NOT EXISTS language_preferences (
    owner_id BIGINT PRIMARY KEY,
    language TEXT NOT NULL
);
