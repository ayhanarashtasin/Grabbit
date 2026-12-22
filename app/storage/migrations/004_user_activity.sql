CREATE TABLE user_activity (
    chat_id BIGINT NOT NULL,
    message_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('start', 'x', 'instagram', 'tiktok')),
    quantity INTEGER NOT NULL CHECK (quantity > 0 AND (event_type <> 'start' OR quantity = 1)),
    PRIMARY KEY (chat_id, message_id, event_type)
);

CREATE INDEX idx_user_activity_occurred_at ON user_activity (occurred_at);
