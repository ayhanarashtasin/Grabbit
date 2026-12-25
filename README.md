# Grabbit

High-throughput, PostgreSQL-backed Telegram media downloader bot for **TikTok, Instagram, and X (Twitter)**.

## What's Inside

- **Plain-text message design system:**
  - Plain text only (no `parse_mode`), with explicit Telegram `MessageEntity` formatting (`expandable_blockquote` for creator captions and `text_link` for TikTok/Instagram source links) so untrusted creator captions can never inject markup.
  - Status messages (`Fetching media...`, `Extracting audio...`, `Fetching the X caption image...`, `Link queued. I'll send the result when it's ready.`, `Sending...`) reply directly to the user's message and are deleted automatically upon full completion.
  - **TikTok & Instagram Detailed vs Simple view:** Detailed mode (default) includes engagement counts (`💬 🔁 ❤️ 👁️`), expandable creator captions (with TikTok hashtag stripping and overflow quote follow-ups), and clickable `TikTok`/`Instagram` links or `Open TikTok`/`Open Instagram` buttons.
  - **Hierarchical `/settings` menu:** Video delivery (`Playable media` / `Original files`), Photo delivery (`Inline photos` default / `Original photo files`), and TikTok & Instagram view (`Simple` / `Detailed`).
  - **On-demand X caption screenshots:** X posts include a `Download Caption` button below the media (backed by a warm Playwright renderer and file_id cache) instead of capturing every X post unconditionally.
  - **`/audio <video link>`:** Extracts and sends playable MP3 audio from a single-video TikTok, Instagram, or X post (plus automatic optional soundtrack delivery on verified single-photo TikTok posts).
  - **Non-blocking multi-link queue:** Users can send or forward links back-to-back or paste up to **20 links** in one message; links queue fairly per user without blocking other users.
- **Fast extraction & media engine:**
  - In-process async fast-path extractors for **X** (hedged FxTwitter + Syndication), **TikTok** (web rehydration JSON + speculative higher-bitrate AAC `downloadAddr` audio upgrade), and **Instagram** (anonymous Polaris + DASH XML fast path, parallel mixed photo/video carousel downloads, plus optional `INSTAGRAM_REEL_COOKIES_FILE` owner fallback for login-walled public Reels).
  - `direct_telegram_url`, 14-day Telegram `file_id` cache (`10,000`-item in-memory LRU + PostgreSQL), mixed inline photo+video Telegram albums, and optional local Telegram Bot API (`2 GB` uploads).
- **PostgreSQL (`asyncpg`) + production controls:**
  - Non-blocking connection pool, `BIGINT` Telegram IDs, `pg_advisory_xact_lock` atomic reservation, automatic schema migrations (`app/storage/migrations/001_initial.sql`, `002_tiktok_bot_parity.sql`), live DAU/MAU analytics & bans, sliding-window per-user rate limiter (`RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY`, bypassed by admins), and PostgreSQL DSN redaction in logs.

---

## Commands

**Users**
- `/start` — supported platforms, examples, and quick instructions
- `/audio <video link>` — extract only the audio as a playable MP3
- `/settings` — choose video delivery, photo delivery, and TikTok & Instagram view
- `/maxcap 5MB` (or `/maxcap off`) — set per-video size cap
- `/enable ig|tiktok|x` / `/disable ig|tiktok|x` — show or hide the `Original files` button per platform (on by default for X)
- `/cancel` — stop the current link and clear any remaining links in its batch
- `/help` — detailed usage guide

**Admins (`ADMIN_USER_IDS`)**
- `/stats` — total users, 24h DAU, 30d MAU, 24h jobs, cached posts, active/queued workers, free disk
- `/ban <user_id>` / `/unban <user_id>` — block or unblock abusive users immediately

## Web activity dashboard

The dashboard shows unique users and total `/start` commands, unique link senders and total supported links,
an X/Instagram/TikTok breakdown, and a daily chart for today, the last 7 days, or the last 30 days (UTC).
It also lists saved Telegram usernames across all dates.

1. Start the updated bot so it applies the database migration and begins recording activity.
2. From the same project directory, run `uv run python -m app.dashboard`.
3. Open `http://127.0.0.1:8091`. Set `DASHBOARD_PORT` to use a different port.

If the bot is on a VPS, run `ssh -N -L 8091:127.0.0.1:8091 user@your-vps` from your computer, then open the same local
URL. The dashboard listens only on the machine running it and reads from the bot's PostgreSQL database.
There is no sign-in; anyone with the dashboard URL can view the counts and usernames.

Activity starts with the migration; older jobs and `/start` commands are not backfilled. The dashboard counts actual
user messages the bot receives in enabled chats (including captions and `/audio <link>`), even when a supported link
doesn't result in a download. Channel posts and inline queries aren't included in the counts. Activity events are
retained for 90 days and do not store submitted URLs or usernames. The username list reads from the existing user
records and omits accounts without a saved username and channel accounts.

---

## Quick Start (Ubuntu/Debian VPS)

```bash
sudo bash /opt/grabbit/ops/setup-ubuntu.sh
```

The script installs PostgreSQL, `ffmpeg`, and `uv`, creates the `grabbit` database role and `.env` (`chmod 0600`), validates configuration, and starts `grabbit-bot.service` under `systemd`.

Check logs & health:

```bash
sudo journalctl -u grabbit-bot -f
cd /opt/grabbit && sudo -u grabbit .venv/bin/python -m app.healthcheck
```

---

## Local Development (Windows / Linux)

1. Copy `.env.example` to `.env` and fill in `BOT_TOKEN`, `DATABASE_URL`, and `ADMIN_USER_IDS`.
2. Sync dependencies and start:
   ```powershell
   uv sync
   uv run python -m app.main
   ```
   Or run `start-bot.bat` on Windows.
