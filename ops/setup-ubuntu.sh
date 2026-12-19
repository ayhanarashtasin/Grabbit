#!/usr/bin/env bash
# Grabbit Ubuntu/Debian VPS bootstrap: PostgreSQL + Python 3.12 (uv) + hardened systemd unit.
# Usage: sudo bash ops/setup-ubuntu.sh
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Run as root or with sudo: sudo bash ops/setup-ubuntu.sh" >&2
  exit 1
fi

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ]; then
  RUN_USER="$SUDO_USER"
  RUN_GROUP="$(id -gn "$RUN_USER")"
  RUN_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
else
  RUN_USER="grabbit"
  if ! id -u "$RUN_USER" >/dev/null 2>&1; then
    useradd --system --user-group --create-home --home-dir /var/lib/grabbit --shell /usr/sbin/nologin "$RUN_USER"
  fi
  RUN_GROUP="$(id -gn "$RUN_USER")"
  RUN_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
  mkdir -p "$RUN_HOME"
  chown "$RUN_USER:$RUN_GROUP" "$RUN_HOME"
  chmod 0750 "$RUN_HOME"

  REPO_PARENT="$(dirname "$REPO_DIR")"
  if ! su -s /bin/bash "$RUN_USER" -c "cd $(printf '%q' "$REPO_PARENT")" 2>/dev/null; then
    echo "ERROR: $RUN_USER cannot access $REPO_DIR (for example, it is inside /root)." >&2
    echo "Move or clone Grabbit to a shared path such as /opt/grabbit and re-run." >&2
    exit 1
  fi
  chown -R "$RUN_USER:$RUN_GROUP" "$REPO_DIR"
fi

run_as_user() {
  local cmd
  printf -v cmd '%q ' "$@"
  su -s /bin/bash "$RUN_USER" -c "export HOME=$(printf '%q' "$RUN_HOME"); cd $(printf '%q' "$REPO_DIR") && $cmd"
}

if ! run_as_user test -w "$REPO_DIR" 2>/dev/null; then
  chown -R "$RUN_USER:$RUN_GROUP" "$REPO_DIR"
fi

echo "== Installing system packages (postgresql, ffmpeg, git, curl, ca-certificates) =="
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  postgresql postgresql-client ffmpeg git curl ca-certificates openssl
systemctl enable --now postgresql

UV_BIN="$(command -v uv || true)"
if [ -n "$UV_BIN" ] && ! run_as_user test -x "$UV_BIN" 2>/dev/null; then
  UV_BIN=""
fi
if [ -z "$UV_BIN" ] && [ -x "$RUN_HOME/.local/bin/uv" ]; then
  UV_BIN="$RUN_HOME/.local/bin/uv"
fi
if [ -z "$UV_BIN" ]; then
  echo "== Installing uv to /usr/local/bin =="
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
  UV_BIN=/usr/local/bin/uv
  chmod 0755 "$UV_BIN"
fi

echo "== Syncing Python 3.12 environment as $RUN_USER =="
if [ -f "$REPO_DIR/uv.lock" ]; then
  run_as_user "$UV_BIN" sync --locked --no-dev
else
  run_as_user "$UV_BIN" sync --no-dev
fi

echo "== Installing Playwright Chromium for on-demand X Download Caption screenshots =="
"$REPO_DIR/.venv/bin/playwright" install-deps chromium
run_as_user "$REPO_DIR/.venv/bin/playwright" install chromium

echo "== Preparing runtime directories =="
mkdir -p "$REPO_DIR/data" "$REPO_DIR/tmp/jobs" "$REPO_DIR/secrets"
chown -R "$RUN_USER:$RUN_GROUP" "$REPO_DIR/data" "$REPO_DIR/tmp" "$REPO_DIR/secrets"
chmod 0700 "$REPO_DIR/data" "$REPO_DIR/tmp" "$REPO_DIR/tmp/jobs" "$REPO_DIR/secrets"
find "$REPO_DIR/secrets" -type f -exec chmod 0600 {} +

ENV_FILE="$REPO_DIR/.env"
FRESH_ENV=0
if [ ! -f "$ENV_FILE" ]; then
  cp "$REPO_DIR/.env.example" "$ENV_FILE"
  FRESH_ENV=1
fi
chown "$RUN_USER:$RUN_GROUP" "$ENV_FILE"
chmod 0600 "$ENV_FILE"

PY_BIN="$REPO_DIR/.venv/bin/python"
set_env_kv() {
  local key="$1" val="$2" mode="${3:-overwrite}"
  ENV_PATH="$ENV_FILE" ENV_KEY="$key" ENV_VAL="$val" ENV_MODE="$mode" "$PY_BIN" - <<'PY'
import os
from pathlib import Path

path = Path(os.environ["ENV_PATH"])
key = os.environ["ENV_KEY"]
val = os.environ["ENV_VAL"]
overwrite = os.environ["ENV_MODE"] == "overwrite"
lines = path.read_text(encoding="utf-8").splitlines()
out = []
found = False
for line in lines:
    if line.startswith(f"{key}="):
        existing = line.split("=", 1)[1].strip()
        if existing and not overwrite:
            out.append(line)
        else:
            out.append(f"{key}={val}")
        found = True
    else:
        out.append(line)
if not found:
    out.append(f"{key}={val}")
path.write_text("\n".join(out) + "\n", encoding="utf-8")
PY
}

get_env_val() {
  ENV_PATH="$ENV_FILE" ENV_KEY="$1" "$PY_BIN" - <<'PY'
import os
from pathlib import Path

key = os.environ["ENV_KEY"] + "="
for line in Path(os.environ["ENV_PATH"]).read_text(encoding="utf-8").splitlines():
    if line.startswith(key):
        print(line.split("=", 1)[1].strip())
        break
PY
}

ENV_MODE=default
if [ "$FRESH_ENV" -eq 1 ]; then
  ENV_MODE=overwrite
fi
set_env_kv APP_ENV production "$ENV_MODE"
set_env_kv PUBLIC_ACCESS true "$ENV_MODE"
set_env_kv PRIVATE_CHAT_ONLY false "$ENV_MODE"
set_env_kv WORKER_MODE inprocess "$ENV_MODE"
set_env_kv MAX_CONCURRENT_JOBS 16 "$ENV_MODE"
set_env_kv MAX_QUEUE_SIZE 500 "$ENV_MODE"
set_env_kv MEDIA_CACHE_TTL_SECONDS 1209600 "$ENV_MODE"
set_env_kv NATIVE_HEVC true "$ENV_MODE"

echo "== Configuring local PostgreSQL database (grabbit) =="
CUR_DSN_FILE="$(get_env_val DATABASE_URL_FILE)"
CUR_DSN="$(get_env_val DATABASE_URL)"
if [ -z "$CUR_DSN_FILE" ] && { [ -z "$CUR_DSN" ] || [[ "$CUR_DSN" == *"replace_me"* ]]; }; then
  PG_PASS="$(openssl rand -hex 24)"
  su - postgres -c "psql -v ON_ERROR_STOP=1" <<SQL
DO \$\$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'grabbit') THEN
    CREATE ROLE grabbit LOGIN PASSWORD '${PG_PASS}';
  ELSE
    ALTER ROLE grabbit WITH PASSWORD '${PG_PASS}';
  END IF;
END
\$\$;
SELECT 'CREATE DATABASE grabbit OWNER grabbit'
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'grabbit')\gexec
GRANT ALL PRIVILEGES ON DATABASE grabbit TO grabbit;
SQL
  set_env_kv DATABASE_URL "postgresql://grabbit:${PG_PASS}@127.0.0.1:5432/grabbit" overwrite
  unset PG_PASS
fi
unset CUR_DSN CUR_DSN_FILE

CUR_TOKEN_FILE="$(get_env_val BOT_TOKEN_FILE)"
CUR_TOKEN="$(get_env_val BOT_TOKEN)"
if [ -z "$CUR_TOKEN_FILE" ] && { [ -z "$CUR_TOKEN" ] || [ "$CUR_TOKEN" = "replace_me" ]; }; then
  read -r -s -p "Paste Grabbit BOT_TOKEN from BotFather (input hidden): " NEW_TOKEN
  echo
  [ -n "$NEW_TOKEN" ] || { echo "BOT_TOKEN cannot be empty" >&2; exit 1; }
  set_env_kv BOT_TOKEN "$NEW_TOKEN" overwrite
  unset NEW_TOKEN
fi
unset CUR_TOKEN CUR_TOKEN_FILE

CUR_ADMINS="$(get_env_val ADMIN_USER_IDS)"
if [ -z "$CUR_ADMINS" ] || [ "$CUR_ADMINS" = "123456789" ]; then
  read -r -p "Enter ADMIN_USER_IDS (your numeric Telegram user ID for /stats and /ban): " ADMIN_IN
  if [ -n "$ADMIN_IN" ]; then
    set_env_kv ADMIN_USER_IDS "$ADMIN_IN" overwrite
  fi
fi

chown "$RUN_USER:$RUN_GROUP" "$ENV_FILE"
chmod 0600 "$ENV_FILE"

echo "== Validating Grabbit configuration =="
run_as_user "$PY_BIN" -c "from app.config import Settings; Settings().validate_for_startup()"

UNIT_FILE="/etc/systemd/system/grabbit-bot.service"
cat > "$UNIT_FILE" <<EOF
[Unit]
Description=Grabbit Telegram Media Downloader Bot
After=network-online.target postgresql.service telegram-bot-api.service
Wants=network-online.target postgresql.service

[Service]
Type=simple
User=${RUN_USER}
Group=${RUN_GROUP}
WorkingDirectory=${REPO_DIR}
Environment=PATH=${RUN_HOME}/.local/bin:/usr/local/bin:/usr/bin:/bin
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONDONTWRITEBYTECODE=1
ExecStart="${PY_BIN}" -m app.main
Restart=on-failure
RestartSec=5
TimeoutStopSec=35
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ReadWritePaths="${REPO_DIR}/data" "${REPO_DIR}/tmp"
MemoryMax=6G
TasksMax=1024

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable grabbit-bot
systemctl restart grabbit-bot

echo
echo "Done! Grabbit service status:"
systemctl --no-pager --full status grabbit-bot || true
echo
echo "Useful commands:"
echo "  sudo journalctl -u grabbit-bot -f                              # live logs"
echo "  sudo systemctl restart grabbit-bot                             # restart bot"
echo "  sudo systemctl stop grabbit-bot                                # stop bot"
echo "  cd ${REPO_DIR} && sudo -u ${RUN_USER} ${PY_BIN} -m app.healthcheck"
