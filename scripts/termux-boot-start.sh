#!/data/data/com.termux/files/usr/bin/bash
# Termux:Boot hook: copy or symlink this file to ~/.termux/boot/chatbot.sh
# It starts the backend automatically after the phone boots.
set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/Data-Mining-Chatbot}"
PORT="${PORT:-7860}"
LOG_DIR="${LOG_DIR:-$HOME}"

cd "$REPO_DIR"

# Shell environment files are not loaded for Termux:Boot hooks.
if [ -f "$HOME/.chatbot-env" ]; then
    # shellcheck disable=SC1090,SC1091
    source "$HOME/.chatbot-env"
fi

if [ -z "${GEMINI_API_KEY:-}" ]; then
    echo "GEMINI_API_KEY is not set; create ~/.chatbot-env" > "$LOG_DIR/chatbot-boot.log"
    exit 1
fi

# Wait for Wi-Fi or mobile data.
for _ in $(seq 1 60); do
    if ping -c 1 -W 2 1.1.1.1 >/dev/null 2>&1; then
        break
    fi
    sleep 2
done

termux-wake-lock 2>/dev/null || true

if [ -d ".venv" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

# Do not start a duplicate server if the hook runs twice.
if ! pgrep -f "python app.py" >/dev/null 2>&1; then
    nohup env PORT="$PORT" PYTHONUNBUFFERED=1 python app.py \
        > "$LOG_DIR/chatbot-backend.log" 2>&1 &
fi

# A public tunnel is optional. Set START_TUNNEL=false to skip it.
if [ "${START_TUNNEL:-true}" = "true" ] && command -v cloudflared >/dev/null 2>&1; then
    if ! pgrep -f "cloudflared tunnel" >/dev/null 2>&1; then
        nohup cloudflared tunnel --url "http://localhost:$PORT" \
            > "$LOG_DIR/chatbot-tunnel.log" 2>&1 &
    fi
fi

echo "Chatbot boot script finished. Logs: $LOG_DIR/chatbot-backend.log" \
    >> "$LOG_DIR/chatbot-boot.log"
