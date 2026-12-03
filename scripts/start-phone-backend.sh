#!/data/data/com.termux/files/usr/bin/bash
# Start the chatbot backend inside Termux and keep Android awake.
# Usage: bash scripts/start-phone-backend.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if [ -z "${GEMINI_API_KEY:-}" ]; then
    echo "GEMINI_API_KEY is not set."
    echo "Run: export GEMINI_API_KEY='your-real-key'"
    echo "Or add that line to ~/.bashrc"
    exit 1
fi

# Keep the CPU awake while the server is running.
termux-wake-lock 2>/dev/null || echo "termux-wake-lock unavailable (install Termux:API)."

if [ ! -d ".venv" ]; then
    python -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

export PORT="${PORT:-7860}"
export PYTHONUNBUFFERED=1

echo "Backend starting at http://127.0.0.1:${PORT}"
echo "For public access run: cloudflared tunnel --url http://localhost:${PORT}"
exec python app.py
