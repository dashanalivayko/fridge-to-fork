#!/usr/bin/env bash
# Start the whole app for a demo: API (detector, recipes, assistant) + built frontend on http://localhost:4173.
# Usage: bash scripts/demo.sh        stop: bash scripts/demo.sh stop
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOGS="$ROOT/scripts/logs"
mkdir -p "$LOGS"
export PATH="$HOME/.local/node/bin:$PATH"

stop() {
  for f in "$LOGS"/*.pid; do
    [ -e "$f" ] || continue
    kill -- "-$(cat "$f")" 2>/dev/null || kill "$(cat "$f")" 2>/dev/null || true   # whole process group
    rm -f "$f"
  done
}

if [ "${1:-}" = "stop" ]; then stop; echo "stopped"; exit 0; fi
stop

cd "$ROOT/backend"
HF_HUB_OFFLINE=1 setsid nohup "$ROOT/.venv/bin/uvicorn" app.main:app --port 8000 > "$LOGS/api.log" 2>&1 &
echo $! > "$LOGS/api.pid"

cd "$ROOT/frontend"
[ -d dist ] || npm run build
setsid nohup npx vite preview --host 0.0.0.0 --port 4173 > "$LOGS/web.log" 2>&1 &
echo $! > "$LOGS/web.pid"

printf "waiting for the API"
until curl -s localhost:8000/health > /dev/null; do printf "."; sleep 2; done
echo " ok"

# warm up the assistant: the first request loads bge-m3 and Qwen (~1 min), so do it before the audience does
echo "loading the assistant model..."
curl -s -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message":"что-нибудь на ужин","products":["egg","tomato","onion"]}' > /dev/null || true

echo "ready: http://localhost:4173"
