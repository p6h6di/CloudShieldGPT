#!/usr/bin/env bash
# CloudShieldGPT++ console: the FastAPI pipeline service plus the Next.js UI.
#
#   bash scripts/run_ui.sh            # dev mode, hot reload  → http://localhost:3000
#   bash scripts/run_ui.sh --prod     # production build, then serve
#
# The API loads the corpus and every model before it answers, which takes a
# minute or two; the console shows OFFLINE until then and reconnects itself.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
API_PORT=${API_PORT:-8088}
WEB_PORT=${WEB_PORT:-3000}
MODE=${1:-}

if [[ ! -x "$PY" ]]; then
  echo "error: $PY not found — create the venv first (see README)." >&2
  exit 1
fi
if [[ ! -d web/node_modules ]]; then
  echo ">> installing web dependencies"
  (cd web && npm install)
fi

cleanup() {
  [[ -n "${API_PID:-}" ]] && kill "$API_PID" 2>/dev/null || true
  [[ -n "${WEB_PID:-}" ]] && kill "$WEB_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo ">> pipeline service on :$API_PORT"
$PY -m cloudshield.api.server --port "$API_PORT" &
API_PID=$!

export NEXT_PUBLIC_API_BASE="http://127.0.0.1:$API_PORT"
if [[ "$MODE" == "--prod" ]]; then
  echo ">> building the console"
  (cd web && npm run build)
  echo ">> console on :$WEB_PORT (production)"
  (cd web && npm run start -- --port "$WEB_PORT") &
else
  echo ">> console on :$WEB_PORT (dev)"
  (cd web && npm run dev -- --port "$WEB_PORT") &
fi
WEB_PID=$!

echo
echo "   landing   http://localhost:$WEB_PORT"
echo "   console   http://localhost:$WEB_PORT/console"
echo "   assistant http://localhost:$WEB_PORT/assistant"
echo "   api docs  http://localhost:$API_PORT/docs"
if [[ -z "${GEMINI_API_KEY:-}${GOOGLE_API_KEY:-}" ]]; then
  echo
  echo "   note: GEMINI_API_KEY is not set — the agents fall back to the offline"
  echo "         reasoner and /assistant reports itself unavailable."
fi
echo "   ctrl-c stops both"
wait -n "$API_PID" "$WEB_PID"
