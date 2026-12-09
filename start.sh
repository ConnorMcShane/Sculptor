#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  printf 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/\n' >&2
  exit 1
fi
if ! command -v npm >/dev/null 2>&1; then
  printf 'Install Node.js 20.19+ or 22.12+ to build the local interface.\n' >&2
  exit 1
fi
if ! command -v lsof >/dev/null 2>&1; then
  printf 'lsof is required to select an available local port.\n' >&2
  exit 1
fi

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  uv venv "$ROOT/.venv" --python 3.12
fi
uv pip install --python "$ROOT/.venv/bin/python" -r "$ROOT/backend/requirements.txt"

if [[ ! -d "$ROOT/frontend/node_modules" ]]; then
  npm --prefix "$ROOT/frontend" ci --no-audit --no-fund
fi
npm --prefix "$ROOT/frontend" run build

mkdir -p "$ROOT/.runtime"
PID_FILE="$ROOT/.runtime/server.pid"
if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(<"$PID_FILE")"
  if kill -0 "$OLD_PID" 2>/dev/null; then
    OLD_COMMAND="$(ps -p "$OLD_PID" -o command= 2>/dev/null || true)"
    if [[ "$OLD_COMMAND" == *"uvicorn backend.main:app"* ]]; then
      printf 'Studio is already running at http://localhost:%s\n' "${PORT:-8000}"
      exit 0
    fi
  fi
  rm -f "$PID_FILE"
fi

PORT="${PORT:-8000}"
for _ in {0..10}; do
  if ! lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    break
  fi
  PORT=$((PORT + 1))
done
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  printf 'No free local port found between 8000 and 8010.\n' >&2
  exit 1
fi

nohup env \
  PIXAL3D_STUDIO_HOME="${PIXAL3D_STUDIO_HOME:-$HOME/Library/Application Support/Pixal3D Studio}" \
  "$ROOT/.venv/bin/python" -m uvicorn backend.main:app \
  --host 127.0.0.1 --port "$PORT" \
  > "$ROOT/.runtime/server.log" 2>&1 < /dev/null &
SERVER_PID=$!
printf '%s\n' "$SERVER_PID" > "$PID_FILE"

if curl --fail --silent --show-error --retry 8 --retry-connrefused --retry-delay 1 \
  --max-time 2 "http://127.0.0.1:$PORT/" >/dev/null; then
  printf 'Pixal3D Studio is ready at http://localhost:%s\n' "$PORT"
  printf 'Logs: %s/.runtime/server.log\n' "$ROOT"
else
  printf 'Studio process started, but did not answer yet. Check %s/.runtime/server.log\n' "$ROOT" >&2
  exit 1
fi