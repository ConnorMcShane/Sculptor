#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$ROOT/.runtime/server.pid"
if [[ ! -f "$PID_FILE" ]]; then
  printf 'Pixal3D Studio is not running.\n'
  exit 0
fi

SERVER_PID="$(<"$PID_FILE")"
if kill -0 "$SERVER_PID" 2>/dev/null; then
  SERVER_COMMAND="$(ps -p "$SERVER_PID" -o command= 2>/dev/null || true)"
  if [[ "$SERVER_COMMAND" != *"uvicorn backend.main:app"* ]]; then
    printf 'Refusing to stop PID %s because it is not the Pixal3D Studio server.\n' "$SERVER_PID" >&2
    exit 1
  fi
  kill "$SERVER_PID"
  printf 'Stopped Pixal3D Studio (PID %s).\n' "$SERVER_PID"
else
  printf 'Studio process already stopped.\n'
fi
rm -f "$PID_FILE"