#!/usr/bin/env bash
# Start the sow-v1.1 console.
#
# Uses .venv when one is present (that is how the server runs it) and the ambient
# python3 otherwise, so the same entrypoint works for a local checkout and a deploy.
#
# Environment:
#   HOST / PORT           bind address (default 0.0.0.0:8080)
#   SOW_DATA_DIR          where the database, secret.key and checkpoints live
#   SOW_POLL_INTERVAL     orchestrator period in seconds (default 600)
#   SOW_SECURE_COOKIE=1   set this behind TLS
set -euo pipefail
cd "$(dirname "$0")"

PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python

exec "$PY" -m uvicorn app.main:app \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-8080}" \
  --workers 1 --proxy-headers --forwarded-allow-ips "${FORWARDED_ALLOW_IPS:-*}"
