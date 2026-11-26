#!/usr/bin/env bash
# CrackGauge — Production LAN Backend Launcher (no --reload, 1 worker for Pi 5)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/venv"

HOST="${CRACKGAUGE_HOST:-0.0.0.0}"
PORT="${CRACKGAUGE_PORT:-8000}"
WORKERS="${CRACKGAUGE_WORKERS:-1}"

if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  echo "[ERROR] Virtual environment not found at ${VENV_DIR}. Run deploy/setup_pi.sh first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

cd "${PROJECT_DIR}"

echo "[INFO] Starting CrackGauge API on ${HOST}:${PORT} (workers=${WORKERS}, CORS=${CRACKGAUGE_CORS_ORIGINS:-*})..."
exec python -m uvicorn src.api:app \
  --host "${HOST}" \
  --port "${PORT}" \
  --workers "${WORKERS}" \
  --log-level info
