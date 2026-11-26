#!/usr/bin/env bash
# CrackGauge — Raspberry Pi 5 Initial Setup Script (ARM64 / Debian 13 Trixie)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=== CrackGauge Raspberry Pi Setup ==="
echo "User       : $(id -un)"
echo "Project dir: ${PROJECT_DIR}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[ERROR] ${PYTHON_BIN} not found. Install Python 3 before continuing." >&2
  exit 1
fi

PY_VER="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
ARCH="$(uname -m)"
echo "Python     : ${PY_VER}"
echo "Arch       : ${ARCH}"

if [[ "${ARCH}" != "aarch64" && "${ARCH}" != "arm64" ]]; then
  echo "[WARN] Expected ARM64 (aarch64), detected '${ARCH}'. Proceeding anyway."
fi

if [[ ! -f "${PROJECT_DIR}/requirements-pi.txt" ]]; then
  echo "[ERROR] Missing ${PROJECT_DIR}/requirements-pi.txt" >&2
  exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[INFO] Creating virtual environment at ${VENV_DIR}..."
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
else
  echo "[INFO] Reusing existing virtual environment at ${VENV_DIR}."
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "[INFO] Upgrading pip..."
python -m pip install --upgrade pip

echo "[INFO] Installing Raspberry Pi runtime dependencies..."
if ! pip install -r "${PROJECT_DIR}/requirements-pi.txt"; then
  echo "[ERROR] pip install failed. If opencv-python-headless wheel is unavailable for Python ${PY_VER} on ${ARCH}," >&2
  echo "        see DEPLOYMENT_PI.md for the Debian python3-opencv fallback." >&2
  exit 1
fi

mkdir -p "${PROJECT_DIR}/data"

echo "[INFO] Running environment verification..."
bash "${SCRIPT_DIR}/check_pi.sh"

echo "[OK] CrackGauge setup complete. Start the server with: bash deploy/start_backend.sh"
