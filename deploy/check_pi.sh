#!/usr/bin/env bash
# CrackGauge — Raspberry Pi 5 Environment Verification Script
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/venv"

if [[ -f "${VENV_DIR}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
else
  echo "[ERROR] Virtual environment not found at ${VENV_DIR}. Run deploy/setup_pi.sh first." >&2
  exit 1
fi

python - <<'PY'
import platform
import sys

print(f"Python   : {platform.python_version()} ({platform.machine()})")
print(f"Platform : {platform.platform()}")

required = [
    ("cv2", "opencv-python-headless"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("skimage", "scikit-image"),
    ("PIL", "Pillow"),
    ("reportlab", "reportlab"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("argon2", "argon2-cffi"),
]

missing = []
for mod, pkg in required:
    try:
        __import__(mod)
    except Exception as exc:
        missing.append((pkg, str(exc)))

if missing:
    for pkg, err in missing:
        print(f"[ERROR] Missing/broken package '{pkg}': {err}", file=sys.stderr)
    sys.exit(1)

import cv2
print(f"OpenCV   : {cv2.__version__}")
if not hasattr(cv2, "aruco"):
    print("[ERROR] cv2.aruco is NOT available in this OpenCV build.", file=sys.stderr)
    sys.exit(1)
print("ArUco    : available")
print("[OK] All Raspberry Pi runtime checks passed.")
PY
