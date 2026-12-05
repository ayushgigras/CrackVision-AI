# CrackGauge â€” Raspberry Pi 5 Deployment Guide

**Target Hardware & OS:**
- Raspberry Pi 5 (ARM64 / `aarch64`)
- Raspberry Pi OS 64-bit (Debian 13 Trixie)
- Python `3.13.5`
- 16 GB microSD card
- SSH target: `<pi-username>@<pi-hostname>.local` (replace with your Raspberry Pi username and hostname)

**Architecture:**
- **Laptop / Mobile Browser:** Captures crack images and displays the React dashboard.
- **Raspberry Pi 5:** Runs FastAPI, OpenCV (headless), Frangi segmentation, measurement, ArUco calibration, ACI 224R-01 consequence assessment, SQLite (`data/crackgauge.db`), and PDF/CSV generation.
- **No Pi Camera or GPIO hardware is required.**

> [!IMPORTANT]
> Keep the Raspberry Pi backend on your trusted **local area network (LAN) only**. Do **not** forward port `8000` to the public internet without adding authentication and TLS.
>
> **Local HTTP Security Limitations:** When served over plain HTTP (`http://<pi-hostname>.local` or a standalone hotspot without HTTPS/TLS), session cookies are transmitted without TLS encryption (`CRACKGAUGE_COOKIE_SECURE=0`), making traffic vulnerable to passive eavesdropping on untrusted networks. Use a dedicated offline hotspot/trusted LAN, strong local passwords, or terminate TLS at Nginx if deploying over shared networks.

---

## 1. Windows-to-Pi File Transfer Procedure (PowerShell)

Do **not** copy `venv/`, `node_modules/`, `.git/`, `__pycache__/`, `data/outputs/`, personal `data/crackgauge.db`, or `.env` files to the Raspberry Pi.

Run these commands from the repository root in **Windows PowerShell**:

```powershell
# 1. Create a clean staging folder with only required runtime files
$Stage = "$env:TEMP\CrackGauge_Pi_Stage"
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Path $Stage | Out-Null

# Copy backend source, deployment scripts, sample images, and Pi requirements
Copy-Item -Recurse -Path .\src, .\deploy -Destination $Stage
Copy-Item -Path .\requirements-pi.txt -Destination $Stage
New-Item -ItemType Directory -Path "$Stage\data\sample_images", "$Stage\tools" | Out-Null
Copy-Item -Path .\data\sample_images\crack_synthetic_01.jpg -Destination "$Stage\data\sample_images\"
Copy-Item -Path .\tools\smoke_test_pi_backend.py -Destination "$Stage\tools\"

# Remove any Python caches from staged tree
Get-ChildItem -Path $Stage -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

# 2. Transfer staged directory to Raspberry Pi via SCP
scp -r "$Stage\*" <pi-username>@<pi-hostname>.local:~/CrackGauge/

# 3. Clean up local staging folder
Remove-Item -Recurse -Force $Stage
```

*(If `~/CrackGauge` does not exist yet on the Pi, run `ssh <pi-username>@<pi-hostname>.local "mkdir -p ~/CrackGauge"` first.)*

---

## 2. Initial Raspberry Pi Setup & Verification (SSH)

```bash
ssh <pi-username>@<pi-hostname>.local
cd ~/CrackGauge
chmod +x deploy/*.sh
bash deploy/setup_pi.sh
```

`deploy/setup_pi.sh` will:
1. Create an isolated Linux virtual environment at `~/CrackGauge/venv`.
2. Install runtime-only ARM64 packages from `requirements-pi.txt` (`opencv-python-headless`, `numpy`, `scipy`, `scikit-image`, `Pillow`, `reportlab`, `fastapi`, `uvicorn[standard]`, `python-multipart`, `python-dotenv`, `argon2-cffi`).
3. Run `deploy/check_pi.sh` to verify Python, OpenCV, `cv2.aruco`, `argon2-cffi`, and all required imports.

### Upgrading an Existing Raspberry Pi Installation

Before upgrading an existing Pi deployment (while still connected to the internet or using cached wheels):

```bash
# 1. Back up the existing SQLite database before upgrading
cp ~/CrackGauge/data/crackgauge.db ~/crackgauge_backup_$(date +%Y%m%d_%H%M%S).db

# 2. Install new offline authentication dependency (argon2-cffi)
source ~/CrackGauge/venv/bin/activate
pip install -r ~/CrackGauge/requirements-pi.txt
bash ~/CrackGauge/deploy/check_pi.sh

# 3. Restart the service (runs non-destructive SQLite migration automatically on startup)
sudo systemctl restart crackgauge
```

The non-destructive migration creates `users` and `sessions` tables and adds `analyses.user_id`, keeping legacy records preserved in SQLite without exposing them to newly registered user accounts.

### Fallback if `opencv-python-headless==4.12.0.88` has no Python 3.13 ARM64 wheel

If `pip install -r requirements-pi.txt` fails compiling OpenCV from source on the 16 GB SD card:

```bash
sudo apt update && sudo apt install -y python3-opencv
rm -rf ~/CrackGauge/venv
python3 -m venv --system-site-packages ~/CrackGauge/venv
source ~/CrackGauge/venv/bin/activate
grep -v "^opencv-python-headless" requirements-pi.txt > /tmp/reqs-no-cv.txt
pip install -r /tmp/reqs-no-cv.txt
bash deploy/check_pi.sh
```

---

## 3. Running the Backend Manually & Smoke Testing

On the Raspberry Pi (over SSH):

```bash
cd ~/CrackGauge
bash deploy/start_backend.sh
```

This starts Uvicorn on `0.0.0.0:8000` with `--workers 1` and **no** `--reload`.

From your **Windows laptop** (at the repository root), run the end-to-end smoke test against the Pi:

```powershell
.\venv\Scripts\python.exe tools\smoke_test_pi_backend.py --base-url http://<pi-hostname>.local:8000
```

Expected output confirms `/api/health` (`hostname`, `aarch64`, `opencv_version`, `aruco_available=True`), crack analysis, SQLite history persistence, PDF export, and CSV export are all executed on the Raspberry Pi.

---

## 4. Optional `systemd` Service (After Manual Test Succeeds)

```bash
sudo cp ~/CrackGauge/deploy/crackgauge.service /etc/systemd/system/crackgauge.service
sudo systemctl daemon-reload
sudo systemctl enable --now crackgauge
sudo systemctl status crackgauge
```

View logs:
```bash
journalctl -u crackgauge -f
```

---

## 5. Frontend Integration & Camera Modes

Copy `frontend/.env.example` to `frontend/.env` as needed:

| Mode | Frontend Config | Backend Config | Camera Support |
|---|---|---|---|
| **Laptop Dev â†’ Pi (Recommended)** | `VITE_API_BASE_URL=` (blank) + `$env:VITE_PROXY_TARGET="http://<pi-hostname>.local:8000"; npm.cmd run dev` | Standard `deploy/start_backend.sh` | **Live `getUserMedia` webcam works** (`localhost` is a secure context) |
| **Local Laptop Only (Fallback)** | `VITE_API_BASE_URL=` (blank) | Local `uvicorn src.api:app --port 8000` | **Live `getUserMedia` webcam works** |
| **Direct LAN Cross-Origin** | `VITE_API_BASE_URL=http://<pi-hostname>.local:8000` | `CRACKGAUGE_CORS_ORIGINS="http://<LAPTOP_IP>:5173"` | `localhost` only; mobile over HTTP uses file/camera upload fallback |

### Mobile Live Camera Note (HTTPS Requirement)
Modern mobile browsers require **HTTPS** (or `localhost`) for `navigator.mediaDevices.getUserMedia()`. When accessing the dashboard from a phone over plain LAN HTTP (`http://<laptop-ip>:5173`), CrackGauge automatically falls back to the native mobile camera capture input (`<input type="file" accept="image/*" capture="environment">`) and device gallery upload.


