# CrackGauge

**Explainable Computer Vision System for Structural Concrete Crack Detection, Geometric Measurement, Calibration, and Bilingual Field Reporting**

CrackGauge is a deterministic, non-deep-learning computer vision application for detecting, segmenting, measuring, and documenting surface cracks in concrete structures. It combines multi-scale Hessian ridge filtering, topological skeletonization, Euclidean distance transforms, ArUco planar perspective calibration, ACI 224R-01 / IS 456 serviceability consequence assessment, SQLite inspection history, and bilingual (English / Hindi) Simple and Engineer workflows.

---

## 1. Problem Statement

Surface cracking is a primary early indicator of distress in concrete infrastructure (buildings, bridges, pavements, and retaining walls). Conventional manual inspection with crack comparators, feeler gauges, or rulers suffers from:
- **Inspector subjectivity and poor repeatability** across varying lighting and surface textures.
- **Difficulty measuring irregular, branching, or discontinuous fissures** along true curve paths.
- **Lack of standardized digital records** linking calibrated physical dimensions, environmental exposure conditions, and longitudinal history.
- **Language and technical barriers** on construction sites where labourers, site supervisors, and civil engineers need different levels of detail from the same inspection tool.

---

## 2. Project Objectives

1. **Deterministic Crack Segmentation:** Isolate concrete surface cracks without GPU hardware or large labeled deep-learning datasets, supporting multiple selectable segmentation profiles.
2. **Accurate Geometric Quantification:** Measure crack width (maximum, mean, median, interior, and junction-excluded metrics), continuous curve length with direction-aware gap bridging, and dominant PCA orientation.
3. **Physical Scale Calibration:** Convert pixel measurements to millimetres using direct scale input, known reference lengths, or automated ArUco fiducial marker detection with planar perspective rectification.
4. **Accessible Bilingual Field Interface:** Provide a mobile-friendly React dashboard supporting **English** and **Hindi**, with **Simple Mode** for site workers and **Engineer Mode** for technical users.
5. **Traceable Reporting & Persistence:** Store inspections in SQLite and export Simple and Engineer PDF reports and CSV datasets.
6. **Edge Deployment Readiness:** Prepare lightweight headless deployment scripts for a Raspberry Pi 5 (ARM64) backend accessed over LAN by laptop or mobile browsers.

---

## 3. Key Features

- **6 Selectable Segmentation Profiles:** `baseline`, `adaptive_recovery`, `guided_recovery`, `hysteresis_recovery`, `hybrid_recovery`, and `multiscale_fusion` (Multi-Scale Crack Detection: dual-branch bilateral + multiscale Frangi narrow branch fused with macro-background wide-opening branch and conservative component morphology flags).
- **Robust Width Profiling:** Zhang-Suen medial axis skeletonization paired with $L_2$ Euclidean distance transform (`width = 2 × distance`), including junction-excluded maximum width and interior mean/median width.
- **Direction-Aware Skeleton Gap Bridging:** Connects collinear fragmented crack segments without merging parallel cracks into a single blob, reporting both observed skeleton length and reconstructed gap length.
- **PCA Orientation Analysis:** Computes dominant crack angle ($0^\circ\text{–}180^\circ$) and classifies cracks as Horizontal, Vertical, or Diagonal.
- **ArUco Calibration & Planar Rectification:** Detects `DICT_4X4_50` (and other supported OpenCV ArUco dictionaries) fiducial markers, estimates mm/px scale, and applies homography rectification for tilted camera views.
- **Serviceability Consequence Assessment:** Evaluates water ingress, reinforcement corrosion, and progressive deterioration context against ACI 224R-01 / IS 456 tolerable width guidelines for `dry_interior`, `humid_outdoor`, `marine_chemical`, `water_retaining`, or `unknown` exposure.
- **Dual-Mode Bilingual UI:** Simple Mode and Engineer Mode in both English (`en`) and Hindi (`hi`).
- **Browser Webcam & File Upload:** Live `getUserMedia` camera capture with clean stream release, plus drag-and-drop / gallery image upload.
- **Persistent SQLite History & Exports:** Stores inspection records in `data/crackgauge.db` (WAL mode) with single-record PDF/CSV downloads and combined history CSV export.

---

## 4. Simple Mode vs. Engineer Mode

| Aspect | Simple Mode | Engineer Mode |
|---|---|---|
| **Intended Users** | Construction labourers & site supervisors | Civil / structural engineers & researchers |
| **Visual Complexity** | Guided 3-step workflow with large tap targets | Full parameter controls, diagnostic tabs, and telemetry |
| **Measurements Shown** | Prominent Maximum Width and Estimated Total Length cards (in `mm` if calibrated, or `px` with clear pixel-scale explanation) | Full statistics: interior mean/median width, junction-excluded max width, observed vs. bridged gap length, PCA angle, coverage, component count |
| **Calibration Input** | Guided ArUco 50 mm marker placement card | Direct `mm/px`, reference length ratio (`mm`/`px`), ArUco dictionary & marker size, planar rectification toggle |
| **Segmentation Controls** | Uses safe default profile automatically | Selectable profile (`baseline`, `adaptive_recovery`, `guided_recovery`, `hysteresis_recovery`, `hybrid_recovery`, `multiscale_fusion`), binarisation, fusion, min area |
| **PDF Report (`report_mode`)** | 1-page action-focused summary (`simple`) with ArUco retake guidance when uncalibrated | 2-page technical report (`engineer`) with measurement & diagnostic tables, engineering assessment, recommendations, limitations, and cited standards |

Mode switching preserves the active image and inspection result in memory without data loss.

---

## 5. Hindi and English Language Support

CrackGauge includes a built-in client-side translation dictionary (`frontend/src/i18n/translations.js`) supporting instant switching between **English (`en`)** and **Hindi (`hi`)**:
- Translates headings, step instructions, camera/upload controls, calibration explanations, exposure conditions, severity/risk labels, measurement cards, safety disclaimers, and history drawer labels.
- Preserves technical units (`mm`, `px`, `°`) and consistent meaning across both Simple and Engineer modes.

---

## 6. System Architecture

```mermaid
flowchart TD
    UI["React 19 + Vite Dashboard\n(Simple / Engineer Modes, EN / HI,\nWebcam & Image Upload)"]
    Proxy["Vite Dev Proxy / LAN HTTP\n(/api/*)"]
    API["FastAPI REST Service\n(src/api.py)"]
    Service["Headless Pipeline Service\n(src/pipeline_service.py)"]
    Pre["1. Preprocessing\n(src/preprocessing.py)"]
    Seg["2. Segmentation\n(src/segmentation.py)"]
    Cal["3. Calibration & Rectification\n(src/calibration.py)"]
    Meas["4. Geometric Measurement\n(src/measurement.py)"]
    Cons["5. Consequence Assessment\n(src/consequences.py)"]
    DB["SQLite History Store\n(src/db.py -> data/crackgauge.db)"]
    Rep["PDF & CSV Reporting\n(src/report.py)"]

    UI --> Proxy --> API
    API --> Service
    Service --> Pre --> Seg --> Cal --> Meas --> Cons
    API --> DB
    API --> Rep
    DB --> Rep
```

---

## 7. Computer Vision & Measurement Methodology

### 7.1 Computer Vision Pipeline
1. **Preprocessing (`src/preprocessing.py`):** Grayscale conversion, $9\times 9$ Gaussian smoothing, CLAHE local contrast enhancement (`clipLimit=3.0`, `tileGridSize=8x8`), locally adaptive Gaussian thresholding (`blockSize=21`, `C=5`), and morphological opening/closing.
2. **Segmentation (`src/segmentation.py`):**
   - `baseline`: Multi-scale Frangi Hessian ridge filter ($\sigma \in \{1, 2, 3, 4\}$) with Otsu or cutoff thresholding and connected-component area filtering.
   - `adaptive_recovery`: Cleaned CLAHE adaptive threshold mask for faint or low-contrast cracks.
   - `guided_recovery`: Preserves Frangi ridge detections as seeds and recovers overlapping adaptive components.
   - `hysteresis_recovery`: Dual-threshold hysteresis on normalized Frangi response with optional shape elongation filtering.
   - `hybrid_recovery`: Combines multi-scale ridge and adaptive cues to recover wider crack interiors without splitting wide cracks into two edge ridges.
   - `multiscale_fusion`: Dual-branch segmentation combining edge-preserving bilateral smoothing, mild CLAHE, multiscale Frangi ($\sigma \in \{1, 2, 3, 5, 8\}$) with contrast-gated hysteresis (narrow branch) and macro-background relative darkness deficit segmentation (wide branch), paired with conservative heuristic component morphology flags (`linear_crack_like`, `wide_crack_like`, `possible_cavity_or_spalling`, `ambiguous_surface_feature`).

### 7.2 Width, Length, and Orientation Methodology
- **Width (`src/measurement.py`):** Computes the Zhang-Suen medial axis skeleton and $L_2$ Euclidean distance transform (`cv2.distanceTransform`). Local crack width at each skeleton pixel is $w = 2 \times d$. To reduce branch-junction inflation and boundary quantization noise, CrackGauge also reports `interior_mean_width_px`, `interior_median_width_px`, and `junction_excluded_max_width_px`.
- **Direction-Aware Skeleton Gap Bridging:** Instead of isotropic morphological closing (which merges nearby parallel cracks and collapses their length), endpoint tangents are estimated on disconnected skeleton components and bridged only when endpoints are within distance and angular alignment thresholds. Reports `observed_length_px`, `reconstructed_gap_px`, and total `length_px`.
- **Orientation:** Principal Component Analysis (`cv2.PCACompute2`) over segmented crack pixel coordinates yields the dominant orientation angle ($0^\circ\text{–}180^\circ$) and category (`Horizontal`, `Vertical`, or `Diagonal`).

### 7.3 ArUco Calibration & Planar Perspective Correction
- `src/calibration.py` supports direct `mm_per_pixel`, reference object ratio (`reference_length_mm / reference_length_px`), and automated ArUco fiducial marker detection (`detect_aruco_calibration`).
- When a tilted ArUco marker is detected and planar rectification is enabled, `compute_planar_rectification_homography` and `rectify_planar_region` warp the image plane using the marker's 4 corners before measurement, reducing perspective scale distortion and reporting `calibration_quality` and `perspective_tilt_ratio`.

---

## 8. Technology Stack

| Layer | Technologies & Verified Versions |
|---|---|
| **Backend Runtime** | Python `3.10+` (developed/tested on Python `3.13`) |
| **Computer Vision** | `opencv-python==4.12.0.88` (or `opencv-python-headless==4.12.0.88` on Pi), `numpy>=2.0.0`, `scikit-image>=0.26.0`, `scipy>=1.16.0`, `Pillow>=11.0.0` |
| **Web API** | `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `python-multipart>=0.0.9`, `python-dotenv>=1.0.0` |
| **Reporting & Persistence** | `reportlab>=4.4.0`, SQLite 3 (stdlib `sqlite3`, WAL mode) |
| **Data & CLI Visualization** | `matplotlib>=3.10.0`, `pandas>=2.3.0`, `tqdm>=4.60.0` |
| **Frontend Dashboard** | `react ^19.2.8`, `react-dom ^19.2.8`, `vite ^8.3.0`, `@vitejs/plugin-react ^6.1.1`, `oxlint ^1.81.0` |
| **Testing** | `pytest>=8.0.0`, `httpx>=0.27.0` |

---

## 9. Repository Structure

```text
CrackGauge/
├── src/
│   ├── __init__.py                     # Package version (__version__ = "0.1.0")
│   ├── preprocessing.py                # Grayscale, Gaussian blur, CLAHE, adaptive thresholding
│   ├── segmentation.py                 # Frangi ridge filtering & 5 segmentation profiles
│   ├── measurement.py                  # Skeletonization, width stats, direction-aware gap bridging, PCA
│   ├── calibration.py                  # Direct, reference, and ArUco planar rectification
│   ├── consequences.py                 # ACI 224R-01 / IS 456 serviceability consequence evaluation
│   ├── pipeline_service.py             # Headless in-memory pipeline orchestration
│   ├── db.py                           # SQLite WAL persistence for inspection history
│   ├── report.py                       # Simple & Engineer PDF reports + CSV generation
│   ├── api.py                          # FastAPI REST endpoints
│   ├── validation.py                   # Confusion matrix, IoU, Dice, MAE, RMSE metrics
│   ├── download_samples.py             # Sample concrete image downloader
│   └── generate_synthetic_samples.py   # Synthetic crack test image generator
├── frontend/
│   ├── .env.example                    # Frontend environment configuration template
│   ├── .oxlintrc.json                  # Oxlint configuration
│   ├── index.html                      # Application HTML entry point
│   ├── package.json                    # React 19 + Vite 8 dependencies & scripts
│   ├── package-lock.json               # Locked frontend dependency tree
│   ├── vite.config.js                  # Vite dev server & /api proxy configuration
│   └── src/
│       ├── App.jsx                     # Root state, mode/language switching, API integration
│       ├── index.css                   # Responsive accessible industrial theme
│       ├── main.jsx                    # React mount point
│       ├── i18n/translations.js        # English & Hindi translation strings
│       └── components/                 # Modular UI (AppHeader, HomeScreen, CameraCapture,
│                                       # ImagePreview, ProcessingScreen, SimpleResults,
│                                       # EngineerResults, InspectionHistory, ReferenceCardGuide,
│                                       # SafetyNotice, ModeSwitcher, LanguageSwitcher, BackendDiagnostics)
├── deploy/
│   ├── setup_pi.sh                     # Raspberry Pi 5 venv & dependency installer
│   ├── check_pi.sh                     # ARM64 OpenCV & ArUco runtime verifier
│   ├── start_backend.sh                # Single-worker Uvicorn startup script
│   └── crackgauge.service              # Systemd unit template for Raspberry Pi
├── tests/                              # Automated pytest suite (13 test modules, 204 tests)
├── tools/                              # CLI evaluation, annotation, ArUco generator, Pi smoke test
├── data/
│   ├── calibration/                    # ArUco calibration marker images
│   ├── ground_truth/                   # Ground-truth binary mask (00001_mask.png)
│   ├── real_images/                    # 19 concrete surface patches (00001.jpg - 00062.jpg)
│   ├── sample_images/                  # Sample crack images
│   └── outputs/                        # [Gitignored] Pipeline & benchmark outputs
├── docs/                               # Annotation guideline & engineering validation
│   ├── assets/                         # Clean product demonstration screenshots
│   └── validation/                     # Tracked Phase 2, Phase 3 & multiscale_fusion benchmarks
├── main.py                             # CLI entry point for single-image & batch processing
├── requirements.txt                    # Standard Python dependencies
├── requirements-dev.txt                # Development & test dependencies
├── requirements-pi.txt                 # Headless ARM64 Raspberry Pi runtime dependencies
├── DEPLOYMENT_PI.md                    # Raspberry Pi 5 deployment & verification guide
├── docs/validation/PHASE2_SCIENTIFIC_VALIDATION_REPORT.md  # Phase 2 synthetic & single-image validation report
└── README.md                           # Project documentation
```

---

## 10. Windows Installation & Startup

### Prerequisites
- **Python:** 3.10 to 3.13
- **Node.js:** 18+ and **npm**
- **Git**

### 1. Clone and Create Virtual Environment
```powershell
git clone https://github.com/ayushgigras/CrackVision-AI.git
cd CrackGauge

python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

### 2. Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

### 3. Start Backend and Frontend Servers
Terminal 1 (FastAPI backend on `http://127.0.0.1:8000`):
```powershell
.\venv\Scripts\python.exe -m uvicorn src.api:app --reload --port 8000
```
- Swagger UI: `http://127.0.0.1:8000/api/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

Terminal 2 (React + Vite frontend on `http://localhost:5173` with `/api` proxy to `127.0.0.1:8000`):
```powershell
cd frontend
npm run dev
```

*(Optional: copy `frontend/.env.example` to `frontend/.env` and leave `VITE_API_BASE_URL=` blank for same-origin proxy mode, or set `VITE_PROXY_TARGET=http://127.0.0.1:8005` in your shell if using custom ports.)*

---

## 11. Webcam & Image Upload Usage

1. Open `http://localhost:5173` in a modern browser (`localhost` provides the secure context required for browser webcam access).
2. Choose **Simple** or **Engineer** mode and **English** or **हिंदी** in the header.
3. **Webcam Capture:** Click **Take Photo** / **कैमरा से फ़ोटो लें**, allow camera permission, frame the crack (ideally alongside a flat 50 mm `DICT_4X4_50` ArUco marker from `data/calibration/aruco_marker_50mm.png`), capture, and verify the preview. Camera tracks are automatically released when closing or submitting.
4. **Image Upload:** Click **Upload Image** / **फ़ोटो अपलोड करें** to select a `.jpg`, `.jpeg`, `.png`, `.bmp`, or `.webp` image ($\le 20\text{ MB}$).
5. Select the environmental exposure condition (`dry_interior`, `humid_outdoor`, `marine_chemical`, `water_retaining`, or `unknown`) and run analysis.

---

## 12. Raspberry Pi 5 Offline Deployment & Telemetry

CrackGauge is deployed on a **Raspberry Pi 5 (ARM64 / Debian 13 Trixie / Python 3.13)** as a standalone offline field appliance:
- **Offline Architecture:** Standalone Wi-Fi access point (hotspot) with automatic application startup via `systemd` (`deploy/crackgauge.service` + `deploy/start_backend.sh`) serving the FastAPI backend and built React frontend over local HTTP/Nginx without internet access.
- **Prepared scripts:** `DEPLOYMENT_PI.md`, `requirements-pi.txt`, `deploy/setup_pi.sh`, `deploy/check_pi.sh`, `deploy/start_backend.sh`, `deploy/crackgauge.service`, and `tools/smoke_test_pi_backend.py`.
- **Verified On-Device Raspberry Pi 5 Telemetry:**
  - `multiscale_fusion` full pipeline time: **3,641 ms**
  - Post-analysis SoC temperature: **46–47°C**
  - Thermal/voltage throttling status: **`throttled=0x0`** (no throttling)

See [DEPLOYMENT_PI.md](DEPLOYMENT_PI.md) for setup, systemd service, and smoke-test instructions.

---

## 13. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Returns server status, version, Python/OpenCV versions, architecture, ArUco availability, and supported profiles/exposures. |
| `POST` | `/api/analyze` | Multipart form upload (`file`, `segmentation_profile`, `bin_method`, `fusion`, `min_area`, `mm_per_pixel`, `reference_length_mm`, `reference_length_px`, `marker_size_mm`, `aruco_dictionary`, `rectify_perspective`, `exposure_condition`, `observations`). Saves record to SQLite and returns metrics, visual overlays, and consequence assessment. |
| `GET` | `/api/history` | Paginated list of saved inspections (`limit`, `offset`, optional `X-Client-Id` header). |
| `GET` | `/api/history/{analysis_id}` | Full saved inspection record including base64 visual overlays. |
| `DELETE` | `/api/history/{analysis_id}` | Deletes a saved inspection record. |
| `GET` | `/api/history/{analysis_id}/pdf` | Downloads a ReportLab PDF report (`?report_mode=simple` or `engineer`) for a saved inspection. |
| `POST` | `/api/report/pdf` | Generates a PDF report (`?report_mode=simple` or `engineer`) directly from an analysis JSON payload. |
| `GET` | `/api/history/{analysis_id}/csv` | Exports quantitative metrics for a single inspection as CSV. |
| `GET` | `/api/history/export/csv` | Exports summary metrics across saved inspection history as a combined CSV. |

---

## 14. PDF & CSV Reporting

- **PDF Reports (`src/report.py`):**
  - **Simple PDF (`report_mode="simple"`):** Single-page summary with original/overlay visuals, Max Width and Total Length cards, plain-language consequence summary, safety disclaimer, and ArUco 50 mm reference-marker retake guidance when uncalibrated.
  - **Engineer PDF (`report_mode="engineer"`):** Multi-page technical report separating geometric measurements (`px` and `mm` columns) from non-dimensional diagnostics (orientation, coverage, components, calibration quality), plus Engineering Serviceability Assessment, recommendations, limitations, and cited standards.
  - Explicitly distinguishes `"Unknown / Not specified"` exposure on new inspections from `"Not recorded (older record)"` on legacy database entries.
- **CSV Exports:** Single-scan metric CSV and multi-record history CSV (`crackgauge_history.csv`).

---

## 15. Scientific Benchmark Results & Qualifications

> [!IMPORTANT]
> CrackGauge is a **quantitative measurement and inspection-support tool**. It does **not** certify structural safety or determine whether a structure is safe or unsafe. All structural engineering decisions require an on-site inspection by a qualified licensed engineer.

### 15.1 Synthetic Geometric Benchmark (19 Positive + 1 Negative Cases)
Evaluated across synthetic straight cracks (`1–20 px` widths), orientations, branching, and gap cases (see [PHASE2_SCIENTIFIC_VALIDATION_REPORT.md](docs/validation/PHASE2_SCIENTIFIC_VALIDATION_REPORT.md), [docs/validation/phase2/](docs/validation/phase2/validation_results.json), and [docs/validation/phase3/phase3_comparison.json](docs/validation/phase3/phase3_comparison.json)):
- **Phase 2 Baseline Full Pipeline (`baseline`):** Max width MAE `2.285 px` (RMSE `4.670 px`), closed length MAE `35.657 px` (`114.75 px` on the Phase 3 19-case suite). Wide cracks (`15–20 px`) suffered edge-splitting underestimation (measuring `4.0 px` on a `20 px` crack, `-80.0%`). Isotropic `7×7` morphological closing merged parallel cracks separated by `4 px`, reducing length from `314.83 px` to `175.04 px` (`-44.4%` vs raw skeleton).
- **Phase 3 Algorithmic Improvements:**
  - **Direction-aware skeleton gap bridging:** Preserves parallel cracks (`parallel_gap_4px`: `314.83 px` observed across `2` components vs `175.04 px` merged under morphological closing) while bridging collinear gaps.
  - **Profile recovery (`guided_recovery` / `hybrid_recovery`):** Improved synthetic segmentation mean IoU from `0.6428` (`baseline`) to `0.7413` (`guided_recovery`) and reduced length MAE from `114.75 px` (`baseline`) to `45.37 px` (`guided_recovery`) and `49.57 px` (`hybrid_recovery`).
  - **Planar perspective rectification (`src/calibration.py`):** On tilted ArUco test scenes (`12%` and `22%` trapezoid inset, true crack length `33.333 mm`), planar rectification reduced length error to `1.62%` (`32.792 mm`) and `0.96%` (`33.013 mm`), respectively.

### 15.2 Single-Image Real Concrete Evaluation (`00001.jpg`)
Evaluated on the single annotated real concrete image (`data/real_images/00001.jpg`, $227\times 227\text{ px}$) against `data/ground_truth/00001_mask.png`:

| Profile | IoU | Dice / F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| `baseline` | `0.2456` | `0.3943` | `0.7975` | `0.2619` |
| `adaptive_recovery` | `0.6153` | `0.7619` | `0.8316` | `0.7029` |
| `guided_recovery` | `0.6157` | `0.7621` | `0.8273` | `0.7064` |
| `hybrid_recovery` | `0.6195` | `0.7650` | `0.8221` | `0.7154` |
| `multiscale_fusion` | `0.5461` | `0.7064` | `0.8417` | `0.6086` |

### 15.3 `multiscale_fusion` Optimization & Synthetic Ground-Truth Benchmarks
See [docs/validation/multiscale_fusion/README.md](docs/validation/multiscale_fusion/README.md) and [docs/validation/multiscale_fusion/validation_results.json](docs/validation/multiscale_fusion/validation_results.json):
- **Desktop Optimization (`debug.jpeg`, $807\times 1280$):** Reduced end-to-end `multiscale_fusion` pipeline time from **3,728.74 ms** to **2,892.29 ms** via vectorized hysteresis LUT indexing and skipping redundant adaptive preprocessing, with **100% mask and measurement equivalence**.
- **Raspberry Pi 5 Field Benchmark:** `multiscale_fusion` pipeline time **3,641 ms**, post-analysis temperature **46–47°C**, **`throttled=0x0`**.
- **Synthetic Ground-Truth Benchmarks (`multiscale_fusion`):** `synth_hairline_2px` (`IoU=1.0000`), `synth_tapered_wide` (`IoU=0.9971`), `synth_curved_branching` (`IoU=0.9997`), `synth_uneven_lighting` (`IoU=1.0000`).
- **Unannotated Real-Image Dataset (19 images, descriptive only):** Mean coverage `2.67%`, mean components `2.5`, mean time `127.0 ms`.

### 15.4 Real-World Physical Accuracy Status
- **Only 1 real image (`00001.jpg`) has a verified ground-truth pixel mask**; the other 18 images in `data/real_images/` are unannotated.
- **Physical millimetre accuracy on real concrete specimens (against optical crack comparators, feeler gauges, or calipers) has NOT yet been validated.**

---

## 16. Testing & Quality Assurance

Run all automated checks from the repository root:

```powershell
# Backend test suite (latest verified: 223 passed, 9 subtests passed)
.\venv\Scripts\python.exe -m pytest -q

# Frontend lint & production build (latest verified: 0 warnings, 0 errors)
cd frontend
npm.cmd run lint
npm.cmd run build
```

---

## 17. Known Limitations

1. **No structural safety certification:** CrackGauge reports surface geometry and code-referenced exposure context only; it cannot assess internal rebar condition, load paths, or structural safety.
2. **Unverified physical concrete accuracy:** Real-world millimetre MAE/RMSE against calibrated crack gauges has not yet been measured.
3. **Single annotated real image:** Segmentation evaluation on real concrete is currently limited to `00001.jpg`; broader multi-site ground truth is required before claiming generalized real-world accuracy improvements.
4. **Rough-surface false positives:** Heavily textured concrete, mortar crevices, and spalled aggregate edges can still produce residual false positives even under `multiscale_fusion` (flagged heuristically as `ambiguous_surface_feature` or `possible_cavity_or_spalling`, not confirmed structural damage).
5. **Wide-crack `baseline` edge splitting:** Under the `baseline` Frangi profile, very wide cracks (`15–20 px`) may split into edge ridges unless `guided_recovery`, `hybrid_recovery`, or `multiscale_fusion` is selected.
6. **ArUco marker quiet zone & tilt:** ArUco detection requires an unoccluded white quiet-zone border around the marker; extreme oblique angles degrade width accuracy even after planar rectification.
7. **Bounded edge processing & downsampling:** High-resolution inputs are bounded to `1280 px` on the longest edge by default (`PipelineConfig.max_processing_edge`) to keep Raspberry Pi 5 inference within practical mobile timeouts. Pixel (`px`) metrics are reported in processing-image coordinates while physical (`mm`) metrics are scaled consistently; however, downsampling can smooth or omit thin hairline cracks (`< 1–2` processing pixels) and makes skeleton length estimates resolution-dependent.

---

## 18. Product Demonstration

| Engineer Configuration & Capture | Calibrated Analysis & Morphology Breakdown |
|---|---|
| ![CrackGauge Dashboard Home](docs/assets/dashboard_home.jpg) | ![CrackGauge Analysis Results](docs/assets/dashboard_results.jpg) |

---

## 19. Future Scope

- Annotate the remaining 18 concrete images in `data/real_images/` using `tools/annotate_mask.py` for multi-image statistical validation.
- Perform physical laboratory benchmarking against handheld optical crack comparators and feeler gauges.
- Add longitudinal crack-growth comparison charts across repeated inspections of the same structural member.
