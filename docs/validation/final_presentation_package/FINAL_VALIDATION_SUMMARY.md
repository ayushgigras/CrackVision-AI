# CrackGauge — Final Scientific Validation Package (5 December 2026)

> **Evidence Classification**:
> - **Independent Test Results**: Untouched MobileNetV3-Small 2,046-image test split, 300-image integrated subset, 19 SDNET2018 real crack images.
> - **Development Experiments**: 4 initial physical calibration photos, `debug.jpeg`, synthetic crack/negative fixtures, recovered rotated tile-joint case (`9411d92c`).
> - **Post-Hoc Controlled Diagnostics**: 6 new physical calibration photos under frozen `auto_strip` ROI, 10-photo Manual ROI experiment, Phase 2 skeleton/hole-filling comparison.

---

## 1. MobileNetV3-Small Training & Held-Out Classification
- **Architecture & Training**: MobileNetV3-Small (`5.816 MB` ONNX, `T = 1.4853` temperature scaling, best epoch `9 / 13`, best val macro-F1 `0.9913`, total training `1428.02 s` on RTX 3050 Laptop GPU).
- **Held-Out Test (`n = 2,046`)**: Raw 3-class accuracy **`99.41%`**, macro-F1 **`99.38%`** (`643/648` cracked, `641/648` uncracked, `750/750` non-concrete). With uncertainty thresholds (`0.55/0.75/0.75`, margin `0.15`): accepted accuracy **`99.61%`** at **`99.27%`** coverage (`0.73%` abstention).
- **Charts**: `charts/01_mobilenet_learning_curves.png`, `charts/02_mobilenet_test_confusion_matrix.png`

## 2. Classical CV vs. Standalone ML vs. Integrated Hybrid Accuracy
| System Variant | Dataset | Strict Accuracy | Accepted Accuracy | Accepted Coverage |
| :--- | :--- | :---: | :---: | :---: |
| **Classical CV Only** (no ML gate) | 300-image held-out subset | `53.67%` | `79.31%` | `67.67%` |
| **Standalone MobileNetV3-Small** | 2,046-image held-out test | `99.41%` | `99.61%` | `99.27%` |
| **Integrated Hybrid (ML + CV)** | 300-image held-out subset | `80.67%` | **`99.18%`** | `81.33%` |

- **SDNET2018 (19 real images)**: `19/19` `crack_like_detected` (`00001.jpg`: `IoU=0.4163`, `Dice=0.5879`).
- **Chart**: `charts/03_cv_vs_ml_vs_hybrid_accuracy.png`

## 3. Physical Calibration & ROI Validation (`48 mm` ArUco, `96%` Print Scale)
> Adjusted nominal dimensions (`0.48, 0.96, 1.92, 2.88, 4.80 mm` × `48.0 mm`) assume uniform 96% print scaling and are **not independently certified ground truth**.

- **ArUco Detection Success (`DICT_4X4_50`, ID `0`)**: **`10 / 10 (100.0%)`**, all `calibration_quality = good`, scale `0.106055–0.127826 mm/px`.
- **Stage Comparison**:
  - **Unfiltered (Dev `n=4`)**: Mean-W MAE `0.2539 mm`, Max-W MAE `0.1771 mm`, Length MAE `32.0175 mm`.
  - **Auto-Strip ROI (Dev `n=4`)**: Mean-W MAE `0.2085 mm`, Max-W MAE `0.0425 mm`, Length MAE `5.9213 mm`.
  - **Auto-Strip ROI (New `n=6` / Combined `n=10`)**: Mean-W MAE `2.3899 / 1.5173 mm`, Max-W MAE `1.7389 / 1.0603 mm` (`5/6` new trials failed ROI isolation due to long cut-paper shadow edges).
  - **Manual ROI (Combined `n=10`, all `comps=1`)**: Mean-W MAE **`0.7331 mm`** (RMSE `1.3487 mm`), Max-W MAE **`0.2140 mm`** (`5.99%`, RMSE `0.4689 mm`), Length MAE `13.4401 mm` (RMSE `24.0902 mm`).
- **Charts**: `charts/04_unfiltered_vs_auto_vs_manual_roi.png`, `charts/05_manual_roi_and_skeleton_diagnostics.png`

## 4. Phase 2 Skeleton Alternatives (Post-Hoc Diagnostic Only)
| Method | 10-Specimen Length MAE / RMSE (`mm`) | 10-Specimen Mean-W MAE (`mm`) | Branching Fixture (`300 px`) |
| :--- | :---: | :---: | :---: |
| **Existing Total Skeleton** | `13.4401` / `24.0902` | `0.7331` | `305.7 px` (`+1.9%`) |
| **Longest Geodesic Path** | `1.5237` / `1.6650` | *(same as existing)* | `202.2 px` (`-32.6%`, **drops branch!**) |
| **Bounded Interior Hole-Filling** | **`1.6983` / `1.9388`** | **`0.1734`** (`RMSE 0.2275`) | **`305.7 px` (`+1.9%`, preserves branch!)** |

## 5. Remaining Limitations & Raspberry Pi Deployment Readiness
- **Limitations**: Office printer toner spread & uncertified 96% nominal targets; `multiscale_fusion` mask hollowing on wide (`4.80 mm`) solid bars; `D:\MINI_PROJECT_2\External_Validation` not yet populated; `multiscale_fusion` takes `~3.3–19.5 s` on laptop CPU due to 5-scale `skimage.filters.frangi`.
- **Raspberry Pi 5 (4 GB RAM) Readiness**:
  - **Ready at code/dependency level** (100% offline FastAPI + React + SQLite + OpenCV 4.12 DNN `5.82 MB` ONNX, `236` passing pytest tests, `oxlint` + `vite build` clean).
  - **Not yet benchmarked on Pi 5 hardware**: Expected `multiscale_fusion` latency on Pi 5 ARM CPU will be higher than laptop unless `max_processing_edge` is capped (e.g. `<= 960 px` or `1280 px`); verify on target Pi 5 before field deployment.
