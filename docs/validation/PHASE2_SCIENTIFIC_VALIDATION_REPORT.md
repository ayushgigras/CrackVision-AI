# CrackGauge — Phase 2: Measurement Correctness & Scientific Validation Report

**Date:** 2026-11-25
**Scope:** Read-only scientific benchmarking and validation of existing CrackGauge algorithms (no production algorithm code modified).
**Script:** [`tools/run_phase2_scientific_validation.py`](tools/run_phase2_scientific_validation.py)

---

## 1. Ground-Truth Dataset Status

- **Working tree (`data/ground_truth/`):** **Empty** (`0` files on disk).
- **Pre-existing Git deletion:** `data/ground_truth/00001_mask.png` (`227×227`, `1,168 bytes`, originally added in commit `4c7dc51f`) is marked `D` (deleted) in the working tree. It was **not** restored to disk, and was read directly from `HEAD` in memory for evaluation.
- **Paired real image:** `data/real_images/00001.jpg` (`227×227×3`) matches `HEAD:data/ground_truth/00001_mask.png`. The remaining 18 images in `data/real_images/` and 2 images in `data/sample_images/` have **no** ground-truth masks.
- **Validation infrastructure:** [`src/validation.py`](src/validation.py) provides verified IoU, Dice/F1, precision, recall, MAE, RMSE, and relative error helpers.
- **Limitation:** Having only **1** real image-mask pair is insufficient for statistical generalization across concrete textures, lighting conditions, and crack scales.

---

## 2. Synthetic Measurement Benchmark (19 Positive Cases + 1 Negative Case)

### 2.1 Aggregate Accuracy Summary

| Metric | Isolated Module (Exact Mask) | Full Pipeline (`baseline`) |
|---|---|---|
| **Max Width MAE / RMSE** | `0.936 px` / `1.435 px` | `2.285 px` / `4.670 px` |
| **Mean Width MAE / RMSE** | `0.724 px` / `1.073 px` | — |
| **Length MAE / RMSE (raw skeleton)** | `4.914 px` / `6.943 px` | — |
| **Length MAE / RMSE (closed, ksize=7)** | `12.179 px` / `33.940 px` | `35.657 px` / `76.019 px` |
| **Orientation MAE (undirected)** | `0.002°` | `0.014°` |

### 2.2 Key Per-Case Findings ([`measurement_benchmark.csv`](docs/validation/phase2/measurement_benchmark.csv))

- **Straight Width Sweep (`1, 2, 3, 5, 8, 10, 15, 20 px`, length `175 px`):**
  - **Isolated width:** Exact (`0.0 px` error) for even widths `2, 8, 10, 20 px`; `+1.0 px` quantization offset for odd widths `1, 3, 5, 15 px` due to `2 × ceil(w/2)` on integer Euclidean distance transform grids.
  - **Full `baseline` pipeline width collapse on wide cracks:**
    - `15 px` crack → measured **`4.0 px`** (`-73.33%` error), length **`380.94 px`** (`+117.68%` error).
    - `20 px` crack → measured **`4.0 px`** (`-80.00%` error), length **`390.94 px`** (`+123.39%` error).
    - **Cause:** Frangi `sigmas=(1, 2, 3, 4)` responds to the two outer edges of wide dark bands rather than their interior, splitting a single wide crack into two parallel thin edge ridges.
- **Branching & Diagonal Cracks:**
  - `branching_y` (`5 px` width): isolated `max_width_px = 8.0 px` (`+60.0%`) because the inscribed circle at the junction is wider than either branch.
  - `orient_diag_45` / `135` (`5 px` line): isolated `max_width_px = 7.194 px` (`+43.88%`).
- **Negative Case (`no_crack_blank`):**
  - Both isolated and full pipeline correctly return `0.0 px` width, `0.0 px` length, `0` components (no false positives; percentage error omitted).

---

## 3. Length Measurement & Gap-Closing Investigation ([`length_investigation.csv`](docs/validation/phase2/length_investigation.csv))

Comparing `enable_gap_closing=False` vs `True` (`ksize=7`):

| Case | Expected Length | Raw Skeleton | Closed Skeleton | Delta | Raw → Merged Components |
|---|---:|---:|---:|---:|---|
| `disconnected_gap_4px` | `155.0 px` | `149.83 px` | `157.41 px` | **`+7.59 px`** | `2 → 1` (bridged 4px gap) |
| `disconnected_gap_12px` | `147.0 px` | `141.83 px` | `141.83 px` | `0.00 px` | `2 → 2` (gap > 7px reach) |
| `parallel_gap_4px` | `320.0 px` | `314.83 px` | **`175.04 px`** | **`-139.79 px`** | `2 → 1` (merged parallel lines!) |
| `parallel_gap_12px` | `320.0 px` | `314.83 px` | `314.83 px` | `0.00 px` | `2 → 2` |
| `straight_w20` | `175.0 px` | `158.41 px` | `158.41 px` | `0.00 px` | `1 → 1` (endpoint shrinkage) |

**Conclusion:** Morphological gap closing does **not** universally inflate length. While it bridges small collinear gaps (`+7.59 px`), it **severely underestimates length (`-43.7%`)** when parallel cracks are separated by ≤7 px because it merges them into a single blob whose skeleton collapses to one centerline. Additionally, skeletonization on wide cracks (`w=20`) trims endpoints inward by ~`w/2` at each end (`-9.48%`).

---

## 4. Calibration Validation ([`calibration_validation.csv`](docs/validation/phase2/calibration_validation.csv))

- **Manual calibration (`50 mm / 200 px`):** `0.250000 mm/px` (`0.0%` error).
- **ArUco marker size (`25, 50, 100 mm`), resolution (`360–1440 px`), and in-plane rotation (`15°–45°`):** `0.209%` to `0.840%` error.
- **Perspective distortion (planar tilt):**
  - `12%` trapezoid inset → **`19.95%` scale error** (`side_std_px = 4.37 px`).
  - `22%` trapezoid inset → **`48.56%` scale error** (`side_std_px = 7.11 px`).
- **Perspective rectification scope:** Inspection of [`src/calibration.py`](src/calibration.py#L72-L131) and [`src/pipeline_service.py`](src/pipeline_service.py) confirms `rectify_aruco_marker()` only warps the marker thumbnail for visual display; the crack measurement region remains **unrectified**.
- **Missing / invalid markers:** Missing marker returns `status='marker_not_detected'` (`is_calibrated=False`); `marker_size_mm <= 0` raises `ValueError`.

---

## 5. Segmentation Validation ([`segmentation_validation.csv`](docs/validation/phase2/segmentation_validation.csv))

### Real Image (`data/real_images/00001.jpg` vs `HEAD:data/ground_truth/00001_mask.png`)

| Profile | IoU | Dice / F1 | Precision | Recall | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `0.2456` | `0.3943` | `0.7975` | `0.2619` | 819 | 208 | 2,308 |
| `adaptive_recovery` | `0.6153` | `0.7619` | `0.8316` | `0.7029` | 2,198 | 445 | 929 |
| `guided_recovery` | **`0.6157`** | **`0.7621`** | `0.8273` | **`0.7064`** | 2,209 | 461 | 918 |

- On synthetic images (`baseline`), IoU ranges from `1.0000` (`straight_w2`, `straight_w3`, `disconnected_gap_4px`, `no_crack_blank`) down to `0.2668` (`straight_w20`).

---

## 6. Visual Comparisons

The visual comparison panels were generated by `tools/run_phase2_scientific_validation.py`
and are stored locally only (excluded from the public repository as development artefacts).
The underlying numerical results are preserved in `docs/validation/phase2/`.

---

## 7. Evidence-Based Algorithm Recommendations (For Future Phase)

1. **Expand / adapt Frangi sigma scale** (or fuse with adaptive threshold interior fill) so wide cracks (`≥10 px`) are not split into dual edge ridges (`-80%` width error, `+123%` length error).
2. **Restrict or make gap-closing direction-aware / optional** (`ksize=3` or collinearity-checked) to prevent merging closely spaced parallel cracks (`-43.7%` length error).
3. **Apply planar homography rectification** from the 4 ArUco corners to the region of interest (or warn when `side_std_px / mean_side_px > 0.05`, since 12–22% tilt causes 20–49% scale error).
4. **Restore/curate real ground-truth masks** (≥20–50 annotated concrete images + physical crack-comparator measurements) before claiming real-world engineering accuracy.
