# `multiscale_fusion` (Multi-Scale Crack Detection) — Implementation & Validation

## 1. Overview

`multiscale_fusion` is a backward-compatible sixth segmentation profile (`SEGMENTATION_PROFILES`) designed to handle both fine hairline cracks and wide irregular crack-like openings on rough concrete surfaces without disturbing the default `baseline` profile or the five existing profiles.

## 2. Architecture

Implemented in `src/segmentation.py` (`segment_multiscale_fusion`):

1. **Edge-Preserving Preprocessing**: `cv2.bilateralFilter(d=9, sigmaColor=35, sigmaSpace=35)` smooths rough mortar/aggregate texture while preserving crack edges.
2. **Fast Macro-Background Illumination Estimate**: Downscales the bilateral image (`0.25x`), applies a resolution-aware Gaussian blur (`~18%` of long edge), and upscales back to compute `dark_deficit = bg_macro - bilat`.
3. **Narrow Crack Branch**:
   - Mild CLAHE (`clipLimit=1.5`, `tileGridSize=(8, 8)`)
   - Multiscale Frangi ridge filter (`sigmas=(1, 2, 3, 5, 8)`, `black_ridges=True`)
   - Contrast-gated hysteresis thresholding (`narrow_contrast_guard=10`, `low=24`, `high=48`)
   - Hairline-preserving shape-aware filtering (`min_area=40`, `large_area_thresh=220`, `interior_aspect_thresh=2.0`, `boundary_aspect_thresh=1.5`, `min_skeleton_length=15`)
4. **Wide Crack Branch**:
   - Relative darkness deficit (`dark_deficit >= 28`) + intensity guard (`bilat <= 125` and `bilat <= 0.78 * bg_macro`)
   - Resolution-aware morphological open/close (`3/5` px for `<600` px, `5/7` px for `>=600` px) and area filtering (`max(80, area / 4500)`), with **no global hole filling**.
5. **Mask Fusion**: `cv2.bitwise_or(narrow_mask, wide_mask)` without post-fusion morphological closing so parallel cracks and unrelated texture components do not merge.
6. **Conservative Component Morphology Flags** (`src/measurement.py: classify_component_morphology`):
   - `linear_crack_like`, `wide_crack_like` (`is_trusted_crack=True`)
   - `possible_cavity_or_spalling`, `ambiguous_surface_feature` (`is_trusted_crack=False`)
   - All regions remain visible in outputs; flags are geometric heuristics only and carry an explicit disclaimer.

## 3. Quantitative Benchmarks

> **Scope Note**: `debug.jpeg` was used as the development/tuning image (descriptive metrics only). `00001.jpg` + `00001_mask.png`, the 19-image `data/real_images/` set, and the 4 synthetic ground-truth cases serve as independent evaluation data. Do not claim generalized real-world accuracy improvements from a single annotated real image.

### 3.1 Independent Annotated Real Image (`00001.jpg` + `00001_mask.png`)

| Profile | IoU | Dice | Precision | Recall | Max Width Err (px) | Length Err (px) | Total Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.2456 | 0.3943 | 0.7975 | 0.2619 | 6.81 | 115.0 | 110.9 |
| `adaptive_recovery` | 0.6153 | 0.7619 | 0.8316 | 0.7029 | 0.00 | 27.3 | 103.7 |
| `guided_recovery` | 0.6157 | 0.7621 | 0.8273 | 0.7064 | 0.00 | 40.4 | 96.3 |
| `hysteresis_recovery` | 0.4163 | 0.5879 | 0.8228 | 0.4573 | 4.00 | 253.6 | 128.5 |
| `hybrid_recovery` | 0.6195 | 0.7650 | 0.8221 | 0.7154 | 0.00 | 94.9 | 121.5 |
| `multiscale_fusion` | 0.5461 | 0.7064 | **0.8417** | 0.6086 | 1.21 | 77.0 | 125.3 |

### 3.2 Independent Synthetic Ground-Truth Benchmarks (`multiscale_fusion` vs `baseline`)

- `synth_hairline_2px`: `multiscale_fusion` IoU **1.0000** / Dice **1.0000** (vs `baseline` IoU 0.9976), `max_width_err=0.0 px`, `length_err=0.0 px`.
- `synth_tapered_wide`: `multiscale_fusion` IoU **0.9971** / Dice **0.9986** (vs `baseline` IoU 0.4732), `max_width_err=0.0 px`, `length_err=0.0 px`.
- `synth_curved_branching`: `multiscale_fusion` IoU **0.9997** / Dice **0.9998** (vs `baseline` IoU 0.5881), `max_width_err=0.39 px`, `length_err=0.0 px`.
- `synth_uneven_lighting`: `multiscale_fusion` IoU **1.0000** / Dice **1.0000** (vs `baseline` IoU 0.5952), `max_width_err=0.0 px`, `length_err=0.0 px`.

### 3.3 Independent Unannotated Real-Image Dataset (19 images in `data/real_images/`, descriptive only)

- `baseline`: mean coverage `1.47%`, mean components `3.4`, mean time `120.5 ms`
- `hysteresis_recovery`: mean coverage `2.88%`, mean components `3.6`, mean time `115.1 ms`
- `hybrid_recovery`: mean coverage `5.15%`, mean components `2.6`, mean time `112.6 ms`
- `multiscale_fusion`: mean coverage `2.67%`, mean components `2.5`, mean time `127.0 ms`

### 3.4 Development Image (`debug.jpeg`, `807x1280`, descriptive only)

- `multiscale_fusion`: `11.53%` coverage (`119,085` px), `206` components (`176` crack-like, `30` cavity-or-ambiguous), `max_width=50.36 px`, `mean_width=8.39 px`, `total_length=18,282.5 px`, `total_ms=11,447.88 ms` (`segmentation_ms=10,476.69 ms`).

## 4. Known Limitations & Raspberry Pi 5 Readiness

- **High-resolution runtime on rough textures**: On `807x1280` `debug.jpeg`, `multiscale_fusion` took `11.45 s` (`10.48 s` in segmentation due to 5-scale `skimage.filters.frangi` + per-ROI `skeletonize` across >200 components), whereas on `227x227` real images it averaged `127.0 ms`. On Raspberry Pi 5, `1280`-px rough-texture images should be expected to take several seconds unless `sigmas` is narrowed or `max_processing_edge` is tuned.
- **Ground-truth coverage**: Only one real image (`00001.jpg`) has pixel-level ground truth; broader multi-site ground truth is needed before changing the default profile.
- **Recommendation**: **Ready for opt-in Raspberry Pi 5 field testing** (safe because `baseline` remains the default, no new dependencies were added, and all 223 pytest tests + frontend lint/build pass).
