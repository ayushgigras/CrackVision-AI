"""Phase 3 Scientific Comparison & Stress Benchmark for CrackGauge.

Compares Phase 2 baseline algorithms against Phase 3 improvements WITHOUT
modifying Phase 2 benchmark outputs or expected ground-truth values.

Outputs written to: data/outputs/phase3_validation/
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from tools.run_phase2_scientific_validation import (
    _make_aruco_scene,
    _mask_to_bgr_image,
    _run_in_memory_seg_and_meas,
    build_synthetic_cases,
    undirected_angle_error_deg,
)
from src.calibration import detect_aruco_calibration, rectify_coplanar_image
from src.measurement import measure_crack_lengths, measure_crack_widths
from src.pipeline_service import PipelineConfig, analyze_image_array
from src.validation import (
    absolute_error,
    aggregate_measurement_errors,
    segmentation_metrics,
)

PHASE3_OUT = _PROJECT_ROOT / "data" / "outputs" / "phase3_validation"


@contextlib.contextmanager
def _quiet():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


def _build_stress_cases() -> list[dict[str, Any]]:
    """Independent synthetic cases with texture, noise, shadows, low contrast, and wide/jagged cracks."""
    H, W = 256, 256
    rng = np.random.default_rng(42)
    cases = []

    # 1. Textured + Gaussian noise concrete with 5px crack
    mask_noise = np.zeros((H, W), dtype=np.uint8)
    mask_noise[126:131, 30:225] = 255
    bgr_noise = _mask_to_bgr_image(mask_noise, bg_val=185, crack_val=35).astype(np.float32)
    bgr_noise += rng.normal(0.0, 10.0, size=bgr_noise.shape)
    bgr_noise = np.clip(bgr_noise, 0, 255).astype(np.uint8)
    cases.append({
        "case_id": "stress_textured_noise_w5",
        "mask": mask_noise,
        "bgr": bgr_noise,
        "exp_max_w": 5.0,
        "exp_len": 195.0,
    })

    # 2. Shadow gradient + low contrast crack (width 6px)
    mask_shadow = np.zeros((H, W), dtype=np.uint8)
    mask_shadow[125:131, 30:225] = 255
    grad = np.linspace(110, 210, W, dtype=np.float32)[None, :]
    bg = np.repeat(grad, H, axis=0)
    gray_shadow = bg.copy()
    gray_shadow[mask_shadow > 0] = bg[mask_shadow > 0] - 65.0
    bgr_shadow = cv2.cvtColor(np.clip(gray_shadow, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cases.append({
        "case_id": "stress_shadow_low_contrast_w6",
        "mask": mask_shadow,
        "bgr": bgr_shadow,
        "exp_max_w": 6.0,
        "exp_len": 195.0,
    })

    # 3. Irregular jagged polyline crack (width 4px)
    mask_jag = np.zeros((H, W), dtype=np.uint8)
    pts = np.array([[30, 128], [65, 110], [105, 145], [145, 115], [185, 140], [225, 122]], dtype=np.float32)
    exp_jag_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    cv2.polylines(mask_jag, [pts.astype(np.int32).reshape(-1, 1, 2)], False, 255, thickness=4, lineType=cv2.LINE_8)
    bgr_jag = _mask_to_bgr_image(mask_jag, bg_val=190, crack_val=35)
    cases.append({
        "case_id": "stress_jagged_polyline_w4",
        "mask": mask_jag,
        "bgr": bgr_jag,
        "exp_max_w": 4.0,
        "exp_len": round(exp_jag_len, 2),
    })

    # 4. Very wide 24px crack (exceeds adaptive_threshold block_size=21!)
    mask_w24 = np.zeros((H, W), dtype=np.uint8)
    mask_w24[116:140, 40:216] = 255
    bgr_w24 = _mask_to_bgr_image(mask_w24, bg_val=190, crack_val=30)
    cases.append({
        "case_id": "stress_very_wide_w24",
        "mask": mask_w24,
        "bgr": bgr_w24,
        "exp_max_w": 24.0,
        "exp_len": 175.0,
    })

    return cases


def main() -> None:
    PHASE3_OUT.mkdir(parents=True, exist_ok=True)
    cases = build_synthetic_cases()

    profile_rows = []
    length_cmp_rows = []
    width_cmp_rows = []

    timings_ms = {"baseline": [], "guided_recovery": [], "hybrid_recovery": []}

    for c in cases:
        cid = c["case_id"]
        mask = c["mask"]
        bgr = _mask_to_bgr_image(mask)

        # Isolated width & length comparison
        with _quiet():
            w_res = measure_crack_widths(mask)
            l_morph = measure_crack_lengths(mask, enable_gap_closing=True, gap_closing_ksize=7, gap_closing_method="morphological")
            l_dir = measure_crack_lengths(mask, enable_gap_closing=True, gap_closing_ksize=7, gap_closing_method="directional")

        width_cmp_rows.append({
            "case_id": cid,
            "exp_max_w": c["expected_max_width_px"],
            "max_w": round(w_res["max_width_px"], 3),
            "junc_excl_max_w": round(w_res["junction_excluded_max_width_px"], 3),
            "exp_mean_w": c["expected_mean_width_px"],
            "mean_w": round(w_res["mean_width_px"], 3),
            "interior_mean_w": round(w_res["interior_mean_width_px"], 3),
        })

        length_cmp_rows.append({
            "case_id": cid,
            "expected_length_px": c["expected_length_px"],
            "observed_length_px": round(l_dir["observed_length_px"], 2),
            "morph_closed_len_px": round(l_morph["total_length_px"], 2),
            "dir_bridged_len_px": round(l_dir["total_length_px"], 2),
            "reconstructed_gap_px": round(l_dir["reconstructed_gap_length_px"], 2),
            "morph_components": l_morph["component_count"],
            "dir_components": l_dir["component_count"],
        })

        for prof in ("baseline", "guided_recovery", "hybrid_recovery"):
            t0 = time.perf_counter()
            with _quiet():
                seg, meas = _run_in_memory_seg_and_meas(bgr, cid, profile=prof)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            timings_ms[prof].append(dt_ms)

            s_m = segmentation_metrics(seg["final_mask"], mask)
            profile_rows.append({
                "case_id": cid,
                "profile": prof,
                "exp_max_w": c["expected_max_width_px"],
                "meas_max_w": round(meas["max_width_px"], 3),
                "exp_len": c["expected_length_px"],
                "meas_len": round(meas["total_length_px"], 3),
                "iou": round(s_m["iou"], 4),
                "dice": round(s_m["dice"], 4),
                "precision": round(s_m["precision"], 4),
                "recall": round(s_m["recall"], 4),
                "time_ms": round(dt_ms, 2),
            })

    # Aggregate metrics per profile
    agg_by_profile = {}
    for prof in ("baseline", "guided_recovery", "hybrid_recovery"):
        sub = [r for r in profile_rows if r["profile"] == prof and r["exp_max_w"] > 0]
        agg_by_profile[prof] = {
            "max_width": aggregate_measurement_errors([r["meas_max_w"] for r in sub], [r["exp_max_w"] for r in sub]),
            "length": aggregate_measurement_errors([r["meas_len"] for r in sub], [r["exp_len"] for r in sub]),
            "mean_iou": round(float(np.mean([r["iou"] for r in sub])), 4),
            "mean_dice": round(float(np.mean([r["dice"] for r in sub])), 4),
            "mean_time_ms": round(float(np.mean(timings_ms[prof])), 2),
        }

    # Stress cases
    stress_rows = []
    for sc in _build_stress_cases():
        for prof in ("baseline", "guided_recovery", "hybrid_recovery"):
            with _quiet():
                seg, meas = _run_in_memory_seg_and_meas(sc["bgr"], sc["case_id"], profile=prof)
            s_m = segmentation_metrics(seg["final_mask"], sc["mask"])
            stress_rows.append({
                "case_id": sc["case_id"],
                "profile": prof,
                "exp_max_w": sc["exp_max_w"],
                "meas_max_w": round(meas["max_width_px"], 3),
                "exp_len": sc["exp_len"],
                "meas_len": round(meas["total_length_px"], 3),
                "iou": round(s_m["iou"], 4),
                "dice": round(s_m["dice"], 4),
            })

    # ArUco planar rectification test (tilted scene with 120px crack & 180px marker = 50mm -> true crack length = 33.333mm)
    cal_cmp_rows = []
    true_crack_len_mm = 120.0 * (50.0 / 180.0)  # 33.333 mm
    true_crack_w_mm = 4.0 * (50.0 / 180.0)      # 1.111 mm
    for tilt in (0.0, 0.12, 0.22):
        img, _ = _make_aruco_scene(600, 180, perspective_tilt_x=tilt, include_crack=True)
        with _quiet():
            raw_aruco = detect_aruco_calibration(img, marker_size_mm=50.0)
            plane_rect = (
                rectify_coplanar_image(img, raw_aruco["marker_corners"], 50.0)
                if raw_aruco.get("is_calibrated")
                else {"applied": False}
            )
            if tilt > 0.0 and plane_rect.get("applied"):
                eval_img = plane_rect["rectified_image"]
                scale_mm_px = plane_rect["mm_per_pixel"]
                rect_applied = True
            else:
                eval_img = img
                scale_mm_px = raw_aruco["mm_per_pixel"]
                rect_applied = False

            # Mask out the ArUco marker region (top 65% of scene) so we measure only the crack ROI
            crack_roi = eval_img.copy()
            crack_roi[: int(crack_roi.shape[0] * 0.62), :] = 210
            seg_c, meas_c = _run_in_memory_seg_and_meas(crack_roi, f"aruco_tilt_{tilt}", profile="baseline")

        meas_len_mm = float(meas_c["total_length_px"]) * scale_mm_px if scale_mm_px else None
        meas_w_mm = float(meas_c["max_width_px"]) * scale_mm_px if scale_mm_px else None
        cal_cmp_rows.append({
            "tilt_inset": tilt,
            "plane_rectified": rect_applied,
            "calibration_quality": raw_aruco.get("calibration_quality"),
            "raw_mm_per_px": round(raw_aruco["mm_per_pixel"], 5) if raw_aruco.get("mm_per_pixel") else None,
            "rectified_mm_per_px": round(scale_mm_px, 5) if scale_mm_px else None,
            "true_crack_len_mm": round(true_crack_len_mm, 3),
            "meas_crack_len_mm": round(meas_len_mm, 3) if meas_len_mm is not None else None,
            "len_pct_err": round(abs(meas_len_mm - true_crack_len_mm) / true_crack_len_mm * 100.0, 2) if meas_len_mm is not None else None,
            "true_crack_w_mm": round(true_crack_w_mm, 3),
            "meas_crack_w_mm": round(meas_w_mm, 3) if meas_w_mm is not None else None,
        })

    # Real image 00001.jpg vs restored data/ground_truth/00001_mask.png
    real_img = cv2.imread(str(_PROJECT_ROOT / "data" / "real_images" / "00001.jpg"))
    gt_mask = cv2.imread(str(_PROJECT_ROOT / "data" / "ground_truth" / "00001_mask.png"), cv2.IMREAD_GRAYSCALE)
    real_rows = []
    for prof in ("baseline", "guided_recovery", "hybrid_recovery"):
        with _quiet():
            seg, _ = _run_in_memory_seg_and_meas(real_img, "00001", profile=prof)
        m = segmentation_metrics(seg["final_mask"], gt_mask)
        real_rows.append({"profile": prof, **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}})

    summary = {
        "aggregate_by_profile": agg_by_profile,
        "length_comparison": length_cmp_rows,
        "width_comparison": width_cmp_rows,
        "stress_cases": stress_rows,
        "calibration_planar_rectification": cal_cmp_rows,
        "real_00001": real_rows,
    }
    with open(PHASE3_OUT / "phase3_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Phase 3 Scientific Comparison ===")
    for prof, m in agg_by_profile.items():
        print(
            f"{prof:16s} | MaxW MAE={m['max_width']['mae']:.3f} RMSE={m['max_width']['rmse']:.3f} | "
            f"Len MAE={m['length']['mae']:.3f} RMSE={m['length']['rmse']:.3f} | "
            f"Mean IoU={m['mean_iou']:.4f} | Time={m['mean_time_ms']:.1f}ms"
        )
    print("\n--- Stress Cases ---")
    for r in stress_rows:
        print(f"{r['case_id']:30s} {r['profile']:16s} | W={r['meas_max_w']:5.2f}/{r['exp_max_w']:4.1f} | L={r['meas_len']:6.2f}/{r['exp_len']:6.2f} | IoU={r['iou']:.4f}")
    print("\n--- ArUco Planar Rectification ---")
    for r in cal_cmp_rows:
        print(f"tilt={r['tilt_inset']:.2f} rect={r['plane_rectified']} qual={r['calibration_quality']:13s} | len={r['meas_crack_len_mm']}/{r['true_crack_len_mm']}mm (err={r['len_pct_err']}%) | w={r['meas_crack_w_mm']}/{r['true_crack_w_mm']}mm")
    print("\n--- Real 00001.jpg ---")
    for r in real_rows:
        print(f"{r['profile']:16s} | IoU={r['iou']:.4f} Dice={r['dice']:.4f} P={r['precision']:.4f} R={r['recall']:.4f}")


if __name__ == "__main__":
    main()
