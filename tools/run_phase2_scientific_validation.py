"""Phase 2 Scientific Validation & Measurement Benchmark for CrackGauge.

Evaluates existing algorithms WITHOUT modifying any production code:
1. Ground-truth dataset audit (read-only check of Git HEAD vs working tree).
2. Synthetic measurement benchmark (width, length, orientation) on:
   (a) exact binary masks (measurement module in isolation), and
   (b) full preprocessing + segmentation + measurement pipeline.
3. Length measurement & gap-closing investigation (raw vs closed skeleton).
4. Calibration validation (manual + ArUco across size, resolution, rotation,
   perspective distortion, missing/invalid markers, and planar tilt impact).
5. Segmentation validation (IoU, Dice/F1, Precision, Recall, FP, FN) on:
   - available real ground-truth pair (00001.jpg vs HEAD:00001_mask.png), and
   - synthetic benchmark images.
6. Exports structured JSON/CSV results and visual comparison panels.

Usage:
    python tools/run_phase2_scientific_validation.py
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.calibration import (
    calculate_mm_per_pixel,
    calibrate_measurements,
    detect_aruco_calibration,
    get_calibration_scale,
)
from src.measurement import (
    measure_crack_lengths,
    measure_crack_orientations,
    measure_crack_widths,
    run_measurement_pipeline,
)
from src.pipeline_service import PipelineConfig, analyze_image_array
from src.preprocessing import (
    adaptive_threshold,
    enhance_contrast,
    morphological_cleanup,
    reduce_noise,
    to_grayscale,
)
from src.segmentation import run_segmentation_pipeline
from src.validation import (
    absolute_error,
    aggregate_measurement_errors,
    relative_error_percentage,
    segmentation_metrics,
)

OUTPUT_DIR = _PROJECT_ROOT / "data" / "outputs" / "phase2_validation"
SCREENSHOT_DIR = _PROJECT_ROOT / "report_screenshots" / "phase2_validation"


@contextlib.contextmanager
def _quiet():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


def undirected_angle_error_deg(predicted_deg: float | None, expected_deg: float | None) -> float | None:
    """Compute undirected line orientation error in [0, 90] degrees."""
    if predicted_deg is None or expected_deg is None:
        return None
    diff = abs((float(predicted_deg) - float(expected_deg)) % 180.0)
    return min(diff, 180.0 - diff)


def _mask_to_bgr_image(mask: np.ndarray, bg_val: int = 190, crack_val: int = 30) -> np.ndarray:
    """Render a binary crack mask (0/255) into a clean synthetic BGR concrete-like image."""
    img = np.full((mask.shape[0], mask.shape[1], 3), bg_val, dtype=np.uint8)
    img[mask > 0] = (crack_val, crack_val, crack_val)
    return img


def _draw_thick_segment(mask: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], width: int) -> None:
    """Draw a straight crack segment with exact pixel thickness where possible."""
    if width <= 1:
        cv2.line(mask, p1, p2, 255, thickness=1, lineType=cv2.LINE_8)
    elif p1[1] == p2[1]:  # exact horizontal rectangle
        x0, x1 = min(p1[0], p2[0]), max(p1[0], p2[0])
        y0 = p1[1] - width // 2
        mask[y0 : y0 + width, x0 : x1 + 1] = 255
    elif p1[0] == p2[0]:  # exact vertical rectangle
        y0, y1 = min(p1[1], p2[1]), max(p1[1], p2[1])
        x0 = p1[0] - width // 2
        mask[y0 : y1 + 1, x0 : x0 + width] = 255
    else:
        cv2.line(mask, p1, p2, 255, thickness=width, lineType=cv2.LINE_8)


def build_synthetic_cases() -> list[dict[str, Any]]:
    """Build deterministic synthetic crack test cases with known geometry."""
    cases: list[dict[str, Any]] = []
    H, W = 256, 256

    # 1. Straight horizontal cracks at widths 1, 2, 3, 5, 8, 10, 15, 20 px
    for width in (1, 2, 3, 5, 8, 10, 15, 20):
        mask = np.zeros((H, W), dtype=np.uint8)
        _draw_thick_segment(mask, (40, 128), (215, 128), width)
        cases.append({
            "case_id": f"straight_w{width}",
            "category": "straight_width_sweep",
            "mask": mask,
            "expected_max_width_px": float(width),
            "expected_mean_width_px": float(width),
            "expected_length_px": 175.0,
            "expected_angle_deg": 0.0,
            "expected_components": 1,
        })

    # 2. Orientations: Vertical (90°), Diagonal 45°, Diagonal 135° (-45°), Shallow 30°
    orientations = [
        ("orient_vertical_90", (128, 40), (128, 215), 90.0),
        ("orient_diag_45", (48, 48), (208, 208), 45.0),
        ("orient_diag_135", (208, 48), (48, 208), 135.0),
        ("orient_angle_30", (40, 80), (213, 180), 30.0),
    ]
    for cid, p1, p2, angle in orientations:
        mask = np.zeros((H, W), dtype=np.uint8)
        _draw_thick_segment(mask, p1, p2, 5)
        exp_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        cases.append({
            "case_id": cid,
            "category": "orientation",
            "mask": mask,
            "expected_max_width_px": 5.0,
            "expected_mean_width_px": 5.0,
            "expected_length_px": round(exp_len, 2),
            "expected_angle_deg": angle,
            "expected_components": 1,
        })

    # 3. Curved crack (sinusoidal wave: y = 128 + 30*sin(2*pi*(x-40)/176))
    mask_curve = np.zeros((H, W), dtype=np.uint8)
    xs = np.linspace(40, 216, 400)
    ys = 128.0 + 30.0 * np.sin(2.0 * np.pi * (xs - 40.0) / 176.0)
    pts = np.stack([xs, ys], axis=1)
    arc_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    pts_int = np.round(pts).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(mask_curve, [pts_int], isClosed=False, color=255, thickness=4, lineType=cv2.LINE_8)
    cases.append({
        "case_id": "curved_sinusoid",
        "category": "morphology",
        "mask": mask_curve,
        "expected_max_width_px": 4.0,
        "expected_mean_width_px": 4.0,
        "expected_length_px": round(arc_len, 2),
        "expected_angle_deg": None,
        "expected_components": 1,
    })

    # 4. Tapered crack (width linearly increases from 2px to 12px over x=40..215)
    mask_taper = np.zeros((H, W), dtype=np.uint8)
    widths_along = []
    for x in range(40, 216):
        t = (x - 40) / 175.0
        w_here = int(round(2 + t * 10))
        widths_along.append(w_here)
        y0 = 128 - w_here // 2
        mask_taper[y0 : y0 + w_here, x] = 255
    cases.append({
        "case_id": "tapered_2_to_12",
        "category": "morphology",
        "mask": mask_taper,
        "expected_max_width_px": 12.0,
        "expected_mean_width_px": round(float(np.mean(widths_along)), 2),
        "expected_length_px": 175.0,
        "expected_angle_deg": 0.0,
        "expected_components": 1,
    })

    # 5. Branching crack (Y/T-junction: trunk 140px + branch 70px at 45°)
    mask_branch = np.zeros((H, W), dtype=np.uint8)
    _draw_thick_segment(mask_branch, (40, 128), (180, 128), 5)
    _draw_thick_segment(mask_branch, (120, 128), (170, 78), 5)
    branch_len = 140.0 + math.hypot(50.0, 50.0)
    cases.append({
        "case_id": "branching_y",
        "category": "morphology",
        "mask": mask_branch,
        "expected_max_width_px": 5.0,
        "expected_mean_width_px": 5.0,
        "expected_length_px": round(branch_len, 2),
        "expected_angle_deg": None,
        "expected_components": 1,
    })

    # 6. Disconnected collinear segments (4px gap — bridged by ksize=7)
    mask_gap4 = np.zeros((H, W), dtype=np.uint8)
    _draw_thick_segment(mask_gap4, (40, 128), (118, 128), 4)   # 78px
    _draw_thick_segment(mask_gap4, (123, 128), (200, 128), 4)  # 77px, 4px gap (cols 119..122)
    cases.append({
        "case_id": "disconnected_gap_4px",
        "category": "gap_closing",
        "mask": mask_gap4,
        "expected_max_width_px": 4.0,
        "expected_mean_width_px": 4.0,
        "expected_length_px": 155.0,  # sum of true segments
        "expected_angle_deg": 0.0,
        "expected_components": 2,
    })

    # 7. Disconnected collinear segments (12px gap — NOT bridged by ksize=7)
    mask_gap12 = np.zeros((H, W), dtype=np.uint8)
    _draw_thick_segment(mask_gap12, (40, 128), (114, 128), 4)   # 74px
    _draw_thick_segment(mask_gap12, (127, 128), (200, 128), 4)  # 73px, 12px gap
    cases.append({
        "case_id": "disconnected_gap_12px",
        "category": "gap_closing",
        "mask": mask_gap12,
        "expected_max_width_px": 4.0,
        "expected_mean_width_px": 4.0,
        "expected_length_px": 147.0,
        "expected_angle_deg": 0.0,
        "expected_components": 2,
    })

    # 8. Closely spaced parallel cracks (4px separation — bridged by ksize=7!)
    mask_par4 = np.zeros((H, W), dtype=np.uint8)
    _draw_thick_segment(mask_par4, (40, 120), (200, 120), 4)  # rows 118..121
    _draw_thick_segment(mask_par4, (40, 128), (200, 128), 4)  # rows 126..129 -> 4px gap (122..125)
    cases.append({
        "case_id": "parallel_gap_4px",
        "category": "parallel",
        "mask": mask_par4,
        "expected_max_width_px": 4.0,
        "expected_mean_width_px": 4.0,
        "expected_length_px": 320.0,
        "expected_angle_deg": 0.0,
        "expected_components": 2,
    })

    # 9. Parallel cracks (12px separation — kept separate)
    mask_par12 = np.zeros((H, W), dtype=np.uint8)
    _draw_thick_segment(mask_par12, (40, 116), (200, 116), 4)  # rows 114..117
    _draw_thick_segment(mask_par12, (40, 132), (200, 132), 4)  # rows 130..133 -> 12px gap
    cases.append({
        "case_id": "parallel_gap_12px",
        "category": "parallel",
        "mask": mask_par12,
        "expected_max_width_px": 4.0,
        "expected_mean_width_px": 4.0,
        "expected_length_px": 320.0,
        "expected_angle_deg": 0.0,
        "expected_components": 2,
    })

    # 10. Image without cracks (empty mask)
    cases.append({
        "case_id": "no_crack_blank",
        "category": "negative",
        "mask": np.zeros((H, W), dtype=np.uint8),
        "expected_max_width_px": 0.0,
        "expected_mean_width_px": 0.0,
        "expected_length_px": 0.0,
        "expected_angle_deg": None,
        "expected_components": 0,
    })

    return cases


def _run_in_memory_seg_and_meas(
    image_bgr: np.ndarray,
    image_name: str,
    profile: str = "baseline",
) -> tuple[dict, dict]:
    """Run Steps 1-4 in memory mirroring pipeline_service.py."""
    gray = to_grayscale(image_bgr)
    blurred = reduce_noise(gray, ksize=9)
    enhanced = enhance_contrast(blurred, clip_limit=3.0)
    binary = adaptive_threshold(enhanced, block_size=21, C=5)
    crack_mask_prep = morphological_cleanup(binary)
    prep = {
        "image_name": image_name,
        "image_path": "",
        "original": image_bgr,
        "gray": gray,
        "blurred": blurred,
        "enhanced": enhanced,
        "binary": binary,
        "crack_mask": crack_mask_prep,
    }
    seg = run_segmentation_pipeline(
        preprocessed_results=prep,
        segmentation_profile=profile,
        save_steps=False,
    )
    meas = run_measurement_pipeline(seg, save_steps=False)
    return seg, meas


def evaluate_synthetic_benchmarks() -> tuple[list[dict], list[dict], list[dict], dict]:
    """Run synthetic measurement, length-closing, and pipeline segmentation benchmarks."""
    cases = build_synthetic_cases()
    meas_rows: list[dict] = []
    length_rows: list[dict] = []
    seg_rows: list[dict] = []
    visual_samples: dict[str, Any] = {}

    for c in cases:
        cid = c["case_id"]
        mask = c["mask"]
        bgr = _mask_to_bgr_image(mask)

        with _quiet():
            # (A) Isolated measurement module on ground-truth binary mask
            w_res = measure_crack_widths(mask)
            l_raw = measure_crack_lengths(mask, enable_gap_closing=False)
            l_closed = measure_crack_lengths(mask, enable_gap_closing=True, gap_closing_ksize=7, gap_closing_iters=1)
            o_res = measure_crack_orientations(mask)

            # (B) Full preprocessing + baseline segmentation + measurement pipeline
            seg, pipe_meas = _run_in_memory_seg_and_meas(bgr, cid, profile="baseline")

        pred_mask = seg["final_mask"]
        s_metrics = segmentation_metrics(pred_mask, mask)

        exp_max_w = c["expected_max_width_px"]
        exp_mean_w = c["expected_mean_width_px"]
        exp_len = c["expected_length_px"]
        exp_ang = c["expected_angle_deg"]

        iso_max_w = float(w_res["max_width_px"])
        iso_mean_w = float(w_res["mean_width_px"])
        iso_len_raw = float(l_raw["total_length_px"])
        iso_len_closed = float(l_closed["total_length_px"])
        iso_ang = o_res["dominant_angle_deg"]

        pipe_max_w = float(pipe_meas["max_width_px"])
        pipe_mean_w = float(pipe_meas["mean_width_px"])
        pipe_len = float(pipe_meas["total_length_px"])
        pipe_ang = pipe_meas["dominant_angle_deg"]

        meas_rows.append({
            "case_id": cid,
            "category": c["category"],
            "exp_max_width_px": exp_max_w,
            "iso_max_width_px": round(iso_max_w, 3),
            "iso_max_w_abs_err": round(absolute_error(iso_max_w, exp_max_w), 3),
            "iso_max_w_pct_err": round(relative_error_percentage(iso_max_w, exp_max_w), 2) if exp_max_w > 0 else None,
            "pipe_max_width_px": round(pipe_max_w, 3),
            "pipe_max_w_abs_err": round(absolute_error(pipe_max_w, exp_max_w), 3),
            "pipe_max_w_pct_err": round(relative_error_percentage(pipe_max_w, exp_max_w), 2) if exp_max_w > 0 else None,
            "exp_mean_width_px": exp_mean_w,
            "iso_mean_width_px": round(iso_mean_w, 3),
            "iso_mean_w_abs_err": round(absolute_error(iso_mean_w, exp_mean_w), 3),
            "pipe_mean_width_px": round(pipe_mean_w, 3),
            "exp_length_px": exp_len,
            "iso_len_raw_px": round(iso_len_raw, 3),
            "iso_len_closed_px": round(iso_len_closed, 3),
            "pipe_len_px": round(pipe_len, 3),
            "iso_len_raw_abs_err": round(absolute_error(iso_len_raw, exp_len), 3),
            "iso_len_raw_pct_err": round(relative_error_percentage(iso_len_raw, exp_len), 2) if exp_len > 0 else None,
            "pipe_len_abs_err": round(absolute_error(pipe_len, exp_len), 3),
            "pipe_len_pct_err": round(relative_error_percentage(pipe_len, exp_len), 2) if exp_len > 0 else None,
            "exp_angle_deg": exp_ang,
            "iso_angle_deg": round(iso_ang, 2) if iso_ang is not None else None,
            "iso_angle_err_deg": round(undirected_angle_error_deg(iso_ang, exp_ang), 2) if exp_ang is not None else None,
            "pipe_angle_deg": round(pipe_ang, 2) if pipe_ang is not None else None,
            "pipe_angle_err_deg": round(undirected_angle_error_deg(pipe_ang, exp_ang), 2) if exp_ang is not None else None,
        })

        length_rows.append({
            "case_id": cid,
            "category": c["category"],
            "expected_length_px": exp_len,
            "raw_skeleton_length_px": round(iso_len_raw, 2),
            "closed_skeleton_length_px": round(iso_len_closed, 2),
            "closing_delta_px": round(iso_len_closed - iso_len_raw, 2),
            "expected_components": c["expected_components"],
            "raw_component_count": l_closed["raw_component_count"],
            "merged_component_count": l_closed["component_count"],
        })

        seg_rows.append({
            "dataset": "synthetic",
            "case_id": cid,
            "profile": "baseline",
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in s_metrics.items()},
        })

        if cid in ("straight_w2", "straight_w5", "straight_w15", "straight_w20",
                   "disconnected_gap_4px", "parallel_gap_4px", "branching_y"):
            visual_samples[cid] = {
                "mask": mask,
                "pred_mask": pred_mask,
                "raw_skel": l_raw["length_skeleton"],
                "closed_skel": l_closed["length_skeleton"],
            }

    return meas_rows, length_rows, seg_rows, visual_samples


def compute_aggregate_metrics(meas_rows: list[dict]) -> dict[str, Any]:
    """Compute MAE and RMSE on positive-crack synthetic cases."""
    pos = [r for r in meas_rows if r["exp_max_width_px"] > 0]
    w_iso = aggregate_measurement_errors(
        [r["iso_max_width_px"] for r in pos],
        [r["exp_max_width_px"] for r in pos],
    )
    w_pipe = aggregate_measurement_errors(
        [r["pipe_max_width_px"] for r in pos],
        [r["exp_max_width_px"] for r in pos],
    )
    w_mean_iso = aggregate_measurement_errors(
        [r["iso_mean_width_px"] for r in pos],
        [r["exp_mean_width_px"] for r in pos],
    )
    l_raw = aggregate_measurement_errors(
        [r["iso_len_raw_px"] for r in pos],
        [r["exp_length_px"] for r in pos],
    )
    l_closed = aggregate_measurement_errors(
        [r["iso_len_closed_px"] for r in pos],
        [r["exp_length_px"] for r in pos],
    )
    l_pipe = aggregate_measurement_errors(
        [r["pipe_len_px"] for r in pos],
        [r["exp_length_px"] for r in pos],
    )
    ang_errs_iso = [r["iso_angle_err_deg"] for r in pos if r["iso_angle_err_deg"] is not None]
    ang_errs_pipe = [r["pipe_angle_err_deg"] for r in pos if r["pipe_angle_err_deg"] is not None]

    return {
        "positive_cases": len(pos),
        "isolated_max_width": w_iso,
        "pipeline_max_width": w_pipe,
        "isolated_mean_width": w_mean_iso,
        "isolated_length_raw": l_raw,
        "isolated_length_closed": l_closed,
        "pipeline_length": l_pipe,
        "isolated_orientation_mae_deg": round(float(np.mean(ang_errs_iso)), 3) if ang_errs_iso else None,
        "pipeline_orientation_mae_deg": round(float(np.mean(ang_errs_pipe)), 3) if ang_errs_pipe else None,
    }


def _make_aruco_scene(
    canvas_size: int,
    marker_px: int,
    angle_deg: float = 0.0,
    perspective_tilt_x: float = 0.0,
    marker_id: int = 0,
    include_crack: bool = False,
) -> tuple[np.ndarray, float | None]:
    """Render a synthetic ArUco marker (and optional 100px crack) on a light canvas."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    raw = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_px)
    border = max(20, marker_px // 5)
    bordered = cv2.copyMakeBorder(raw, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
    marker_bgr = cv2.cvtColor(bordered, cv2.COLOR_GRAY2BGR)

    canvas = np.full((canvas_size, canvas_size, 3), 210, dtype=np.uint8)
    bh, bw = marker_bgr.shape[:2]
    y0 = (canvas_size - bh) // 2
    x0 = (canvas_size - bw) // 2
    if include_crack:
        y0 = max(10, canvas_size // 8)
    canvas[y0 : y0 + bh, x0 : x0 + bw] = marker_bgr

    if include_crack:
        cy = int(canvas_size * 0.78)
        cx0 = canvas_size // 2 - 60
        cx1 = canvas_size // 2 + 60
        canvas[cy - 2 : cy + 2, cx0:cx1] = (30, 30, 30)

    if angle_deg != 0.0:
        M = cv2.getRotationMatrix2D((canvas_size / 2, canvas_size / 2), angle_deg, 1.0)
        canvas = cv2.warpAffine(canvas, M, (canvas_size, canvas_size), borderValue=(210, 210, 210))

    if perspective_tilt_x != 0.0:
        src_pts = np.float32([[0, 0], [canvas_size - 1, 0], [canvas_size - 1, canvas_size - 1], [0, canvas_size - 1]])
        inset = canvas_size * perspective_tilt_x
        dst_pts = np.float32([
            [inset, inset * 0.5],
            [canvas_size - 1 - inset, inset * 0.5],
            [canvas_size - 1, canvas_size - 1],
            [0, canvas_size - 1],
        ])
        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        canvas = cv2.warpPerspective(canvas, H_mat, (canvas_size, canvas_size), borderValue=(210, 210, 210))

    return canvas, float(marker_px)


def evaluate_calibration() -> tuple[list[dict], np.ndarray]:
    """Validate manual and ArUco calibration across sizes, resolutions, rotation, and tilt."""
    rows: list[dict] = []

    # 1. Manual calibration checks
    scale = calculate_mm_per_pixel(50.0, 200.0)
    cal_meas = calibrate_measurements(
        {"max_width_px": 10.0, "mean_width_px": 8.0, "total_length_px": 100.0, "components": [{"id": 1, "length_px": 100.0}]},
        scale,
    )
    rows.append({
        "test_id": "manual_50mm_200px",
        "mode": "manual",
        "expected_mm_per_px": 0.25,
        "measured_mm_per_px": round(scale, 6),
        "abs_error": round(abs(scale - 0.25), 6),
        "pct_error": round(abs(scale - 0.25) / 0.25 * 100.0, 3),
        "status": "calibrated" if math.isclose(cal_meas["max_width_mm"], 2.5) else "failed",
        "notes": "get_calibration_scale verified",
    })
    assert math.isclose(get_calibration_scale(mm_per_pixel=0.25), 0.25)

    # 2. ArUco size sweep (25, 50, 100 mm)
    for m_mm in (25.0, 50.0, 100.0):
        img, m_px = _make_aruco_scene(512, 200)
        res = detect_aruco_calibration(img, marker_size_mm=m_mm)
        exp_scale = m_mm / m_px
        meas_scale = res["mm_per_pixel"]
        rows.append({
            "test_id": f"aruco_size_{int(m_mm)}mm",
            "mode": "aruco",
            "expected_mm_per_px": round(exp_scale, 6),
            "measured_mm_per_px": round(meas_scale, 6) if meas_scale else None,
            "abs_error": round(abs(meas_scale - exp_scale), 6) if meas_scale else None,
            "pct_error": round(abs(meas_scale - exp_scale) / exp_scale * 100.0, 3) if meas_scale else None,
            "status": res["status"],
            "notes": f"marker_width_px={res.get('marker_width_px')}",
        })

    # 3. Resolution sweep (360, 720, 1440)
    for res_px in (360, 720, 1440):
        m_px = res_px // 3
        img, _ = _make_aruco_scene(res_px, m_px)
        res = detect_aruco_calibration(img, marker_size_mm=50.0)
        exp_scale = 50.0 / float(m_px)
        meas_scale = res["mm_per_pixel"]
        rows.append({
            "test_id": f"aruco_res_{res_px}px",
            "mode": "aruco",
            "expected_mm_per_px": round(exp_scale, 6),
            "measured_mm_per_px": round(meas_scale, 6) if meas_scale else None,
            "abs_error": round(abs(meas_scale - exp_scale), 6) if meas_scale else None,
            "pct_error": round(abs(meas_scale - exp_scale) / exp_scale * 100.0, 3) if meas_scale else None,
            "status": res["status"],
            "notes": f"canvas={res_px}x{res_px}",
        })

    # 4. Rotation sweep (15, 30, 45 deg)
    for ang in (15.0, 30.0, 45.0):
        img, m_px = _make_aruco_scene(600, 200, angle_deg=ang)
        res = detect_aruco_calibration(img, marker_size_mm=50.0)
        exp_scale = 50.0 / m_px
        meas_scale = res["mm_per_pixel"]
        rows.append({
            "test_id": f"aruco_rot_{int(ang)}deg",
            "mode": "aruco",
            "expected_mm_per_px": round(exp_scale, 6),
            "measured_mm_per_px": round(meas_scale, 6) if meas_scale else None,
            "abs_error": round(abs(meas_scale - exp_scale), 6) if meas_scale else None,
            "pct_error": round(abs(meas_scale - exp_scale) / exp_scale * 100.0, 3) if meas_scale else None,
            "status": res["status"],
            "notes": f"rotation={ang}deg",
        })

    # 5. Perspective tilt sweep (15% and 25% trapezoid inset) + planar crack test
    tilt_visual = None
    for tilt in (0.12, 0.22):
        img, m_px = _make_aruco_scene(600, 180, perspective_tilt_x=tilt, include_crack=True)
        res = detect_aruco_calibration(img, marker_size_mm=50.0)
        exp_planar_scale = 50.0 / m_px
        meas_scale = res["mm_per_pixel"]
        with _quiet():
            pipe_res = analyze_image_array(img, PipelineConfig(marker_size_mm=50.0))
        if tilt == 0.22:
            tilt_visual = (img, res.get("rectified_marker"), pipe_res["summary"])
        side_std = float(np.std(res["side_lengths_px"])) if res.get("side_lengths_px") is not None else None
        rows.append({
            "test_id": f"aruco_tilt_{int(tilt*100)}pct",
            "mode": "aruco",
            "expected_mm_per_px": round(exp_planar_scale, 6),
            "measured_mm_per_px": round(meas_scale, 6) if meas_scale else None,
            "abs_error": round(abs(meas_scale - exp_planar_scale), 6) if meas_scale else None,
            "pct_error": round(abs(meas_scale - exp_planar_scale) / exp_planar_scale * 100.0, 3) if meas_scale else None,
            "status": res["status"],
            "notes": f"side_std_px={round(side_std, 2) if side_std else None}; crack_len_mm={round(pipe_res['summary'].get('total_length_mm', 0.0), 2)} (unrectified plane)",
        })

    # 6. Missing / invalid marker tests
    blank = np.full((300, 300, 3), 200, dtype=np.uint8)
    res_missing = detect_aruco_calibration(blank, marker_size_mm=50.0)
    rows.append({
        "test_id": "aruco_missing_marker",
        "mode": "aruco",
        "expected_mm_per_px": None,
        "measured_mm_per_px": None,
        "abs_error": None,
        "pct_error": None,
        "status": res_missing["status"],
        "notes": "Expected marker_not_detected",
    })

    invalid_raised = False
    try:
        detect_aruco_calibration(blank, marker_size_mm=-10.0)
    except ValueError:
        invalid_raised = True
    rows.append({
        "test_id": "aruco_invalid_size",
        "mode": "aruco",
        "expected_mm_per_px": None,
        "measured_mm_per_px": None,
        "abs_error": None,
        "pct_error": None,
        "status": "ValueError_raised" if invalid_raised else "failed",
        "notes": "marker_size_mm <= 0 validation",
    })

    return rows, tilt_visual


def evaluate_real_ground_truth() -> tuple[list[dict], dict[str, Any]]:
    """Audit data/ground_truth and evaluate 00001.jpg against HEAD:data/ground_truth/00001_mask.png in memory."""
    gt_dir = _PROJECT_ROOT / "data" / "ground_truth"
    on_disk_files = [p.name for p in gt_dir.iterdir()] if gt_dir.exists() else []

    raw_bytes = subprocess.check_output(
        ["git", "show", "HEAD:data/ground_truth/00001_mask.png"],
        cwd=str(_PROJECT_ROOT),
    )
    gt_mask = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    real_img = cv2.imread(str(_PROJECT_ROOT / "data" / "real_images" / "00001.jpg"))

    rows: list[dict] = []
    visual_data: dict[str, Any] = {
        "on_disk_ground_truth_files": on_disk_files,
        "git_head_recoverable_mask": "data/ground_truth/00001_mask.png",
        "real_image": real_img,
        "gt_mask": gt_mask,
        "predictions": {},
    }

    for profile in ("baseline", "adaptive_recovery", "guided_recovery"):
        with _quiet():
            seg, _ = _run_in_memory_seg_and_meas(real_img, "00001", profile=profile)
        pred = seg["final_mask"]
        metrics = segmentation_metrics(pred, gt_mask)
        rows.append({
            "dataset": "real_00001_git_head",
            "case_id": "00001.jpg",
            "profile": profile,
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
        })
        visual_data["predictions"][profile] = pred

    return rows, visual_data


def save_visual_comparisons(visual_samples: dict, tilt_visual: Any, real_vis: dict) -> list[str]:
    """Create representative visual comparison PNGs without matplotlib UI popups."""
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Synthetic width comparison panel
    panels = []
    for cid in ("straight_w2", "straight_w5", "straight_w15", "straight_w20"):
        sample = visual_samples.get(cid)
        if not sample:
            continue
        gt_bgr = cv2.cvtColor(sample["mask"], cv2.COLOR_GRAY2BGR)
        pred_bgr = cv2.cvtColor(sample["pred_mask"], cv2.COLOR_GRAY2BGR)
        cv2.putText(gt_bgr, f"{cid} GT", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        cv2.putText(pred_bgr, f"{cid} Seg", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
        panels.append(np.vstack([gt_bgr, pred_bgr]))
    if panels:
        p1 = SCREENSHOT_DIR / "synthetic_widths_comparison.png"
        cv2.imwrite(str(p1), np.hstack(panels))
        saved.append(str(p1.relative_to(_PROJECT_ROOT)))

    # 2. Gap-closing comparison panel (disconnected_gap_4px & parallel_gap_4px)
    g_panels = []
    for cid in ("disconnected_gap_4px", "parallel_gap_4px"):
        sample = visual_samples.get(cid)
        if not sample:
            continue
        raw_vis = cv2.cvtColor(sample["mask"], cv2.COLOR_GRAY2BGR)
        raw_vis[sample["raw_skel"] > 0] = (0, 255, 0)
        closed_vis = cv2.cvtColor(sample["mask"], cv2.COLOR_GRAY2BGR)
        closed_vis[sample["closed_skel"] > 0] = (0, 0, 255)
        cv2.putText(raw_vis, f"{cid} Raw Skel", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(closed_vis, f"{cid} Closed Skel", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        g_panels.append(np.vstack([raw_vis, closed_vis]))
    if g_panels:
        p2 = SCREENSHOT_DIR / "length_gap_closing_comparison.png"
        cv2.imwrite(str(p2), np.hstack(g_panels))
        saved.append(str(p2.relative_to(_PROJECT_ROOT)))

    # 3. Tilted ArUco + unrectified crack plane panel
    if tilt_visual is not None:
        img, rect, _ = tilt_visual
        rect_resized = cv2.resize(rect, (img.shape[1], img.shape[0])) if rect is not None else np.zeros_like(img)
        cv2.putText(img.copy(), "Tilted Scene (22% inset)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        left = img.copy()
        cv2.putText(left, "Tilted Scene (Crack Unrectified)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        cv2.putText(rect_resized, "Rectified Marker Thumbnail Only", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 0), 2)
        p3 = SCREENSHOT_DIR / "calibration_perspective_test.png"
        cv2.imwrite(str(p3), np.hstack([left, rect_resized]))
        saved.append(str(p3.relative_to(_PROJECT_ROOT)))

    # 4. Real 00001.jpg vs Git HEAD ground truth vs predictions
    real_img = real_vis["real_image"]
    gt = real_vis["gt_mask"]
    if real_img is not None and gt is not None:
        gt_bgr = cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)
        cv2.putText(real_img.copy(), "00001.jpg", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        orig_lbl = real_img.copy()
        cv2.putText(orig_lbl, "00001.jpg", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(gt_bgr, "GT (HEAD)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        row_imgs = [orig_lbl, gt_bgr]
        for prof in ("baseline", "adaptive_recovery", "guided_recovery"):
            pred = real_vis["predictions"][prof]
            overlay = np.zeros_like(real_img)
            overlay[(pred > 0) & (gt > 0)] = (0, 255, 0)     # TP = green
            overlay[(pred > 0) & (gt == 0)] = (0, 0, 255)    # FP = red
            overlay[(pred == 0) & (gt > 0)] = (255, 0, 0)    # FN = blue
            cv2.putText(overlay, prof, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            row_imgs.append(overlay)
        p4 = SCREENSHOT_DIR / "real_00001_segmentation_comparison.png"
        cv2.imwrite(str(p4), np.hstack(row_imgs))
        saved.append(str(p4.relative_to(_PROJECT_ROOT)))

    return saved


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    meas_rows, length_rows, seg_synth_rows, visual_samples = evaluate_synthetic_benchmarks()
    agg_metrics = compute_aggregate_metrics(meas_rows)
    cal_rows, tilt_visual = evaluate_calibration()
    seg_real_rows, real_vis = evaluate_real_ground_truth()
    seg_all_rows = seg_real_rows + seg_synth_rows
    visual_paths = save_visual_comparisons(visual_samples, tilt_visual, real_vis)

    _write_csv(OUTPUT_DIR / "measurement_benchmark.csv", meas_rows)
    _write_csv(OUTPUT_DIR / "length_investigation.csv", length_rows)
    _write_csv(OUTPUT_DIR / "calibration_validation.csv", cal_rows)
    _write_csv(OUTPUT_DIR / "segmentation_validation.csv", seg_all_rows)

    summary = {
        "ground_truth_status": {
            "on_disk_files_in_data_ground_truth": real_vis["on_disk_ground_truth_files"],
            "git_head_recoverable_mask": real_vis["git_head_recoverable_mask"],
            "paired_real_image": "data/real_images/00001.jpg",
            "total_valid_real_pairs": 1,
        },
        "aggregate_synthetic_metrics": agg_metrics,
        "measurement_benchmark": meas_rows,
        "length_investigation": length_rows,
        "calibration_validation": cal_rows,
        "segmentation_validation_real": seg_real_rows,
        "visual_comparisons": visual_paths,
    }
    with open(OUTPUT_DIR / "validation_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Phase 2 Scientific Validation Complete ===")
    print(f"Real GT pairs available: 1 (00001.jpg vs HEAD:00001_mask.png; on-disk data/ground_truth/ is empty)")
    print(f"Synthetic positive cases: {agg_metrics['positive_cases']}")
    print(f"Isolated Max Width  MAE={agg_metrics['isolated_max_width']['mae']:.3f} px, RMSE={agg_metrics['isolated_max_width']['rmse']:.3f} px")
    print(f"Pipeline Max Width  MAE={agg_metrics['pipeline_max_width']['mae']:.3f} px, RMSE={agg_metrics['pipeline_max_width']['rmse']:.3f} px")
    print(f"Isolated Mean Width MAE={agg_metrics['isolated_mean_width']['mae']:.3f} px, RMSE={agg_metrics['isolated_mean_width']['rmse']:.3f} px")
    print(f"Isolated Raw Len    MAE={agg_metrics['isolated_length_raw']['mae']:.3f} px, RMSE={agg_metrics['isolated_length_raw']['rmse']:.3f} px")
    print(f"Isolated Closed Len MAE={agg_metrics['isolated_length_closed']['mae']:.3f} px, RMSE={agg_metrics['isolated_length_closed']['rmse']:.3f} px")
    print(f"Pipeline Length     MAE={agg_metrics['pipeline_length']['mae']:.3f} px, RMSE={agg_metrics['pipeline_length']['rmse']:.3f} px")
    print(f"Orientation MAE (isolated / pipeline): {agg_metrics['isolated_orientation_mae_deg']} / {agg_metrics['pipeline_orientation_mae_deg']} deg")
    print(f"Outputs written to: {OUTPUT_DIR.relative_to(_PROJECT_ROOT)}")
    print(f"Visuals written to: {SCREENSHOT_DIR.relative_to(_PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
