"""Controlled physical calibration & measurement validation script (experimental only).

Bypasses semantic ML screening ONLY for explicitly supplied physical calibration
specimen photographs, without altering the normal CrackGauge application pipeline
or reliability screening.

Uses CrackGauge's existing calibration, coplanar rectification, preprocessing,
segmentation, and geometric measurement algorithms, while masking out the detected
ArUco marker (plus quiet zone) so marker squares are never segmented as cracks.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.auto_profile import select_initial_profile
from src.calibration import (
    calibrate_measurements,
    detect_aruco_calibration,
    rectify_coplanar_image,
)
from src.measurement import run_measurement_pipeline
from src.preprocessing import adaptive_threshold, enhance_contrast, reduce_noise, to_grayscale
from src.segmentation import create_crack_overlay, run_segmentation_pipeline

DEFAULT_CSV = os.path.join(
    PROJECT_ROOT,
    "docs",
    "validation",
    "physical_calibration",
    "physical_measurement_results.csv",
)
DEFAULT_OVERLAY_DIR = os.path.join(
    PROJECT_ROOT,
    "docs",
    "validation",
    "physical_calibration",
    "overlays",
)

CSV_COLUMNS = [
    "specimen_id",
    "image_file",
    "trial",
    "nominal_width_mm",
    "nominal_length_mm",
    "ruler_verified_marker_mm",
    "ruler_verified_100mm_bar_mm",
    "marker_id",
    "calibration_quality",
    "plane_rectified",
    "mm_per_pixel",
    "segmentation_profile",
    "measured_max_width_mm",
    "measured_mean_width_mm",
    "measured_median_width_mm",
    "measured_length_mm",
    "observed_length_mm",
    "width_abs_error_mm",
    "width_pct_error",
    "length_abs_error_mm",
    "length_pct_error",
    "component_count",
    "roi_box",
    "notes",
]


def _mask_aruco_region(
    bgr: np.ndarray,
    marker_corners: np.ndarray,
    margin_ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill the detected ArUco marker quad (+ margin) with local ring median BGR."""
    out = bgr.copy()
    h, w = out.shape[:2]
    pts = np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0, keepdims=True)
    inner_poly = np.round(center + (pts - center) * (1.0 + margin_ratio * 2.0)).astype(np.int32)
    outer_poly = np.round(center + (pts - center) * (1.0 + margin_ratio * 2.0 + 0.16)).astype(np.int32)

    inner_mask = np.zeros((h, w), dtype=np.uint8)
    outer_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(inner_mask, inner_poly, 255)
    cv2.fillConvexPoly(outer_mask, outer_poly, 255)
    ring_mask = (outer_mask > 0) & (inner_mask == 0)
    if np.any(ring_mask):
        fill_bgr = tuple(int(round(v)) for v in np.median(out[ring_mask], axis=0))
    else:
        fill_bgr = (255, 255, 255)

    cv2.fillConvexPoly(out, inner_poly, fill_bgr)
    excl_mask = cv2.dilate(inner_mask, np.ones((9, 9), np.uint8), iterations=1)
    return out, excl_mask


def _find_specimen_roi(
    clean_bgr: np.ndarray,
    excl_mask: np.ndarray,
    mm_per_px: float,
    pad_long_mm: float = 4.0,
    pad_trans_mm: float = 5.0,
) -> tuple[int, int, int, int]:
    """Locate the highest-contrast printed specimen bar outside the ArUco zone with fixed mm padding."""
    gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    work = gray.copy()
    work[excl_mask > 0] = 255
    work[:12, :] = 255
    work[-12:, :] = 255
    work[:, :12] = 255
    work[:, -12:] = 255

    bg = cv2.GaussianBlur(work, (51, 51), 0)
    dark = cv2.subtract(bg, work)
    _, bw = cv2.threshold(dark, 55, 255, cv2.THRESH_BINARY)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n_lbl <= 1:
        _, bw = cv2.threshold(dark, 35, 255, cv2.THRESH_BINARY)
        n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    best_idx = -1
    best_score = -1.0
    for i in range(1, n_lbl):
        bx, by, bwi, bhe, area = stats[i]
        aspect = max(bwi, bhe) / max(1, min(bwi, bhe))
        if area < 80 or aspect < 3.0:
            continue
        comp_dark = float(np.mean(dark[lbl == i]))
        score = float(max(bwi, bhe)) * min(aspect, 40.0) * comp_dark
        if score > best_score:
            best_score = score
            best_idx = i
    if best_idx < 0:
        return 0, 0, w, h

    bx, by, bwi, bhe, _ = stats[best_idx]
    pad_long = int(round(pad_long_mm / max(mm_per_px, 1e-6)))
    pad_trans = int(round(pad_trans_mm / max(mm_per_px, 1e-6)))
    px, py = (pad_long, pad_trans) if bwi >= bhe else (pad_trans, pad_long)
    x0 = max(0, int(bx) - px)
    y0 = max(0, int(by) - py)
    x1 = min(w, int(bx + bwi) + px)
    y1 = min(h, int(by + bhe) + py)
    return x0, y0, x1 - x0, y1 - y0


def analyze_experimental_specimen(
    image_path: str,
    *,
    nominal_width_mm: float,
    nominal_length_mm: float = 50.0,
    marker_size_mm: float = 50.0,
    dictionary_name: str = "DICT_4X4_50",
    profile: str = "auto",
    max_edge: int = 1600,
    trial: int = 1,
    specimen_id: Optional[str] = None,
    ruler_marker_mm: str = "",
    ruler_100mm: str = "",
    notes: str = "",
    overlay_dir: Optional[str] = None,
    roi_mode: str = "none",
    roi: Optional[tuple[int, int, int, int]] = None,
) -> Dict[str, Any]:
    """Run controlled calibration + segmentation + measurement on one experimental specimen."""
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = bgr.shape[:2]
    if max_edge and max(h, w) > max_edge:
        scale = float(max_edge) / float(max(h, w))
        bgr = cv2.resize(
            bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    aruco = detect_aruco_calibration(bgr, marker_size_mm=marker_size_mm, dictionary_name=dictionary_name)
    if not aruco.get("is_calibrated") or aruco.get("marker_corners") is None:
        raise RuntimeError(
            f"ArUco marker ({dictionary_name}, {marker_size_mm} mm) not detected in {image_path}. "
            "Ensure the full 50 mm marker and white quiet zone are visible and sharp."
        )

    working_bgr = bgr
    mm_per_pixel = float(aruco["mm_per_pixel"])
    plane_rectified = False
    rect_corners = aruco["marker_corners"]

    if aruco.get("side_cv", 0.0) > 0.02 and aruco.get("calibration_quality") != "poor":
        rect = rectify_coplanar_image(
            bgr,
            aruco["marker_corners"],
            marker_size_mm=marker_size_mm,
            max_output_edge=max_edge or 2048,
        )
        if rect.get("applied") and rect.get("rectified_image") is not None:
            working_bgr = rect["rectified_image"]
            mm_per_pixel = float(rect["mm_per_pixel"])
            plane_rectified = True
            re_aruco = detect_aruco_calibration(
                working_bgr,
                marker_size_mm=marker_size_mm,
                dictionary_name=dictionary_name,
            )
            if re_aruco.get("is_calibrated") and re_aruco.get("marker_corners") is not None:
                rect_corners = re_aruco["marker_corners"]

    # Mask ArUco marker (+ quiet zone) with local background so marker squares/edges are never segmented
    clean_bgr, aruco_excl_mask = _mask_aruco_region(working_bgr, rect_corners, margin_ratio=0.25)

    roi_box_str = "full"
    proc_bgr = clean_bgr
    proc_excl = aruco_excl_mask
    if roi is not None:
        rx, ry, rw, rh = roi
        proc_bgr = clean_bgr[ry : ry + rh, rx : rx + rw]
        proc_excl = aruco_excl_mask[ry : ry + rh, rx : rx + rw]
        roi_box_str = f"{rx},{ry},{rw},{rh}"
    elif roi_mode == "auto_strip":
        rx, ry, rw, rh = _find_specimen_roi(clean_bgr, aruco_excl_mask, mm_per_pixel)
        proc_bgr = clean_bgr[ry : ry + rh, rx : rx + rw]
        proc_excl = aruco_excl_mask[ry : ry + rh, rx : rx + rw]
        roi_box_str = f"{rx},{ry},{rw},{rh}"

    gray = to_grayscale(proc_bgr)

    active_profile = profile
    if active_profile == "auto":
        routing = select_initial_profile(gray)
        active_profile = routing.get("profile") or routing.get("selected_profile") or "hysteresis_recovery"

    if active_profile == "multiscale_fusion":
        preprocessed = {"original": proc_bgr, "grayscale": gray, "enhanced": gray}
    else:
        denoised = reduce_noise(gray)
        enhanced = enhance_contrast(denoised)
        preprocessed = {"original": proc_bgr, "grayscale": gray, "enhanced": enhanced}
        if active_profile in ("adaptive_recovery", "guided_recovery", "hybrid_recovery"):
            preprocessed["crack_mask"] = adaptive_threshold(enhanced)

    seg = run_segmentation_pipeline(
        preprocessed,
        segmentation_profile=active_profile,
        save_steps=False,
    )
    if seg.get("final_mask") is not None:
        seg["final_mask"][proc_excl > 0] = 0
        seg["overlay"] = create_crack_overlay(proc_bgr, seg["final_mask"])

    if overlay_dir and seg.get("overlay") is not None:
        os.makedirs(overlay_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(image_path))[0]
        cv2.imwrite(os.path.join(overlay_dir, f"{stem}_overlay.png"), seg["overlay"])

    meas = run_measurement_pipeline(seg, save_steps=False)
    meas = calibrate_measurements(meas, mm_per_pixel)

    # Use median/mean width for uniform printed bar comparison alongside max width
    meas_max_w = float(meas.get("max_width_mm") or 0.0)
    meas_mean_w = float(meas.get("mean_width_mm") or 0.0)
    meas_med_w = float(meas.get("median_width_mm") or 0.0)
    meas_len = float(meas.get("total_length_mm") or 0.0)
    obs_len = float(meas.get("observed_length_px") or 0.0) * mm_per_pixel

    w_abs_err = abs(meas_mean_w - nominal_width_mm)
    w_pct_err = (w_abs_err / nominal_width_mm * 100.0) if nominal_width_mm > 0 else 0.0
    l_abs_err = abs(meas_len - nominal_length_mm)
    l_pct_err = (l_abs_err / nominal_length_mm * 100.0) if nominal_length_mm > 0 else 0.0

    return {
        "specimen_id": specimen_id or f"spec_{nominal_width_mm:.1f}mm_t{trial}",
        "image_file": os.path.basename(image_path),
        "trial": trial,
        "nominal_width_mm": round(nominal_width_mm, 3),
        "nominal_length_mm": round(nominal_length_mm, 3),
        "ruler_verified_marker_mm": ruler_marker_mm,
        "ruler_verified_100mm_bar_mm": ruler_100mm,
        "marker_id": aruco.get("marker_id"),
        "calibration_quality": aruco.get("calibration_quality"),
        "plane_rectified": plane_rectified,
        "mm_per_pixel": round(mm_per_pixel, 6),
        "segmentation_profile": active_profile,
        "measured_max_width_mm": round(meas_max_w, 4),
        "measured_mean_width_mm": round(meas_mean_w, 4),
        "measured_median_width_mm": round(meas_med_w, 4),
        "measured_length_mm": round(meas_len, 4),
        "observed_length_mm": round(obs_len, 4),
        "width_abs_error_mm": round(w_abs_err, 4),
        "width_pct_error": round(w_pct_err, 2),
        "length_abs_error_mm": round(l_abs_err, 4),
        "length_pct_error": round(l_pct_err, 2),
        "component_count": int(meas.get("component_count") or 0),
        "roi_box": roi_box_str,
        "notes": notes,
    }


def append_result_csv(row: Dict[str, Any], csv_path: str = DEFAULT_CSV) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    write_header = not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _load_existing_image_files(csv_path: str) -> Set[str]:
    if not os.path.isfile(csv_path):
        return set()
    seen: Set[str] = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("image_file"):
                seen.add(r["image_file"])
    return seen


def _parse_specimen_filename(fname: str) -> Optional[tuple[float, int]]:
    m = re.search(r"specimen_(\d+(?:\.\d+)?)mm_t(\d+)", fname, re.IGNORECASE)
    if not m:
        return None
    return float(m.group(1)), int(m.group(2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled physical specimen measurement validation.")
    parser.add_argument("--image", default=None, help="Path to a single photographed calibration specimen image.")
    parser.add_argument("--input-dir", default=None, help="Directory of specimen_<W>mm_t<N>.* photos for incremental batch.")
    parser.add_argument("--nominal-width-mm", type=float, default=None, help="Nominal printed width in mm (for --image mode).")
    parser.add_argument("--nominal-length-mm", type=float, default=50.0, help="Base nominal printed length in mm (default: 50.0).")
    parser.add_argument("--scale-factor", type=float, default=1.0, help="Uniform print scaling factor (e.g. 0.96 for 96% print).")
    parser.add_argument("--marker-size-mm", type=float, default=50.0, help="Physical ArUco marker side length in mm (default: 50.0).")
    parser.add_argument("--dictionary", default="DICT_4X4_50", help="ArUco dictionary (default: DICT_4X4_50).")
    parser.add_argument("--profile", default="auto", help="Segmentation profile (default: auto).")
    parser.add_argument("--max-edge", type=int, default=1600, help="Max processing long edge in pixels.")
    parser.add_argument("--trial", type=int, default=1, help="Repeatability trial number (1, 2, 3...).")
    parser.add_argument("--specimen-id", default=None, help="Optional specimen identifier.")
    parser.add_argument("--ruler-marker-mm", default="", help="Ruler-measured marker width in mm (optional).")
    parser.add_argument("--ruler-100mm", default="", help="Ruler-measured 100 mm bar length in mm (optional).")
    parser.add_argument("--notes", default="", help="Optional notes (e.g., distance, angle, lighting).")
    parser.add_argument("--csv-out", default=DEFAULT_CSV, help="Output CSV path.")
    parser.add_argument("--overlay-dir", default=DEFAULT_OVERLAY_DIR, help="Directory to save segmentation overlays.")
    parser.add_argument("--roi-mode", default="none", choices=("none", "auto_strip"), help="Specimen ROI extraction protocol.")
    parser.add_argument("--roi", default=None, help="Explicit pixel ROI as x,y,w,h (overrides --roi-mode).")
    parser.add_argument("--no-append", action="store_true", help="Print result without appending to CSV.")
    args = parser.parse_args()

    explicit_roi = None
    if args.roi:
        parts = [int(p.strip()) for p in args.roi.split(",")]
        if len(parts) != 4:
            parser.error("--roi must have 4 comma-separated integers: x,y,w,h")
        explicit_roi = (parts[0], parts[1], parts[2], parts[3])

    if args.input_dir:
        if not os.path.isdir(args.input_dir):
            raise FileNotFoundError(f"Input directory not found: {args.input_dir}")
        existing = set() if args.no_append else _load_existing_image_files(args.csv_out)
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        files = sorted(f for f in os.listdir(args.input_dir) if f.lower().endswith(exts))
        for fname in files:
            if fname in existing:
                print(f"[SKIP] Already recorded in CSV: {fname}")
                continue
            parsed = _parse_specimen_filename(fname)
            if parsed is None:
                print(f"[SKIP] Filename does not match specimen_<W>mm_t<N>.*: {fname}")
                continue
            raw_w, trial_num = parsed
            adj_w = round(raw_w * args.scale_factor, 4)
            adj_l = round(args.nominal_length_mm * args.scale_factor, 4)
            fpath = os.path.join(args.input_dir, fname)
            print(f"\n--- Processing {fname} (strip={raw_w}mm -> adj={adj_w}mm x {adj_l}mm, trial={trial_num}) ---")
            try:
                row = analyze_experimental_specimen(
                    fpath,
                    nominal_width_mm=adj_w,
                    nominal_length_mm=adj_l,
                    marker_size_mm=args.marker_size_mm,
                    dictionary_name=args.dictionary,
                    profile=args.profile,
                    max_edge=args.max_edge,
                    trial=trial_num,
                    specimen_id=f"spec_{raw_w:g}mm_t{trial_num}",
                    ruler_marker_mm=args.ruler_marker_mm,
                    ruler_100mm=args.ruler_100mm,
                    notes=args.notes,
                    overlay_dir=args.overlay_dir,
                    roi_mode=args.roi_mode,
                    roi=explicit_roi,
                )
            except Exception as exc:
                row = {col: "" for col in CSV_COLUMNS}
                row.update(
                    {
                        "specimen_id": f"spec_{raw_w:g}mm_t{trial_num}",
                        "image_file": fname,
                        "trial": trial_num,
                        "nominal_width_mm": adj_w,
                        "nominal_length_mm": adj_l,
                        "ruler_verified_marker_mm": args.ruler_marker_mm,
                        "ruler_verified_100mm_bar_mm": args.ruler_100mm,
                        "notes": f"FAILED: {exc}",
                    }
                )
                print(f"[FAILED] {fname}: {exc}")
            else:
                for k, v in row.items():
                    print(f"  {k:28s}: {v}")
            if not args.no_append:
                append_result_csv(row, args.csv_out)
        if not args.no_append:
            print(f"\nBatch complete. CSV saved at: {args.csv_out}")
        return

    if not args.image or args.nominal_width_mm is None:
        parser.error("Provide either --input-dir or both --image and --nominal-width-mm.")

    row = analyze_experimental_specimen(
        args.image,
        nominal_width_mm=args.nominal_width_mm * args.scale_factor,
        nominal_length_mm=args.nominal_length_mm * args.scale_factor,
        marker_size_mm=args.marker_size_mm,
        dictionary_name=args.dictionary,
        profile=args.profile,
        max_edge=args.max_edge,
        trial=args.trial,
        specimen_id=args.specimen_id,
        ruler_marker_mm=args.ruler_marker_mm,
        ruler_100mm=args.ruler_100mm,
        notes=args.notes,
        overlay_dir=args.overlay_dir,
        roi_mode=args.roi_mode,
        roi=explicit_roi,
    )
    for k, v in row.items():
        print(f"  {k:28s}: {v}")
    if not args.no_append:
        append_result_csv(row, args.csv_out)
        print(f"\nAppended result to: {args.csv_out}")


if __name__ == "__main__":
    main()
