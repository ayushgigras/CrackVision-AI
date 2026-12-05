"""Phase 2: Comprehensive GO/NO-GO regression evaluation of bounded interior hole-filling."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import time
import cv2
import numpy as np

PROJECT_ROOT = r"D:\MINI_PROJECT_2\CrackGauge"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.measurement import compute_skeleton, measure_crack_lengths, measure_crack_widths
from src.pipeline_service import PipelineConfig, analyze_image_array
from src.reliability import assess_detection_reliability, assess_input_suitability
from src.validation import segmentation_metrics

OUT_DIR = os.path.join(PROJECT_ROOT, "docs", "validation", "hole_filling_regression")
os.makedirs(OUT_DIR, exist_ok=True)


def fill_bounded_holes(mask_u8: np.ndarray, max_hole_area: int = 5000) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    bin_u8 = (mask_u8 > 0).astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(bin_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = bin_u8.copy()
    if hierarchy is not None:
        for idx, h_info in enumerate(hierarchy[0]):
            if h_info[3] != -1:
                area = abs(cv2.contourArea(contours[idx]))
                if area <= max_hole_area:
                    cv2.drawContours(out, contours, idx, 255, thickness=-1)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return out, dt_ms


def decode_mask(data_url: str) -> np.ndarray:
    _, b64 = data_url.split(",", 1)
    arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)


def skel_branches(mask_u8: np.ndarray) -> int:
    sk = (compute_skeleton(mask_u8) > 0).astype(np.uint8)
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    nbrs = cv2.filter2D(sk, cv2.CV_8U, k, borderType=cv2.BORDER_CONSTANT)
    return int(np.sum((sk > 0) & (nbrs >= 3)))


def compare_mask_pair(name: str, bgr: np.ndarray | None, mask_before: np.ndarray, gt: np.ndarray | None = None) -> dict:
    mask_after, hf_ms = fill_bounded_holes(mask_before, max_hole_area=5000)
    changed_px = int(np.count_nonzero((mask_after > 0) ^ (mask_before > 0)))
    before_px = max(1, int(np.count_nonzero(mask_before > 0)))
    with contextlib.redirect_stdout(io.StringIO()):
        wb = measure_crack_widths(mask_before)
        wa = measure_crack_widths(mask_after)
        lb = measure_crack_lengths(mask_before, enable_gap_closing=True)
        la = measure_crack_lengths(mask_after, enable_gap_closing=True)
        br_b = skel_branches(mask_before)
        br_a = skel_branches(mask_after)

    out = {
        "name": name,
        "changed_px": changed_px,
        "changed_pct": round(changed_px / before_px * 100.0, 2),
        "hf_ms": round(hf_ms, 3),
        "w_mean_before": round(float(wb["mean_width_px"]), 2),
        "w_mean_after": round(float(wa["mean_width_px"]), 2),
        "w_max_before": round(float(wb["max_width_px"]), 2),
        "w_max_after": round(float(wa["max_width_px"]), 2),
        "len_before": round(float(lb["total_length_px"]), 2),
        "len_after": round(float(la["total_length_px"]), 2),
        "branches_before": br_b,
        "branches_after": br_a,
    }
    if gt is not None:
        mb = segmentation_metrics(mask_before, gt)
        ma = segmentation_metrics(mask_after, gt)
        out["iou_before"] = round(mb["iou"], 4)
        out["iou_after"] = round(ma["iou"], 4)
        out["dice_before"] = round(mb["dice"], 4)
        out["dice_after"] = round(ma["dice"], 4)
    if bgr is not None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        suit = assess_input_suitability(bgr, gray)
        rb = assess_detection_reliability(bgr, gray, mask_before, lb.get("components", []), lb, suitability=suit)
        ra = assess_detection_reliability(bgr, gray, mask_after, la.get("components", []), la, suitability=suit)
        out["rel_before"] = rb["status"]
        out["rel_after"] = ra["status"]
    return out


def main() -> None:
    report = {}

    # 1 & 2. 19 SDNET2018 + 00001_mask.png
    real_dir = os.path.join(PROJECT_ROOT, "data", "real_images")
    gt_00001 = cv2.imread(os.path.join(PROJECT_ROOT, "data", "ground_truth", "00001_mask.png"), cv2.IMREAD_GRAYSCALE)
    sdnet = []
    for fn in sorted(os.listdir(real_dir)):
        if not fn.endswith(".jpg"):
            continue
        bgr = cv2.imread(os.path.join(real_dir, fn))
        with contextlib.redirect_stdout(io.StringIO()):
            res = analyze_image_array(bgr, PipelineConfig(segmentation_profile="auto", max_processing_edge=1280))
        m = decode_mask(res["visuals"]["crack_mask"])
        sdnet.append(compare_mask_pair(fn, bgr, m, gt_00001 if fn == "00001.jpg" else None))
    report["sdnet2018_19"] = sdnet
    changed_sdnet = [r for r in sdnet if r["changed_px"] > 0]
    print(f"[1-2] SDNET2018 (19): {len(changed_sdnet)}/19 masks changed; 00001 IoU {sdnet[0]['iou_before']}->{sdnet[0]['iou_after']}, Dice {sdnet[0]['dice_before']}->{sdnet[0]['dice_after']}")

    # 3. Rough-wall debug.jpeg
    dbg = cv2.imread(os.path.join(PROJECT_ROOT, ".local_archive", "field_photos", "debug.jpeg"))
    with contextlib.redirect_stdout(io.StringIO()):
        r_dbg = analyze_image_array(dbg, PipelineConfig(segmentation_profile="auto", max_processing_edge=1280))
    dbg_cmp = compare_mask_pair("debug.jpeg", dbg, decode_mask(r_dbg["visuals"]["crack_mask"]))
    report["debug_jpeg"] = dbg_cmp
    print(f"[3] debug.jpeg: changed_px={dbg_cmp['changed_px']} ({dbg_cmp['changed_pct']}%), len {dbg_cmp['len_before']}->{dbg_cmp['len_after']}, rel {dbg_cmp['rel_before']}->{dbg_cmp['rel_after']}")

    # 4, 5, 6. Synthetic topologies: straight, curved, parallel, intersecting, branching, closed-loop, cavity/spall
    syn_cases = []
    # Straight
    m1 = np.zeros((240, 260), dtype=np.uint8); cv2.line(m1, (30, 120), (230, 120), 255, 6)
    syn_cases.append(("syn_straight", m1))
    # Curved
    m2 = np.zeros((240, 260), dtype=np.uint8)
    pts = np.array([[30 + i, int(120 + 40 * np.sin(i * np.pi / 200.0))] for i in range(201)], dtype=np.int32)
    cv2.polylines(m2, [pts], False, 255, 6)
    syn_cases.append(("syn_curved", m2))
    # Parallel
    m3 = np.zeros((240, 260), dtype=np.uint8); cv2.line(m3, (40, 80), (220, 80), 255, 5); cv2.line(m3, (40, 160), (220, 160), 255, 5)
    syn_cases.append(("syn_parallel", m3))
    # Intersecting X
    m4 = np.zeros((240, 260), dtype=np.uint8); cv2.line(m4, (40, 40), (220, 200), 255, 5); cv2.line(m4, (40, 200), (220, 40), 255, 5)
    syn_cases.append(("syn_intersecting", m4))
    # Branching T/Y
    m5 = np.zeros((240, 260), dtype=np.uint8); cv2.line(m5, (30, 120), (230, 120), 255, 5); cv2.line(m5, (130, 120), (130, 220), 255, 5)
    syn_cases.append(("syn_branching", m5))
    # Closed-loop crack around intact concrete island (e.g. 60x60 ring, 5px wall -> hole area ~2500 px <= 5000!)
    m6 = np.zeros((240, 260), dtype=np.uint8); cv2.rectangle(m6, (90, 80), (150, 140), 255, 5)
    syn_cases.append(("syn_closed_loop_crack", m6))
    # Cavity + spall with small internal aggregate island
    m7 = np.zeros((240, 260), dtype=np.uint8); cv2.circle(m7, (130, 120), 28, 255, -1); cv2.circle(m7, (130, 120), 10, 0, -1)
    syn_cases.append(("syn_cavity_spall_island", m7))

    syn_out = [compare_mask_pair(n, None, m) for n, m in syn_cases]
    report["synthetic_topologies"] = syn_out
    for r in syn_out:
        print(f"[4-6] {r['name']:24s}: changed_px={r['changed_px']:4d}, w_mean {r['w_mean_before']}->{r['w_mean_after']}, len {r['len_before']}->{r['len_after']}")

    # 8. Recovered tile-joint and non-concrete regression cases
    rec_dir = os.path.join(PROJECT_ROOT, ".local_archive", "recovered_regression_cases")
    rec_targets = [
        ("tile_fp_9411", "9411d92c_17962830158682428472377939678777.png"),
        ("latency_1d85", "1d859e7d_17962822823651428141375215992802.png"),
        ("desk_or_wall_6ec5", "6ec58e58_17962791722552021144690104763692.png"),
    ]
    rec_out = []
    for label, fn in rec_targets:
        bgr = cv2.imread(os.path.join(rec_dir, fn))
        with contextlib.redirect_stdout(io.StringIO()):
            res = analyze_image_array(bgr, PipelineConfig(segmentation_profile="auto", max_processing_edge=1280))
        rc = compare_mask_pair(label, bgr, decode_mask(res["visuals"]["crack_mask"]))
        rec_out.append(rc)
        print(f"[8] {label:20s}: changed_px={rc['changed_px']}, len {rc['len_before']}->{rc['len_after']}, rel {rc['rel_before']}->{rc['rel_after']}")
    report["recovered_cases"] = rec_out

    with open(os.path.join(OUT_DIR, "hole_filling_regression.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Saved:", os.path.join(OUT_DIR, "hole_filling_regression.json"))


if __name__ == "__main__":
    main()
