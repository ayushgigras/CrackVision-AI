"""Validation & benchmark suite for the multiscale_fusion segmentation profile.

Evaluates all 6 profiles on:
  1. Development/tuning image: data/sample_images/debug.jpeg (descriptive only)
  2. Independent annotated real-image pair: data/real_images/00001.jpg + data/ground_truth/00001_mask.png (IoU, Dice, Precision, Recall, F1)
  3. Independent real-image dataset: data/real_images/*.jpg (descriptive metrics only)
  4. Independent synthetic ground-truth benchmarks: hairline, tapered wide, curved/branching, uneven illumination (IoU, Dice, Precision, Recall, width/length error)

Outputs saved under docs/validation/multiscale_fusion/.
"""

from __future__ import annotations

import base64
import csv
import glob
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.measurement import compute_distance_transform, compute_skeleton, measure_crack_lengths, measure_crack_widths
from src.pipeline_service import PipelineConfig, analyze_image_array
from src.segmentation import SEGMENTATION_PROFILES
from src.validation import segmentation_metrics

OUT_DIR = os.path.join(PROJECT_ROOT, "docs", "validation", "multiscale_fusion")


def decode_mask(data_url: str) -> np.ndarray:
    _, b64 = data_url.split(",", 1)
    arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    return img


def decode_bgr(data_url: str) -> np.ndarray:
    _, b64 = data_url.split(",", 1)
    arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def build_synthetic_benchmarks() -> list[dict]:
    cases = []
    rng = np.random.default_rng(123)

    def make_bg(h: int = 360, w: int = 360, mean: int = 172, std: float = 7.0) -> np.ndarray:
        n = rng.normal(mean, std, size=(h, w)).astype(np.float32)
        return cv2.cvtColor(np.clip(n, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # 1. Hairline crack (2 px)
    img1 = make_bg()
    gt1 = np.zeros((360, 360), dtype=np.uint8)
    cv2.line(img1, (40, 180), (320, 180), (40, 40, 40), 2)
    cv2.line(gt1, (40, 180), (320, 180), 255, 2)
    cases.append({"name": "synth_hairline_2px", "img": img1, "gt": gt1})

    # 2. Tapered wide crack (3 to 18 px)
    img2 = make_bg()
    gt2 = np.zeros((360, 360), dtype=np.uint8)
    for x in range(40, 320):
        hw = 1 if x < 130 else (4 if x < 220 else 8)
        cv2.line(img2, (x, 180 - hw), (x, 180 + hw), (30, 30, 30), 1)
        cv2.line(gt2, (x, 180 - hw), (x, 180 + hw), 255, 1)
    cases.append({"name": "synth_tapered_wide", "img": img2, "gt": gt2})

    # 3. Curved & branching crack
    img3 = make_bg()
    gt3 = np.zeros((360, 360), dtype=np.uint8)
    pts = np.array([[40, 60], [110, 130], [180, 180], [250, 260], [310, 310]], dtype=np.int32)
    cv2.polylines(img3, [pts], False, (35, 35, 35), 5)
    cv2.polylines(gt3, [pts], False, 255, 5)
    cv2.line(img3, (180, 180), (290, 90), (35, 35, 35), 4)
    cv2.line(gt3, (180, 180), (290, 90), 255, 4)
    cases.append({"name": "synth_curved_branching", "img": img3, "gt": gt3})

    # 4. Uneven illumination + crack
    x_grad = np.linspace(115, 210, 360, dtype=np.float32)[None, :]
    bg4 = np.repeat(x_grad, 360, axis=0) + rng.normal(0, 5, (360, 360)).astype(np.float32)
    img4 = cv2.cvtColor(np.clip(bg4, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    gt4 = np.zeros((360, 360), dtype=np.uint8)
    cv2.line(img4, (40, 180), (320, 180), (25, 25, 25), 4)
    cv2.line(gt4, (40, 180), (320, 180), 255, 4)
    cases.append({"name": "synth_uneven_lighting", "img": img4, "gt": gt4})

    return cases


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    summary_data: dict = {
        "development_debug_jpeg": {},
        "annotated_real_00001": {},
        "synthetic_benchmarks": {},
        "unannotated_real_dataset_summary": {},
    }

    # ------------------------------------------------------------------
    # 1. debug.jpeg (Development/Tuning Image — Descriptive Only)
    # debug.jpeg is a private field photograph excluded from the public
    # repository.  This section is skipped gracefully when the file is absent.
    # ------------------------------------------------------------------
    debug_path = os.path.join(PROJECT_ROOT, "data", "sample_images", "debug.jpeg")
    if os.path.exists(debug_path):
        debug_bgr = cv2.imread(debug_path)
        debug_panels = [("Original", cv2.cvtColor(debug_bgr, cv2.COLOR_BGR2RGB))]
        for profile in SEGMENTATION_PROFILES:
            res = analyze_image_array(debug_bgr, PipelineConfig(segmentation_profile=profile, max_processing_edge=1280))
            s = res["summary"]
            summary_data["development_debug_jpeg"][profile] = {
                "total_ms": s["timings_ms"]["total_ms"],
                "segmentation_ms": s["timings_ms"]["segmentation_ms"],
                "coverage_percent": round(s["crack_coverage_percent"], 2),
                "crack_pixels": s["crack_pixels"],
                "component_count": s["component_count"],
                "max_width_px": round(s["max_width_px"], 2),
                "mean_width_px": round(s["mean_width_px"], 2),
                "total_length_px": round(s["total_length_px"], 1),
                "morphology_breakdown": s.get("morphology_breakdown"),
            }
            ov = decode_bgr(res["visuals"]["overlay"])
            debug_panels.append((
                f"{profile}\ncov={s['crack_coverage_percent']:.2f}% | comp={s['component_count']} | {s['timings_ms']['total_ms']:.0f}ms",
                cv2.cvtColor(ov, cv2.COLOR_BGR2RGB),
            ))

        fig, axes = plt.subplots(2, 4, figsize=(20, 14))
        for idx, ax in enumerate(axes.flat):
            if idx < len(debug_panels):
                title, img = debug_panels[idx]
                ax.imshow(img)
                ax.set_title(title, fontsize=10, fontweight="bold")
            ax.axis("off")
        plt.suptitle("All 6 Profiles on Development Image (debug.jpeg, 807x1280)", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "debug_6profiles_comparison.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("debug.jpeg multiscale_fusion:", summary_data["development_debug_jpeg"].get("multiscale_fusion"))
    else:
        print("SKIP: debug.jpeg not present (private field photo, excluded from public repository).")
        summary_data["development_debug_jpeg"] = {"skipped": "debug.jpeg not available on this machine"}

    # ------------------------------------------------------------------
    # 2. Independent Annotated Real Image: 00001.jpg + 00001_mask.png
    # ------------------------------------------------------------------
    real1_path = os.path.join(PROJECT_ROOT, "data", "real_images", "00001.jpg")
    gt1_path = os.path.join(PROJECT_ROOT, "data", "ground_truth", "00001_mask.png")
    real1_bgr = cv2.imread(real1_path)
    gt1_mask = cv2.imread(gt1_path, cv2.IMREAD_GRAYSCALE)
    gt1_skel = compute_skeleton(gt1_mask)
    gt1_dist = compute_distance_transform(gt1_mask)
    gt1_w = measure_crack_widths(gt1_mask, gt1_skel, gt1_dist)
    gt1_l = measure_crack_lengths(gt1_mask, gap_closing_ksize=7, gap_closing_iters=1, enable_gap_closing=True)

    real1_panels = [("00001.jpg + GT Mask", cv2.cvtColor(real1_bgr, cv2.COLOR_BGR2RGB))]
    for profile in SEGMENTATION_PROFILES:
        res = analyze_image_array(real1_bgr, PipelineConfig(segmentation_profile=profile, max_processing_edge=1280))
        pred_mask = decode_mask(res["visuals"]["crack_mask"])
        m = segmentation_metrics(pred_mask, gt1_mask)
        s = res["summary"]
        summary_data["annotated_real_00001"][profile] = {
            "iou": round(m["iou"], 4),
            "dice": round(m["dice"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f1": round(m["f1"], 4),
            "total_ms": s["timings_ms"]["total_ms"],
            "max_width_err_px": round(abs(s["max_width_px"] - gt1_w["max_width_px"]), 2),
            "mean_width_err_px": round(abs(s["mean_width_px"] - gt1_w["mean_width_px"]), 2),
            "length_err_px": round(abs(s["total_length_px"] - gt1_l["total_length_px"]), 1),
        }
        ov = decode_bgr(res["visuals"]["overlay"])
        real1_panels.append((
            f"{profile}\nIoU={m['iou']:.3f} Dice={m['dice']:.3f} R={m['recall']:.3f}",
            cv2.cvtColor(ov, cv2.COLOR_BGR2RGB),
        ))

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    for idx, ax in enumerate(axes.flat):
        if idx < len(real1_panels):
            title, img = real1_panels[idx]
            ax.imshow(img)
            ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.suptitle("Annotated Real Image 00001.jpg: 6-Profile Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "real_00001_6profiles.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Synthetic Ground-Truth Benchmarks (4 controlled cases x 6 profiles)
    # ------------------------------------------------------------------
    for case in build_synthetic_benchmarks():
        cname = case["name"]
        cimg, cgt = case["img"], case["gt"]
        gt_skel = compute_skeleton(cgt)
        gt_dist = compute_distance_transform(cgt)
        gt_w = measure_crack_widths(cgt, gt_skel, gt_dist)
        gt_l = measure_crack_lengths(cgt, gap_closing_ksize=7, gap_closing_iters=1, enable_gap_closing=True)

        summary_data["synthetic_benchmarks"][cname] = {}
        for profile in SEGMENTATION_PROFILES:
            res = analyze_image_array(cimg, PipelineConfig(segmentation_profile=profile, max_processing_edge=1280))
            pred = decode_mask(res["visuals"]["crack_mask"])
            m = segmentation_metrics(pred, cgt)
            s = res["summary"]
            summary_data["synthetic_benchmarks"][cname][profile] = {
                "iou": round(m["iou"], 4),
                "dice": round(m["dice"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "max_width_err_px": round(abs(s["max_width_px"] - gt_w["max_width_px"]), 2),
                "length_err_px": round(abs(s["total_length_px"] - gt_l["total_length_px"]), 1),
                "total_ms": s["timings_ms"]["total_ms"],
            }

    # ------------------------------------------------------------------
    # 4. Unannotated Real-Image Dataset (19 images in data/real_images/)
    # ------------------------------------------------------------------
    real_paths = sorted(glob.glob(os.path.join(PROJECT_ROOT, "data", "real_images", "*.jpg")))
    real_rows = []
    for rp in real_paths:
        r_bgr = cv2.imread(rp)
        r_name = os.path.basename(rp)
        for profile in ("baseline", "hysteresis_recovery", "hybrid_recovery", "multiscale_fusion"):
            res = analyze_image_array(r_bgr, PipelineConfig(segmentation_profile=profile, max_processing_edge=1280))
            s = res["summary"]
            real_rows.append({
                "image": r_name,
                "profile": profile,
                "coverage_percent": round(s["crack_coverage_percent"], 2),
                "components": s["component_count"],
                "max_width_px": round(s["max_width_px"], 2),
                "total_length_px": round(s["total_length_px"], 1),
                "total_ms": s["timings_ms"]["total_ms"],
            })

    with open(os.path.join(OUT_DIR, "real_images_descriptive.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(real_rows[0].keys()))
        writer.writeheader()
        writer.writerows(real_rows)

    for profile in ("baseline", "hysteresis_recovery", "hybrid_recovery", "multiscale_fusion"):
        subset = [r for r in real_rows if r["profile"] == profile]
        summary_data["unannotated_real_dataset_summary"][profile] = {
            "num_images": len(subset),
            "mean_coverage_percent": round(float(np.mean([r["coverage_percent"] for r in subset])), 2),
            "median_coverage_percent": round(float(np.median([r["coverage_percent"] for r in subset])), 2),
            "mean_components": round(float(np.mean([r["components"] for r in subset])), 1),
            "mean_total_ms": round(float(np.mean([r["total_ms"] for r in subset])), 1),
        }

    with open(os.path.join(OUT_DIR, "validation_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print("=== VALIDATION COMPLETE ===")
    print("debug.jpeg multiscale_fusion:", summary_data["development_debug_jpeg"]["multiscale_fusion"])
    print("00001.jpg multiscale_fusion:", summary_data["annotated_real_00001"]["multiscale_fusion"])
    print("Real dataset summary:", summary_data["unannotated_real_dataset_summary"])


if __name__ == "__main__":
    main()
