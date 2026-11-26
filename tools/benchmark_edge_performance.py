"""Reproducible Edge Performance & Resolution Benchmark for CrackGauge.

Benchmarks the CrackGauge pipeline across bounded processing resolutions
(1024, 1280, 1600, 2048, and optional full-resolution native) on a
high-resolution concrete crack image (default: synthetic 16 MP 4000x4000
textured concrete surface with a calibrated ArUco marker and known crack).

Can also be run directly on Raspberry Pi 5 hardware to record real ARM64 timings:
    ./venv/bin/python tools/benchmark_edge_performance.py --include-full
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Optional

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.pipeline_service import PipelineConfig, analyze_image_array


def generate_16mp_test_image(
    width: int = 4000,
    height: int = 4000,
    marker_size_px: int = 400,
    crack_width_px: int = 16,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Generate a deterministic 16 MP textured concrete image with crack + ArUco marker."""
    rng = np.random.default_rng(seed)
    # Concrete-like textured background (mean ~175, aggregate speckle)
    base = np.full((height, width, 3), 178, dtype=np.uint8)
    noise = rng.normal(0, 14, size=(height, width, 1)).astype(np.int16)
    img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add a 50 mm ArUco DICT_4X4_50 marker with white quiet border in top-left
    if hasattr(cv2, "aruco"):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker_gray = cv2.aruco.generateImageMarker(dictionary, 0, marker_size_px)
        pad = marker_size_px // 5
        x0, y0 = 180, 180
        cv2.rectangle(
            img,
            (x0 - pad, y0 - pad),
            (x0 + marker_size_px + pad, y0 + marker_size_px + pad),
            (245, 245, 245),
            -1,
        )
        img[y0 : y0 + marker_size_px, x0 : x0 + marker_size_px] = cv2.cvtColor(
            marker_gray, cv2.COLOR_GRAY2BGR
        )

    # Draw a diagonal + branching dark concrete crack (known geometry)
    pts = [
        (700, 900),
        (1450, 1550),
        (2300, 2100),
        (3200, 2950),
    ]
    for p1, p2 in zip(pts[:-1], pts[1:]):
        cv2.line(img, p1, p2, (28, 28, 28), thickness=crack_width_px, lineType=cv2.LINE_AA)

    # Branching secondary fissure
    cv2.line(img, (1850, 1810), (2450, 1300), (35, 35, 35), thickness=max(6, crack_width_px // 2), lineType=cv2.LINE_AA)

    true_mm_per_orig_px = 50.0 / float(marker_size_px)
    meta = {
        "width": width,
        "height": height,
        "megapixels": round((width * height) / 1_000_000.0, 2),
        "marker_size_mm": 50.0,
        "marker_size_px": marker_size_px,
        "true_mm_per_orig_px": true_mm_per_orig_px,
        "expected_max_width_mm": round(crack_width_px * true_mm_per_orig_px, 3),
    }
    return img, meta


def run_benchmark(
    image_bgr: np.ndarray,
    resolutions: list[Optional[int]],
    profile: str = "baseline",
    marker_size_mm: Optional[float] = 50.0,
) -> list[dict]:
    """Run analyze_image_array across target resolutions and collect timings & metrics."""
    rows = []
    for edge in resolutions:
        cfg = PipelineConfig(
            segmentation_profile=profile,
            marker_size_mm=marker_size_mm,
            max_processing_edge=edge,
        )
        t0 = time.perf_counter()
        res = analyze_image_array(image_bgr, cfg, image_name=f"bench_{edge or 'full'}")
        wall_ms = (time.perf_counter() - t0) * 1000.0

        summary = res["summary"]
        proc_dim = res["processing_dimensions"]
        cal = summary["calibration"]
        timings = summary["timings_ms"]
        rows.append({
            "max_processing_edge": edge if edge is not None else "full",
            "proc_dims": f"{proc_dim['width']}x{proc_dim['height']}",
            "wall_ms": round(wall_ms, 1),
            "timings_ms": timings,
            "crack_pixels": summary.get("crack_pixels"),
            "skeleton_points": summary.get("skeleton_points"),
            "raw_components": summary.get("raw_component_count"),
            "components": summary.get("component_count"),
            "is_calibrated": cal.get("is_calibrated"),
            "max_width_mm": summary.get("max_width_mm"),
            "total_length_mm": summary.get("total_length_mm"),
            "max_width_px": summary.get("max_width_px"),
            "total_length_px": summary.get("total_length_px"),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="CrackGauge Edge Performance Benchmark")
    parser.add_argument("--image", type=str, default=None, help="Optional path to real high-res image")
    parser.add_argument("--profile", type=str, default="baseline", help="Segmentation profile")
    parser.add_argument("--marker-size-mm", type=float, default=50.0, help="ArUco marker size in mm (0 to disable)")
    parser.add_argument("--include-full", action="store_true", help="Also benchmark native full resolution")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        meta = {"source": args.image, "width": img.shape[1], "height": img.shape[0]}
    else:
        print("Generating deterministic 16 MP (4000x4000) concrete + ArUco test image...")
        img, meta = generate_16mp_test_image()

    resolutions: list[Optional[int]] = [1024, 1280, 1600, 2048]
    if args.include_full:
        resolutions.append(None)

    marker_mm = args.marker_size_mm if args.marker_size_mm > 0 else None
    print(
        f"Running benchmark on {platform.machine()} ({platform.platform()}) | "
        f"Input: {meta['width']}x{meta['height']} | Profile: {args.profile}"
    )
    rows = run_benchmark(img, resolutions, profile=args.profile, marker_size_mm=marker_mm)

    print("\nEdge | Proc Dims | Wall(ms) | Prep(ms) | Seg(ms) | Meas(ms) | Vis(ms) | RawComps | MaxW(mm) | Len(mm)")
    print("-" * 105)
    for r in rows:
        t = r["timings_ms"]
        print(
            f"{str(r['max_processing_edge']):>4} | {r['proc_dims']:>9} | "
            f"{r['wall_ms']:>8.1f} | {t['preprocessing_ms']:>8.1f} | "
            f"{t['segmentation_ms']:>7.1f} | {t['measurement_ms']:>8.1f} | "
            f"{t['visual_encoding_ms']:>7.1f} | {str(r['raw_components']):>8} | "
            f"{str(r['max_width_mm']):>8} | {str(r['total_length_mm']):>7}"
        )

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as fh:
            json.dump({"platform": platform.platform(), "arch": platform.machine(), "meta": meta, "results": rows}, fh, indent=2)
        print(f"\nSaved benchmark results to {args.output_json}")


if __name__ == "__main__":
    main()
