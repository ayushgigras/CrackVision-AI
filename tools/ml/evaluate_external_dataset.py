"""Phase 5: Reusable external validation script for unseen local photographs.

Evaluates photographs under:
  D:\\MINI_PROJECT_2\\External_Validation\\cracked_concrete
  D:\\MINI_PROJECT_2\\External_Validation\\uncracked_concrete
  D:\\MINI_PROJECT_2\\External_Validation\\non_concrete

Exports per-image CSV, confusion matrix, and summary JSON without touching
training or threshold tuning.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import sys
import numpy as np
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipeline_service import PipelineConfig, analyze_image_array

DEFAULT_EXTERNAL_ROOT = r"D:\MINI_PROJECT_2\External_Validation"
CLASSES = ["cracked_concrete", "uncracked_concrete", "non_concrete"]
STATE_TO_CLASS = {
    "crack_like_detected": "cracked_concrete",
    "no_reliable_crack_detected": "uncracked_concrete",
    "unsuitable_input": "non_concrete",
    "uncertain_detection": "uncertain",
}
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CrackGauge integrated pipeline on external photographs.")
    parser.add_argument("--root", default=DEFAULT_EXTERNAL_ROOT, help="External validation root directory")
    parser.add_argument(
        "--out-dir",
        default=os.path.join(PROJECT_ROOT, "docs", "validation", "external"),
        help="Output directory for CSV and summary JSON",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.root):
        print(f"SKIP: External validation directory not found: {args.root}")
        return

    samples = []
    for cls in CLASSES:
        cdir = os.path.join(args.root, cls)
        if not os.path.isdir(cdir):
            continue
        for fname in sorted(os.listdir(cdir)):
            if fname.lower().endswith(VALID_EXTS):
                samples.append((cls, os.path.join(cdir, fname)))

    if not samples:
        print(f"SKIP: No images found under {args.root}/{{{', '.join(CLASSES)}}}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    y_true, y_pred = [], []

    for gt_cls, fpath in samples:
        bgr = cv2.imread(fpath)
        if bgr is None:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            res = analyze_image_array(bgr, PipelineConfig(segmentation_profile="auto", max_processing_edge=1280))
        s = res["summary"]
        rel = s["reliability"]
        ml = rel.get("ml_classification") or {}
        pred_cls = STATE_TO_CLASS[rel["status"]]
        y_true.append(gt_cls)
        y_pred.append(pred_cls)
        rows.append({
            "file_path": fpath,
            "ground_truth": gt_cls,
            "predicted_class": pred_cls,
            "reliability_state": rel["status"],
            "ml_decision_class": ml.get("decision_class"),
            "ml_calibrated_score": ml.get("calibrated_score"),
            "selected_profile": res["segmentation_profile"],
            "flags": ";".join(rel.get("flags") or []),
            "ml_inference_ms": s["timings_ms"].get("ml_inference_ms"),
            "total_ms": s["timings_ms"]["total_ms"],
        })

    csv_path = os.path.join(args.out_dir, "per_image_predictions.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    yt = np.array(y_true)
    yp = np.array(y_pred)
    acc_mask = yp != "uncertain"
    labels_all = CLASSES + ["uncertain"]
    cm = [[int(np.sum((yt == lt) & (yp == lp))) for lp in labels_all] for lt in labels_all]
    per_cls = {}
    for c in CLASSES:
        tp = int(np.sum((yt[acc_mask] == c) & (yp[acc_mask] == c)))
        fp = int(np.sum((yt[acc_mask] != c) & (yp[acc_mask] == c)))
        fn = int(np.sum((yt[acc_mask] == c) & (yp[acc_mask] != c)))
        pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        per_cls[c] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4)}

    summary = {
        "n_images": len(rows),
        "labels_order": labels_all,
        "confusion_matrix": cm,
        "strict_accuracy_abstentions_wrong": round(float(np.mean(yp == yt)), 4),
        "abstention_rate": round(float(np.mean(~acc_mask)), 4),
        "accepted_accuracy": round(float(np.mean(yp[acc_mask] == yt[acc_mask])), 4) if np.any(acc_mask) else 0.0,
        "per_class_on_accepted": per_cls,
        "mean_ml_ms": round(float(np.mean([r["ml_inference_ms"] or 0.0 for r in rows])), 2),
        "mean_total_ms": round(float(np.mean([r["total_ms"] for r in rows])), 2),
    }
    json_path = os.path.join(args.out_dir, "external_validation_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("External validation complete:", json_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
