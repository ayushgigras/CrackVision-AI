"""Phase 4: End-to-end validation of the integrated hybrid ML + Classical CV pipeline."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import numpy as np
import pandas as pd
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipeline_service import PipelineConfig, analyze_image_array
from src.validation import segmentation_metrics
from tests.test_auto_and_reliability import _concrete_bg, _make_wood_table_with_cable, _make_tile_grid

MANIFEST_PATH = os.path.join(PROJECT_ROOT, "ml_datasets", "dataset_manifest.csv")
OUT_JSON = os.path.join(PROJECT_ROOT, "docs", "validation", "ml_integration", "integrated_validation_results.json")

STATE_TO_3 = {
    "crack_like_detected": "cracked_concrete",
    "no_reliable_crack_detected": "uncracked_concrete",
    "unsuitable_input": "non_concrete_unsuitable",
    "uncertain_detection": "uncertain",
}


def run_quiet(bgr: np.ndarray, profile: str = "auto") -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return analyze_image_array(bgr, PipelineConfig(segmentation_profile=profile, max_processing_edge=1280))


def decode_mask(data_url: str) -> np.ndarray:
    _, b64 = data_url.split(",", 1)
    arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)


def main() -> None:
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    report: dict = {}

    # 1. 19 SDNET2018 real images + 00001_mask.png IoU/Dice
    real_dir = os.path.join(PROJECT_ROOT, "data", "real_images")
    gt_00001 = cv2.imread(os.path.join(PROJECT_ROOT, "data", "ground_truth", "00001_mask.png"), cv2.IMREAD_GRAYSCALE)
    sdnet_rows = []
    for fname in sorted(os.listdir(real_dir)):
        if not fname.endswith(".jpg"):
            continue
        res = run_quiet(cv2.imread(os.path.join(real_dir, fname)), "auto")
        s = res["summary"]
        rel = s["reliability"]
        row = {
            "id": fname,
            "state": rel["status"],
            "ml_class": (rel.get("ml_classification") or {}).get("decision_class"),
            "ml_score": (rel.get("ml_classification") or {}).get("calibrated_score"),
            "selected_profile": res["segmentation_profile"],
            "ml_ms": s["timings_ms"].get("ml_inference_ms"),
            "total_ms": s["timings_ms"]["total_ms"],
        }
        if fname == "00001.jpg" and gt_00001 is not None:
            m = segmentation_metrics(decode_mask(res["visuals"]["crack_mask"]), gt_00001)
            row["iou"] = round(m["iou"], 4)
            row["dice"] = round(m["dice"], 4)
        sdnet_rows.append(row)
    report["sdnet2018_19"] = sdnet_rows

    # 2. Rough-wall debug.jpeg
    dbg_path = os.path.join(PROJECT_ROOT, ".local_archive", "field_photos", "debug.jpeg")
    if os.path.exists(dbg_path):
        r_dbg = run_quiet(cv2.imread(dbg_path), "auto")
        s = r_dbg["summary"]
        rel = s["reliability"]
        report["debug_jpeg"] = {
            "state": rel["status"],
            "flags": rel["flags"],
            "ml_class": (rel.get("ml_classification") or {}).get("decision_class"),
            "ml_score": (rel.get("ml_classification") or {}).get("calibrated_score"),
            "selected_profile": r_dbg["segmentation_profile"],
            "max_width_px": s["max_width_px"],
            "total_length_px": s["total_length_px"],
            "ml_ms": s["timings_ms"].get("ml_inference_ms"),
            "total_ms": s["timings_ms"]["total_ms"],
        }

    # 3. Synthetic positive & negative fixtures
    hair = _concrete_bg(360, 360, 1, 4.0)
    cv2.line(hair, (30, 180), (330, 180), (35, 35, 35), 2)
    wide = _concrete_bg(360, 360, 2, 6.0)
    cv2.line(wide, (40, 180), (320, 180), (25, 25, 25), 16)
    fabric = np.full((320, 320, 3), 160, dtype=np.uint8)
    for y in range(0, 320, 6):
        fabric[y : y + 2, :] = (115, 130, 165)
    for x in range(0, 320, 6):
        fabric[:, x : x + 2] = (115, 130, 165)
    scene = np.full((360, 480, 3), 210, dtype=np.uint8)
    scene[20:100, 180:360] = (238, 238, 235)
    cv2.rectangle(scene, (180, 20), (360, 100), (140, 140, 140), 2)
    scene[120:360, 20:160] = (45, 85, 145)
    scene[170:360, 180:340] = (150, 65, 40)
    scene[110:170, 230:290] = (120, 150, 195)

    fixtures = [
        ("pos_hairline_2px", hair),
        ("pos_wide_16px", wide),
        ("neg_wood_cable", _make_wood_table_with_cable()),
        ("neg_tile_grid", _make_tile_grid()),
        ("neg_fabric_weave", fabric),
        ("neg_blank_wall", np.full((320, 320, 3), 205, dtype=np.uint8)),
        ("neg_uncracked_rough_concrete", _concrete_bg(360, 360, 99, 14.0)),
        ("neg_heterogeneous_room", scene),
    ]
    fix_rows = []
    for nm, img in fixtures:
        r = run_quiet(img, "auto")
        s = r["summary"]
        rel = s["reliability"]
        fix_rows.append({
            "id": nm,
            "state": rel["status"],
            "flags": rel["flags"],
            "ml_class": (rel.get("ml_classification") or {}).get("decision_class"),
            "crack_pixels": s["crack_pixels"],
            "max_width_px": s["max_width_px"],
            "ml_ms": s["timings_ms"].get("ml_inference_ms"),
            "total_ms": s["timings_ms"]["total_ms"],
        })
    report["synthetic_fixtures"] = fix_rows

    # 4. Same 300-image held-out comparison subset (100/class)
    if os.path.exists(MANIFEST_PATH):
        classes = ["cracked_concrete", "uncracked_concrete", "non_concrete_unsuitable"]
        df = pd.read_csv(MANIFEST_PATH)
        test_df = df[df["split"] == "test"]
        sub_df = pd.concat([test_df[test_df["label"] == c].sample(n=100, random_state=42) for c in classes], ignore_index=True)

        y_true = []
        y_pred = []
        ml_times = []
        tot_times = []
        errs = []
        for _, row in sub_df.iterrows():
            bgr = cv2.imread(row["file_path"])
            r = run_quiet(bgr, "auto")
            s = r["summary"]
            gt = row["label"]
            pred = STATE_TO_3[s["reliability"]["status"]]
            y_true.append(gt)
            y_pred.append(pred)
            ml_times.append(float(s["timings_ms"].get("ml_inference_ms") or 0.0))
            tot_times.append(float(s["timings_ms"]["total_ms"]))
            if pred != gt:
                errs.append({
                    "file": row["file_path"],
                    "gt": gt,
                    "pred": pred,
                    "flags": s["reliability"]["flags"],
                })

        y_t = np.array(y_true)
        y_p = np.array(y_pred)
        acc_mask = y_p != "uncertain"
        strict_acc = float(np.mean(y_p == y_t))
        abst_rate = float(np.mean(~acc_mask))
        accepted_acc = float(np.mean(y_p[acc_mask] == y_t[acc_mask])) if np.any(acc_mask) else 0.0
        labels_all = classes + ["uncertain"]
        cm_strict = [[int(np.sum((y_t == lt) & (y_p == lp))) for lp in labels_all] for lt in labels_all]
        per_cls = {}
        for c in classes:
            tp = int(np.sum((y_t[acc_mask] == c) & (y_p[acc_mask] == c)))
            fp = int(np.sum((y_t[acc_mask] != c) & (y_p[acc_mask] == c)))
            fn = int(np.sum((y_t[acc_mask] == c) & (y_p[acc_mask] != c)))
            pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
            per_cls[c] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4)}

        report["heldout_300_integrated"] = {
            "n": len(sub_df),
            "labels_order": labels_all,
            "confusion_matrix_3x4": cm_strict,
            "strict_accuracy_abstentions_wrong": round(strict_acc, 4),
            "abstention_rate": round(abst_rate, 4),
            "accepted_coverage": round(float(np.mean(acc_mask)), 4),
            "accepted_accuracy": round(accepted_acc, 4),
            "per_class_on_accepted": per_cls,
            "mean_ml_ms": round(float(np.mean(ml_times)), 2),
            "mean_total_ms": round(float(np.mean(tot_times)), 2),
            "non_exact_examples_sample": errs[:15],
        }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== SDNET2018 19 IMAGES ===")
    from collections import Counter
    print("States:", Counter(r["state"] for r in sdnet_rows))
    print("00001.jpg:", next(r for r in sdnet_rows if r["id"] == "00001.jpg"))
    print("\n=== DEBUG.JPEG ===")
    print(json.dumps(report.get("debug_jpeg"), indent=2))
    print("\n=== FIXTURES ===")
    for r in fix_rows:
        print(f"  {r['id']:28s} -> {r['state']:26s} | ml={str(r['ml_class']):23s} | flags={r['flags']} | ms={r['total_ms']}")
    print("\n=== HELDOUT 300 INTEGRATED ===")
    print(json.dumps(report.get("heldout_300_integrated"), indent=2))


if __name__ == "__main__":
    main()
