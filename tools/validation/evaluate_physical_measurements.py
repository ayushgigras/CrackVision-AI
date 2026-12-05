"""Evaluate physical calibration & measurement validation CSV results.

Computes per-specimen and overall metrics:
- Absolute error (mm) and Percentage error (%) for width (mean/median/max) and length
- MAE (Mean Absolute Error, mm)
- RMSE (Root Mean Square Error, mm)
- Repeatability (trial-to-trial SD in mm and CV% per nominal specimen width)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CSV = os.path.join(
    PROJECT_ROOT,
    "docs",
    "validation",
    "physical_calibration",
    "physical_measurement_results.csv",
)


def evaluate_csv(csv_path: str, width_metric: str = "measured_mean_width_mm") -> Dict[str, Any]:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    rows: List[Dict[str, Any]] = []
    failed_files: List[str] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if not r.get(width_metric) or not r.get("nominal_width_mm"):
                if r.get("image_file"):
                    failed_files.append(f"{r['image_file']}: {r.get('notes') or 'missing measurement'}")
                continue
            rows.append(r)

    if not rows:
        raise ValueError(f"No populated measurement rows found in {csv_path}")

    w_errs: List[float] = []
    w_pct_errs: List[float] = []
    l_errs: List[float] = []
    l_pct_errs: List[float] = []
    by_nominal: Dict[float, List[Dict[str, float]]] = defaultdict(list)

    for r in rows:
        nom_w = float(r["nominal_width_mm"])
        nom_l = float(r.get("nominal_length_mm") or 50.0)
        meas_w = float(r[width_metric])
        meas_l = float(r["measured_length_mm"])

        we = meas_w - nom_w
        le = meas_l - nom_l
        w_errs.append(we)
        w_pct_errs.append(abs(we) / nom_w * 100.0 if nom_w > 0 else 0.0)
        l_errs.append(le)
        l_pct_errs.append(abs(le) / nom_l * 100.0 if nom_l > 0 else 0.0)
        by_nominal[nom_w].append({"meas_w": meas_w, "meas_l": meas_l, "abs_err_w": abs(we), "abs_err_l": abs(le)})

    w_arr = np.asarray(w_errs, dtype=np.float64)
    l_arr = np.asarray(l_errs, dtype=np.float64)

    per_width = {}
    for nom_w in sorted(by_nominal.keys()):
        items = by_nominal[nom_w]
        vals_w = np.asarray([x["meas_w"] for x in items], dtype=np.float64)
        vals_l = np.asarray([x["meas_l"] for x in items], dtype=np.float64)
        errs_w = vals_w - nom_w
        rep_sd = float(np.std(vals_w, ddof=1)) if len(vals_w) > 1 else 0.0
        mean_w = float(np.mean(vals_w))
        per_width[f"{nom_w:.2f}mm"] = {
            "n_trials": int(len(items)),
            "mean_measured_width_mm": round(mean_w, 4),
            "width_mae_mm": round(float(np.mean(np.abs(errs_w))), 4),
            "width_rmse_mm": round(float(np.sqrt(np.mean(errs_w ** 2))), 4),
            "width_mean_pct_error": round(float(np.mean(np.abs(errs_w) / nom_w * 100.0)), 2),
            "repeatability_sd_mm": round(rep_sd, 4),
            "repeatability_cv_pct": round((rep_sd / mean_w * 100.0) if mean_w > 1e-9 else 0.0, 2),
            "mean_measured_length_mm": round(float(np.mean(vals_l)), 4),
        }

    return {
        "n_measurements": len(rows),
        "n_failed_rows": len(failed_files),
        "failed_rows": failed_files,
        "width_metric_used": width_metric,
        "overall": {
            "width_mae_mm": round(float(np.mean(np.abs(w_arr))), 4),
            "width_rmse_mm": round(float(np.sqrt(np.mean(w_arr ** 2))), 4),
            "width_mean_pct_error": round(float(np.mean(w_pct_errs)), 2),
            "length_mae_mm": round(float(np.mean(np.abs(l_arr))), 4),
            "length_rmse_mm": round(float(np.sqrt(np.mean(l_arr ** 2))), 4),
            "length_mean_pct_error": round(float(np.mean(l_pct_errs)), 2),
        },
        "per_nominal_width": per_width,
        "note": (
            "Nominal printed dimensions are uncertified targets subject to printer toner/ink spread "
            "and paper scaling; physical verification against a mm ruler is required."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate physical measurement CSV results.")
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to populated physical measurement CSV.")
    parser.add_argument(
        "--width-metric",
        default="measured_mean_width_mm",
        choices=("measured_mean_width_mm", "measured_median_width_mm", "measured_max_width_mm"),
        help="Width column to compare against nominal width.",
    )
    parser.add_argument("--json-out", default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    report = evaluate_csv(args.csv, width_metric=args.width_metric)
    print(json.dumps(report, indent=2))
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
