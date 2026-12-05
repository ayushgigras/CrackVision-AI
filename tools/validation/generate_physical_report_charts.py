"""Compute Dev / New / Combined physical validation metrics and generate presentation charts."""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROI_CSV = os.path.join(PROJECT_ROOT, "docs", "validation", "physical_calibration", "physical_measurement_roi_results.csv")
OUT_JSON = os.path.join(PROJECT_ROOT, "docs", "validation", "physical_calibration", "final_split_summary.json")
CHART_DIR = os.path.join(PROJECT_ROOT, "docs", "validation", "physical_calibration", "charts")

DEV_FILES = {
    "specimen_0.5mm_t1.jpeg",
    "specimen_0.5mm_t2.jpeg",
    "specimen_1mm_t1.jpeg",
    "specimen_2mm_t1.jpeg",
}


def compute_subset_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    n_total = len(rows)
    cal_ok = sum(1 for r in rows if r.get("marker_id") not in ("", None))

    mean_w_err = np.array([float(r["measured_mean_width_mm"]) - float(r["nominal_width_mm"]) for r in rows], dtype=np.float64)
    max_w_err = np.array([float(r["measured_max_width_mm"]) - float(r["nominal_width_mm"]) for r in rows], dtype=np.float64)
    len_err = np.array([float(r["measured_length_mm"]) - float(r["nominal_length_mm"]) for r in rows], dtype=np.float64)

    mean_w_pct = np.array([abs(float(r["measured_mean_width_mm"]) - float(r["nominal_width_mm"])) / float(r["nominal_width_mm"]) * 100.0 for r in rows], dtype=np.float64)
    max_w_pct = np.array([abs(float(r["measured_max_width_mm"]) - float(r["nominal_width_mm"])) / float(r["nominal_width_mm"]) * 100.0 for r in rows], dtype=np.float64)
    len_pct = np.array([abs(float(r["measured_length_mm"]) - float(r["nominal_length_mm"])) / float(r["nominal_length_mm"]) * 100.0 for r in rows], dtype=np.float64)

    by_nom = defaultdict(list)
    for r in rows:
        by_nom[float(r["nominal_width_mm"])].append(r)

    per_nominal = {}
    for nom_w in sorted(by_nom.keys()):
        items = by_nom[nom_w]
        mw = np.array([float(x["measured_mean_width_mm"]) for x in items], dtype=np.float64)
        xw = np.array([float(x["measured_max_width_mm"]) for x in items], dtype=np.float64)
        ln = np.array([float(x["measured_length_mm"]) for x in items], dtype=np.float64)
        sd_mean = float(np.std(mw, ddof=1)) if len(mw) > 1 else None
        sd_max = float(np.std(xw, ddof=1)) if len(xw) > 1 else None
        per_nominal[f"{nom_w:.2f}mm"] = {
            "n_trials": len(items),
            "mean_w_avg_mm": round(float(np.mean(mw)), 4),
            "mean_w_mae_mm": round(float(np.mean(np.abs(mw - nom_w))), 4),
            "mean_w_rmse_mm": round(float(np.sqrt(np.mean((mw - nom_w) ** 2))), 4),
            "mean_w_pct_err": round(float(np.mean(np.abs(mw - nom_w) / nom_w * 100.0)), 2),
            "max_w_avg_mm": round(float(np.mean(xw)), 4),
            "max_w_mae_mm": round(float(np.mean(np.abs(xw - nom_w))), 4),
            "max_w_rmse_mm": round(float(np.sqrt(np.mean((xw - nom_w) ** 2))), 4),
            "max_w_pct_err": round(float(np.mean(np.abs(xw - nom_w) / nom_w * 100.0)), 2),
            "len_avg_mm": round(float(np.mean(ln)), 4),
            "len_mae_mm": round(float(np.mean(np.abs(ln - 48.0))), 4),
            "repeatability_mean_w_sd_mm": round(sd_mean, 4) if sd_mean is not None else None,
            "repeatability_mean_w_cv_pct": round(sd_mean / float(np.mean(mw)) * 100.0, 2) if sd_mean is not None and np.mean(mw) > 0 else None,
            "repeatability_max_w_sd_mm": round(sd_max, 4) if sd_max is not None else None,
            "repeatability_max_w_cv_pct": round(sd_max / float(np.mean(xw)) * 100.0, 2) if sd_max is not None and np.mean(xw) > 0 else None,
        }

    return {
        "n_photos": n_total,
        "calibration_success_count": cal_ok,
        "calibration_success_rate_pct": round(cal_ok / n_total * 100.0, 1),
        "mean_width": {
            "mae_mm": round(float(np.mean(np.abs(mean_w_err))), 4),
            "rmse_mm": round(float(np.sqrt(np.mean(mean_w_err ** 2))), 4),
            "mean_pct_error": round(float(np.mean(mean_w_pct)), 2),
        },
        "max_width": {
            "mae_mm": round(float(np.mean(np.abs(max_w_err))), 4),
            "rmse_mm": round(float(np.sqrt(np.mean(max_w_err ** 2))), 4),
            "mean_pct_error": round(float(np.mean(max_w_pct)), 2),
        },
        "length": {
            "mae_mm": round(float(np.mean(np.abs(len_err))), 4),
            "rmse_mm": round(float(np.sqrt(np.mean(len_err ** 2))), 4),
            "mean_pct_error": round(float(np.mean(len_pct)), 2),
        },
        "per_nominal_width": per_nominal,
    }


def make_charts(rows: List[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    os.makedirs(CHART_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Chart 1: Nominal vs Measured Mean & Max Width (all 10 trials)
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=180)
    nom_vals = sorted({float(r["nominal_width_mm"]) for r in rows})
    ax.plot([0, 5.1], [0, 5.1], "k--", lw=1.2, label="1:1 Adjusted Nominal Target (96% print scale)")

    for is_dev, marker, color_mean, color_max, lbl_prefix in [
        (True, "o", "#1f77b4", "#2ca02c", "Dev (n=4)"),
        (False, "s", "#d62728", "#ff7f0e", "New Trials (n=6)"),
    ]:
        sub = [r for r in rows if (r["image_file"] in DEV_FILES) == is_dev]
        xs = np.array([float(r["nominal_width_mm"]) for r in sub])
        jitter = -0.04 if is_dev else 0.04
        ym = [float(r["measured_mean_width_mm"]) for r in sub]
        yx = [float(r["measured_max_width_mm"]) for r in sub]
        ax.scatter(xs + jitter, ym, marker=marker, s=65, color=color_mean, label=f"{lbl_prefix} - Mean Width", zorder=4)
        ax.scatter(xs + jitter, yx, marker=marker, s=65, facecolors="none", edgecolors=color_max, linewidths=2.0, label=f"{lbl_prefix} - Max Width", zorder=5)

    ax.set_xticks(nom_vals)
    ax.set_xticklabels([f"{v:.2f}" for v in nom_vals])
    ax.set_xlabel("Adjusted Nominal Width (mm) [96% Print Scale]")
    ax.set_ylabel("Measured Width (mm)")
    ax.set_title("Physical Calibration: Adjusted Nominal vs. Measured Width (Dev vs. New Trials)")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "nominal_vs_measured_width.png"))
    plt.close(fig)

    # Chart 2: MAE & RMSE across Dev, New, and Combined
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    groups = ["Dev (n=4)", "New Trials (n=6)", "Combined (n=10)"]
    keys = ["dev_4", "new_6", "combined_10"]
    x = np.arange(len(groups))
    w = 0.2
    mae_mean = [summary[k]["mean_width"]["mae_mm"] for k in keys]
    rmse_mean = [summary[k]["mean_width"]["rmse_mm"] for k in keys]
    mae_max = [summary[k]["max_width"]["mae_mm"] for k in keys]
    rmse_max = [summary[k]["max_width"]["rmse_mm"] for k in keys]

    b1 = ax.bar(x - 1.5 * w, mae_mean, w, label="Mean Width MAE (mm)", color="#1f77b4")
    b2 = ax.bar(x - 0.5 * w, rmse_mean, w, label="Mean Width RMSE (mm)", color="#aec7e8")
    b3 = ax.bar(x + 0.5 * w, mae_max, w, label="Max Width MAE (mm)", color="#2ca02c")
    b4 = ax.bar(x + 1.5 * w, rmse_max, w, label="Max Width RMSE (mm)", color="#98df8a")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Error (mm)")
    ax.set_title("Width Error Summary (Frozen auto_strip ROI + Auto Profile)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "width_mae_rmse_comparison.png"))
    plt.close(fig)

    # Chart 3: Measured Length vs 48.0 mm Nominal across all 10 trials
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=180)
    labels = [r["specimen_id"].replace("spec_", "") for r in rows]
    lens = [float(r["measured_length_mm"]) for r in rows]
    colors = ["#1f77b4" if r["image_file"] in DEV_FILES else "#ff7f0e" for r in rows]
    bars = ax.bar(np.arange(len(rows)), lens, color=colors)
    ax.axhline(48.0, color="black", linestyle="--", linewidth=1.2, label="Adjusted Nominal Length (48.0 mm)")
    for bar, val in zip(bars, lens):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Measured Length (mm)")
    ax.set_title("Specimen Length Measurement Across All 10 Trials (Blue = Dev, Orange = New)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "length_comparison_all_trials.png"))
    plt.close(fig)


def main() -> None:
    with open(ROI_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    dev_rows = [r for r in rows if r["image_file"] in DEV_FILES]
    new_rows = [r for r in rows if r["image_file"] not in DEV_FILES]

    summary = {
        "dev_4": compute_subset_metrics(dev_rows),
        "new_6": compute_subset_metrics(new_rows),
        "combined_10": compute_subset_metrics(rows),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    make_charts(rows, summary)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved summary JSON: {OUT_JSON}")
    print(f"Saved charts in: {CHART_DIR}")


if __name__ == "__main__":
    main()
