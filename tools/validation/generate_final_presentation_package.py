"""Phase 3: Generate final presentation-ready charts and tables."""
from __future__ import annotations

import csv
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = r"D:\MINI_PROJECT_2\CrackGauge"
OUT_DIR = os.path.join(PROJECT_ROOT, "docs", "validation", "final_presentation_package")
CHART_DIR = os.path.join(OUT_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})


def chart_learning_curves() -> None:
    hist_data = json.load(open(os.path.join(PROJECT_ROOT, "models", "training_history.json"), encoding="utf-8"))
    hist = hist_data["history"]
    epochs = [h["epoch"] for h in hist]
    tr_loss = [h["train_loss"] for h in hist]
    va_loss = [h["val_loss"] for h in hist]
    tr_f1 = [h["train_macro_f1"] * 100.0 for h in hist]
    va_f1 = [h["val_macro_f1"] * 100.0 for h in hist]
    best_ep = hist_data["best_epoch"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=180)
    ax1.plot(epochs, tr_loss, "o-", label="Train Loss", color="#1f77b4")
    ax1.plot(epochs, va_loss, "s-", label="Val Loss", color="#d62728")
    ax1.axvline(5.5, color="gray", linestyle=":", label="Fine-tune Start (Epoch 6)")
    ax1.axvline(best_ep, color="#2ca02c", linestyle="--", label=f"Best Epoch ({best_ep})")
    ax1.set_title("MobileNetV3-Small Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend(fontsize=8)

    ax2.plot(epochs, tr_f1, "o-", label="Train Macro-F1 (%)", color="#1f77b4")
    ax2.plot(epochs, va_f1, "s-", label="Val Macro-F1 (%)", color="#2ca02c")
    ax2.axvline(5.5, color="gray", linestyle=":")
    ax2.axvline(best_ep, color="#2ca02c", linestyle="--", label=f"Best Val F1 = {hist_data['best_val_macro_f1']*100:.2f}%")
    ax2.set_title("MobileNetV3-Small Macro-F1 Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.set_ylim(94.5, 100.2)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "01_mobilenet_learning_curves.png"))
    plt.close(fig)


def chart_confusion_matrix() -> None:
    rep = json.load(open(r"C:\Users\Lenovo\.gemini\antigravity\brain\f94472fd-a465-4e68-9de9-664a9d457c8c\scratch\mv3_eval_report.json", encoding="utf-8"))
    cm = np.array(rep["test_raw_3class"]["confusion_matrix"], dtype=int)
    labels = ["Cracked\nConcrete", "Uncracked\nConcrete", "Non-Concrete\nUnsuitable"]

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=180)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground-Truth Class")
    ax.set_title(f"MobileNetV3-Small Held-Out Test Matrix (n={rep['test_raw_3class']['n_test']}, Acc={rep['test_raw_3class']['accuracy']*100:.2f}%)")
    ax.grid(False)

    thresh = cm.max() / 2.0
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "02_mobilenet_test_confusion_matrix.png"))
    plt.close(fig)


def chart_cv_ml_hybrid() -> None:
    cv_res = json.load(open(r"C:\Users\Lenovo\.gemini\antigravity\brain\f94472fd-a465-4e68-9de9-664a9d457c8c\scratch\cv_only_300.json"))["classical_cv_only"]
    hyb_res = json.load(open(os.path.join(PROJECT_ROOT, "docs", "validation", "ml_integration", "integrated_validation_results.json")))["heldout_300_integrated"]
    ml_rep = json.load(open(r"C:\Users\Lenovo\.gemini\antigravity\brain\f94472fd-a465-4e68-9de9-664a9d457c8c\scratch\mv3_eval_report.json"))

    cats = ["Classical CV Only\n(n=300 subset)", "Standalone MobileNetV3\n(n=2,046 test)", "Integrated Hybrid\n(n=300 subset)"]
    strict_acc = [cv_res["strict_accuracy"] * 100, ml_rep["test_raw_3class"]["accuracy"] * 100, hyb_res["strict_accuracy_abstentions_wrong"] * 100]
    accept_acc = [cv_res["accepted_accuracy"] * 100, ml_rep["test_with_uncertainty_policy"]["accepted_accuracy"] * 100, hyb_res["accepted_accuracy"] * 100]
    coverage = [cv_res["accepted_coverage"] * 100, ml_rep["test_with_uncertainty_policy"]["accepted_coverage"] * 100, hyb_res["accepted_coverage"] * 100]

    x = np.arange(len(cats))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=180)
    b1 = ax.bar(x - w, strict_acc, w, label="Strict Accuracy (%)", color="#1f77b4")
    b2 = ax.bar(x, accept_acc, w, label="Accepted-Decision Accuracy (%)", color="#2ca02c")
    b3 = ax.bar(x + w, coverage, w, label="Accepted Coverage (%)", color="#ff7f0e")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Classical CV vs. Standalone MobileNetV3-Small vs. Integrated Hybrid")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "03_cv_vs_ml_vs_hybrid_accuracy.png"))
    plt.close(fig)


def chart_roi_stages_comparison() -> None:
    unfilt_mean = json.load(open(os.path.join(PROJECT_ROOT, "docs", "validation", "physical_calibration", "physical_evaluation_summary.json")))["overall"]
    unfilt_max = json.load(open(os.path.join(PROJECT_ROOT, "docs", "validation", "physical_calibration", "physical_evaluation_max_width_summary.json")))["overall"]
    auto_split = json.load(open(os.path.join(PROJECT_ROOT, "docs", "validation", "physical_calibration", "final_split_summary.json")))
    man_split = json.load(open(os.path.join(PROJECT_ROOT, "docs", "validation", "physical_calibration", "manual_roi_summary.json")))

    stages = ["Unfiltered\n(Dev n=4)", "Auto ROI\n(Dev n=4)", "Auto ROI\n(Combined n=10)", "Manual ROI\n(Combined n=10)"]
    mean_mae = [unfilt_mean["width_mae_mm"], auto_split["dev_4"]["mean_width"]["mae_mm"], auto_split["combined_10"]["mean_width"]["mae_mm"], man_split["combined_10"]["mean_width"]["mae_mm"]]
    max_mae = [unfilt_max["width_mae_mm"], auto_split["dev_4"]["max_width"]["mae_mm"], auto_split["combined_10"]["max_width"]["mae_mm"], man_split["combined_10"]["max_width"]["mae_mm"]]

    x = np.arange(len(stages))
    w = 0.32
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=180)
    b1 = ax.bar(x - w / 2, mean_mae, w, label="Mean Width MAE (mm)", color="#1f77b4")
    b2 = ax.bar(x + w / 2, max_mae, w, label="Max Width MAE (mm)", color="#2ca02c")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Width MAE (mm)")
    ax.set_title("Physical Calibration Width MAE: Unfiltered vs. Auto ROI vs. Manual ROI")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "04_unfiltered_vs_auto_vs_manual_roi.png"))
    plt.close(fig)


def chart_manual_roi_and_skeleton() -> None:
    skel = json.load(open(os.path.join(PROJECT_ROOT, "docs", "validation", "physical_calibration", "skeleton_alternatives_summary.json")))
    man_rows = list(csv.DictReader(open(os.path.join(PROJECT_ROOT, "docs", "validation", "physical_calibration", "physical_measurement_manual_roi_results.csv"), encoding="utf-8")))
    specs = skel["specimens"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    # Left: Nominal vs Measured Width (Manual ROI: existing mean, max, hole-fill mean)
    nom_w = [float(r["nominal_width_mm"]) for r in man_rows]
    meas_mean = [float(r["measured_mean_width_mm"]) for r in man_rows]
    meas_max = [float(r["measured_max_width_mm"]) for r in man_rows]
    fill_mean = [s["hole_fill_mean_w_mm"] for s in specs]

    ax1.plot([0, 5.1], [0, 5.1], "k--", lw=1.2, label="1:1 Adjusted Nominal")
    ax1.scatter(nom_w, meas_mean, color="#1f77b4", s=55, label="Existing Mean Width")
    ax1.scatter(nom_w, meas_max, facecolors="none", edgecolors="#2ca02c", s=70, lw=2, label="Existing Max Width")
    ax1.scatter(nom_w, fill_mean, marker="^", color="#9467bd", s=55, label="Hole-Fill Mean Width (Diag.)")
    ax1.set_xlabel("Adjusted Nominal Width (mm)")
    ax1.set_ylabel("Measured Width (mm)")
    ax1.set_title("Manual ROI: Nominal vs. Measured Width (n=10)")
    ax1.legend(fontsize=8)

    # Right: Skeleton alternatives on physical specimens vs branching fixture
    agg = skel["aggregate_mae_rmse"]
    labels = ["Existing\nTotal Skel.", "Longest\nGeodesic", "Bounded\nHole-Fill"]
    phys_mae = [agg["existing_length"][0], agg["geodesic_length"][0], agg["hole_fill_length"][0]]
    fix_br = [f for f in skel["fixtures"] if f["fixture"] == "syn_branching_300px"][0]
    br_err_pct = [
        abs(fix_br["exist_len_px"] - fix_br["true_len_px"]) / fix_br["true_len_px"] * 100.0,
        abs(fix_br["geodesic_len_px"] - fix_br["true_len_px"]) / fix_br["true_len_px"] * 100.0,
        abs(fix_br["hole_fill_len_px"] - fix_br["true_len_px"]) / fix_br["true_len_px"] * 100.0,
    ]
    x = np.arange(3)
    b1 = ax2.bar(x - 0.17, phys_mae, 0.34, label="10-Specimen Length MAE (mm)", color="#1f77b4")
    b2 = ax2.bar(x + 0.17, br_err_pct, 0.34, label="Branching Fixture Error (%)", color="#d62728")
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.2f}mm", ha="center", va="bottom", fontsize=7.5)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Error (mm or %)")
    ax2.set_title("Phase 2 Skeleton Alternatives: Specimens vs. Branching Crack")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "05_manual_roi_and_skeleton_diagnostics.png"))
    plt.close(fig)


def main() -> None:
    chart_learning_curves()
    chart_confusion_matrix()
    chart_cv_ml_hybrid()
    chart_roi_stages_comparison()
    chart_manual_roi_and_skeleton()
    print("Generated all 5 presentation charts in:", CHART_DIR)


if __name__ == "__main__":
    main()
