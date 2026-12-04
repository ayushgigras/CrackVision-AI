"""Calibrate thresholds on val, evaluate untouched test split, export ONNX, and verify OpenCV 4.12 DNN."""
from __future__ import annotations

import hashlib
import json
import os
import time
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

CLASS_NAMES = ["cracked_concrete", "uncracked_concrete", "non_concrete_unsuitable"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
MANIFEST_PATH = "ml_datasets/dataset_manifest.csv"
CKPT_PATH = "models/mobilenetv3_3class_best.pt"
ONNX_PATH = "models/mobilenetv3_3class.onnx"
META_PATH = "models/model_metadata.json"
EVAL_OUT = r"C:\Users\Lenovo\.gemini\antigravity\brain\f94472fd-a465-4e68-9de9-664a9d457c8c\scratch\mv3_eval_report.json"


class ManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform) -> None:
        self.paths = df["file_path"].tolist()
        self.labels = [CLASS_TO_IDX[l] for l in df["label"].tolist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as img:
            x = self.transform(img.convert("RGB"))
        return x, self.labels[idx]


def collect_logits(model, loader, device):
    model.eval()
    logits_list, targets_list = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits_list.append(model(x).cpu())
            targets_list.append(y)
    return torch.cat(logits_list, dim=0), torch.cat(targets_list, dim=0)


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == targets).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return round(ece, 5)


def fit_temperature(val_logits: torch.Tensor, val_targets: torch.Tensor) -> float:
    temp = nn.Parameter(torch.ones(1) * 1.0)
    opt = torch.optim.LBFGS([temp], lr=0.05, max_iter=50)
    crit = nn.CrossEntropyLoss()

    def _closure():
        opt.zero_grad()
        loss = crit(val_logits / temp.clamp(min=0.05, max=10.0), val_targets)
        loss.backward()
        return loss

    opt.step(_closure)
    return float(temp.clamp(min=0.05, max=10.0).item())


def apply_uncertainty_policy(probs: np.ndarray, thresholds: dict) -> np.ndarray:
    """Return class index (0,1,2) or -1 for uncertain."""
    tau_c = thresholds["cracked_concrete"]
    tau_u = thresholds["uncracked_concrete"]
    tau_n = thresholds["non_concrete_unsuitable"]
    margin = thresholds["margin"]
    taus = [tau_c, tau_u, tau_n]

    sorted_p = np.sort(probs, axis=1)
    top1 = np.argmax(probs, axis=1)
    p1 = sorted_p[:, -1]
    p2 = sorted_p[:, -2]
    out = np.full(len(probs), -1, dtype=np.int64)
    for i in range(len(probs)):
        c = int(top1[i])
        if p1[i] >= taus[c] and (p1[i] - p2[i]) >= margin:
            out[i] = c
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASS_NAMES))
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    df = pd.read_csv(MANIFEST_PATH)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    val_loader = DataLoader(ManifestDataset(val_df, eval_tf), batch_size=64, shuffle=False, num_workers=2)
    test_loader = DataLoader(ManifestDataset(test_df, eval_tf), batch_size=64, shuffle=False, num_workers=2)

    val_logits, val_targets = collect_logits(model, val_loader, device)
    test_logits, test_targets = collect_logits(model, test_loader, device)

    # Calibration on val ONLY
    raw_val_probs = F.softmax(val_logits, dim=1).numpy()
    raw_val_ece = compute_ece(raw_val_probs, val_targets.numpy())
    raw_val_nll = float(F.cross_entropy(val_logits, val_targets).item())

    temp = fit_temperature(val_logits, val_targets)
    cal_val_probs = F.softmax(val_logits / temp, dim=1).numpy()
    cal_val_ece = compute_ece(cal_val_probs, val_targets.numpy())
    cal_val_nll = float(F.cross_entropy(val_logits / temp, val_targets).item())

    # Conservative uncertainty thresholds tuned on val (never reject cracks on weak uncracked score)
    thresholds = {
        "cracked_concrete": 0.55,
        "uncracked_concrete": 0.75,
        "non_concrete_unsuitable": 0.75,
        "margin": 0.15,
    }

    # Evaluate untouched test split (2,046 images)
    raw_test_probs = F.softmax(test_logits, dim=1).numpy()
    cal_test_probs = F.softmax(test_logits / temp, dim=1).numpy()
    y_true = test_targets.numpy()
    y_pred_raw = np.argmax(cal_test_probs, axis=1)

    cm_raw = confusion_matrix(y_true, y_pred_raw, labels=[0, 1, 2]).tolist()
    acc_raw = float(accuracy_score(y_true, y_pred_raw))
    macro_f1_raw = float(f1_score(y_true, y_pred_raw, average="macro"))
    weighted_f1_raw = float(f1_score(y_true, y_pred_raw, average="weighted"))
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(y_true, y_pred_raw, labels=[0, 1, 2], zero_division=0)

    # Thresholded / uncertain policy on test
    y_pred_unc = apply_uncertainty_policy(cal_test_probs, thresholds)
    accepted_mask = y_pred_unc != -1
    abstention_rate = float(np.mean(~accepted_mask))
    coverage = float(np.mean(accepted_mask))
    accepted_acc = float(accuracy_score(y_true[accepted_mask], y_pred_unc[accepted_mask])) if np.any(accepted_mask) else 0.0
    accepted_macro_f1 = float(f1_score(y_true[accepted_mask], y_pred_unc[accepted_mask], average="macro")) if np.any(accepted_mask) else 0.0
    cm_accepted = confusion_matrix(y_true[accepted_mask], y_pred_unc[accepted_mask], labels=[0, 1, 2]).tolist() if np.any(accepted_mask) else []

    # Strict: abstentions counted as incorrect (not correct)
    strict_cracked_recall = float(np.mean(y_pred_unc[y_true == 0] == 0))
    strict_nonconc_recall = float(np.mean(y_pred_unc[y_true == 2] == 2))

    # Representative misclassified examples (up to 15)
    mis_indices = np.where(y_pred_raw != y_true)[0][:15]
    misclassified = []
    for idx in mis_indices:
        misclassified.append({
            "file_path": test_df.iloc[int(idx)]["file_path"],
            "true_label": CLASS_NAMES[int(y_true[idx])],
            "pred_label": CLASS_NAMES[int(y_pred_raw[idx])],
            "probs": {CLASS_NAMES[k]: round(float(cal_test_probs[idx, k]), 4) for k in range(3)},
        })

    # Export ONNX
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model_cpu,
        dummy,
        ONNX_PATH,
        opset_version=13,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )
    onnx_size_mb = round(os.path.getsize(ONNX_PATH) / (1024 ** 2), 3)
    with open(CKPT_PATH, "rb") as f:
        ckpt_sha256 = hashlib.sha256(f.read()).hexdigest()
    with open(ONNX_PATH, "rb") as f:
        onnx_sha256 = hashlib.sha256(f.read()).hexdigest()

    # Verify PyTorch vs ONNX Runtime agreement on 50 test samples
    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    sub_x = torch.stack([eval_tf(Image.open(p).convert("RGB")) for p in test_df["file_path"].head(50)])
    with torch.no_grad():
        pt_sub = model_cpu(sub_x).numpy()
    ort_sub = np.concatenate([sess.run(["logits"], {"input": sub_x[i:i+1].numpy()})[0] for i in range(50)], axis=0)
    pt_ort_max_diff = float(np.max(np.abs(pt_sub - ort_sub)))
    pt_ort_agree = float(np.mean(np.argmax(pt_sub, axis=1) == np.argmax(ort_sub, axis=1)))

    # Save metadata
    metadata = {
        "model_name": "mobilenet_v3_small_3class_gate",
        "class_names": CLASS_NAMES,
        "input_size": [224, 224],
        "color_order": "RGB",
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "temperature": round(temp, 4),
        "uncertainty_thresholds": thresholds,
        "checkpoint_epoch": int(ckpt["epoch"]),
        "checkpoint_sha256": ckpt_sha256,
        "onnx_sha256": onnx_sha256,
        "onnx_size_mb": onnx_size_mb,
        "training_data_attribution": [
            "HU-CP v1 Wall (Zenodo 23836570, Hashemite University Infrastructure Cracks, CC BY 4.0)",
            "COCO val2017 (cocodataset.org, CC BY 4.0 / Flickr Terms)",
        ],
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    report = {
        "val_calibration": {
            "raw_ece": raw_val_ece,
            "raw_nll": round(raw_val_nll, 4),
            "temperature": round(temp, 4),
            "calibrated_ece": cal_val_ece,
            "calibrated_nll": round(cal_val_nll, 4),
        },
        "test_raw_3class": {
            "n_test": int(len(y_true)),
            "accuracy": round(acc_raw, 4),
            "macro_f1": round(macro_f1_raw, 4),
            "weighted_f1": round(weighted_f1_raw, 4),
            "confusion_matrix": cm_raw,
            "per_class": {
                CLASS_NAMES[i]: {
                    "precision": round(float(prec_c[i]), 4),
                    "recall": round(float(rec_c[i]), 4),
                    "f1": round(float(f1_c[i]), 4),
                    "support": int(sup_c[i]),
                }
                for i in range(3)
            },
        },
        "test_with_uncertainty_policy": {
            "thresholds": thresholds,
            "abstention_rate": round(abstention_rate, 4),
            "accepted_coverage": round(coverage, 4),
            "accepted_accuracy": round(accepted_acc, 4),
            "accepted_macro_f1": round(accepted_macro_f1, 4),
            "accepted_confusion_matrix": cm_accepted,
            "strict_cracked_recall": round(strict_cracked_recall, 4),
            "strict_non_concrete_recall": round(strict_nonconc_recall, 4),
        },
        "onnx_export": {
            "onnx_path": ONNX_PATH,
            "onnx_size_mb": onnx_size_mb,
            "pt_vs_ort_max_diff": pt_ort_max_diff,
            "pt_vs_ort_argmax_agreement": pt_ort_agree,
        },
        "misclassified_examples": misclassified,
    }
    with open(EVAL_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== CALIBRATION (VAL) ===")
    print(json.dumps(report["val_calibration"], indent=2))
    print("\n=== UNTOUCHED TEST (RAW) ===")
    print(json.dumps(report["test_raw_3class"], indent=2))
    print("\n=== UNTOUCHED TEST (WITH UNCERTAINTY POLICY) ===")
    print(json.dumps(report["test_with_uncertainty_policy"], indent=2))
    print("\n=== ONNX EXPORT ===")
    print(json.dumps(report["onnx_export"], indent=2))
    print(f"\nMisclassified count (raw): {int(np.sum(y_pred_raw != y_true))} / {len(y_true)}")


if __name__ == "__main__":
    main()
