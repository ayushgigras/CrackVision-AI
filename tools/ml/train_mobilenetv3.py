"""Train ImageNet-pretrained MobileNetV3-Small for 3-class CrackGauge input screening."""
from __future__ import annotations

import json
import os
import random
import time
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

CLASS_NAMES = ["cracked_concrete", "uncracked_concrete", "non_concrete_unsuitable"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

SEED = 42
BATCH_SIZE = 32
HEAD_EPOCHS = 5
MAX_EPOCHS = 20
PATIENCE = 4
HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
MANIFEST_PATH = "ml_datasets/dataset_manifest.csv"
OUT_DIR = "models"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform) -> None:
        self.paths = df["file_path"].tolist()
        self.labels = [CLASS_TO_IDX[l] for l in df["label"].tolist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as img:
            img = img.convert("RGB")
            x = self.transform(img)
        return x, self.labels[idx]


def run_epoch(model, loader, criterion, optimizer, scaler, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.set_grad_enabled(train):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += float(loss.item()) * x.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())

    n = max(1, len(all_targets))
    avg_loss = total_loss / n
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro"))
    return avg_loss, acc, macro_f1


def main() -> None:
    seed_everything(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    df = pd.read_csv(MANIFEST_PATH)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = ManifestDataset(train_df, train_tf)
    val_ds = ManifestDataset(val_df, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = models.mobilenet_v3_small(weights="DEFAULT")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASS_NAMES))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Phase A: Freeze backbone, train classifier head
    for p in model.features.parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=HEAD_LR, weight_decay=1e-4)
    scheduler = None

    best_val_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history = []
    ckpt_path = os.path.join(OUT_DIR, "mobilenetv3_3class_best.pt")

    t_train_start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        if epoch == HEAD_EPOCHS + 1:
            # Phase B: Unfreeze backbone for fine-tuning
            for p in model.features.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=FINETUNE_LR, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS - HEAD_EPOCHS)
            no_improve = 0
            print("--- Entering Phase B: Full Backbone Fine-Tuning ---")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        t_ep = time.perf_counter()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, optimizer, scaler, device, train=True)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion, None, scaler, device, train=False)
        if scheduler is not None:
            scheduler.step()
        ep_sec = time.perf_counter() - t_ep
        gpu_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0

        phase = "head" if epoch <= HEAD_EPOCHS else "finetune"
        rec = {
            "epoch": epoch,
            "phase": phase,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "train_macro_f1": round(tr_f1, 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
            "val_macro_f1": round(va_f1, 4),
            "epoch_time_s": round(ep_sec, 2),
            "gpu_peak_mem_mb": round(gpu_mb, 1),
        }
        history.append(rec)
        print(
            f"Ep {epoch:02d}/{MAX_EPOCHS} [{phase:8s}] | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} tr_f1={tr_f1:.4f} | "
            f"va_loss={va_loss:.4f} va_acc={va_acc:.4f} va_f1={va_f1:.4f} | "
            f"{ep_sec:.1f}s | VRAM={gpu_mb:.0f}MB"
        )

        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "epoch": epoch,
                "class_names": CLASS_NAMES,
                "val_macro_f1": va_f1,
                "val_acc": va_acc,
                "model_state_dict": model.state_dict(),
            }, ckpt_path)
        else:
            if epoch > HEAD_EPOCHS:
                no_improve += 1
                if no_improve >= PATIENCE:
                    print(f"Early stopping triggered at epoch {epoch} (best epoch={best_epoch}, best_val_macro_f1={best_val_f1:.4f}).")
                    break

    total_sec = time.perf_counter() - t_train_start
    summary = {
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "head_epochs": HEAD_EPOCHS,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "total_training_time_s": round(total_sec, 2),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "history": history,
    }
    with open(os.path.join(OUT_DIR, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nTraining complete in {total_sec:.1f}s. Best epoch: {best_epoch} (val_macro_f1={best_val_f1:.4f}).")


if __name__ == "__main__":
    main()
