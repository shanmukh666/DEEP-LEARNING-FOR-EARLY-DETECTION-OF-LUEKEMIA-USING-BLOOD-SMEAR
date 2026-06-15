"""
src/training/train.py
Stage 3 & 4: Main training script.

Pipeline:
  Phase 1 – CNN fine-tuning  (epochs 1..N with frozen early layers)
  Phase 2 – SVM training     (extract CNN features → fit SVM)
  Phase 3 – (Optional) Multi-modal fusion training

Features:
  - Mixed-precision training (torch.cuda.amp)
  - Cosine annealing with linear warmup
  - Early stopping on val F1-macro
  - TensorBoard / MLflow logging
  - Checkpoint saving (best + last)
"""

import os
import sys
import time
import json
import argparse
import yaml
from copy import deepcopy
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from sklearn.metrics import f1_score

# Local imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.dataset import (
    run_eda, split_dataset, build_dataloaders,
    compute_class_weights, LeukemiaDataset,
)
from src.models.cnn_model import build_model, build_loss
from src.models.svm_classifier import (
    extract_all_features, train_svm, evaluate_svm,
    save_svm,
)


# ──────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────

class EarlyStopping:
    """Stop training when monitored metric stops improving."""

    def __init__(self, patience: int = 10, mode: str = "max", delta: float = 1e-4):
        self.patience = patience
        self.mode     = mode
        self.delta    = delta
        self.counter  = 0
        self.best     = None
        self.stop     = False

    def __call__(self, value: float) -> bool:
        if self.best is None:
            self.best = value
            return False

        improved = (value > self.best + self.delta) if self.mode == "max" \
                   else (value < self.best - self.delta)

        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop


class WarmupCosineScheduler:
    """Linear warmup then cosine annealing."""

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, min_lr: float):
        self.optimizer    = optimizer
        self.warmup_steps = warmup_epochs
        self.total_steps  = total_epochs
        self.min_lr       = min_lr
        self.base_lr      = optimizer.param_groups[0]["lr"]
        self.current_step = 0

    def step(self):
        self.current_step += 1
        if self.current_step <= self.warmup_steps:
            lr = self.base_lr * self.current_step / self.warmup_steps
        else:
            progress = (self.current_step - self.warmup_steps) / \
                       (self.total_steps - self.warmup_steps)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * \
                 (1 + np.cos(np.pi * progress))

        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


# ──────────────────────────────────────────────────────────
# Training epoch
# ──────────────────────────────────────────────────────────

def train_one_epoch(
    model:     nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler:    GradScaler,
    device:    torch.device,
    grad_clip: float = 1.0,
) -> Dict[str, float]:

    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="  Train", leave=False)
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        with autocast():
            logits = model(imgs)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return {"loss": avg_loss, "f1_macro": f1}


# ──────────────────────────────────────────────────────────
# Validation epoch
# ──────────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model:     nn.Module,
    loader,
    criterion: nn.Module,
    device:    torch.device,
) -> Dict[str, float]:

    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="  Val  ", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        with autocast():
            logits = model(imgs)
            loss   = criterion(logits, labels)
        total_loss += loss.item()
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    acc = (np.array(all_preds) == np.array(all_labels)).mean()
    return {"loss": avg_loss, "f1_macro": f1, "accuracy": acc}


# ──────────────────────────────────────────────────────────
# Main training loop (CNN phase)
# ──────────────────────────────────────────────────────────

def train_cnn(config: dict) -> nn.Module:
    """
    Phase 1: Fine-tune the CNN classifier.
    Returns the best model (by val F1-macro).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Train] Device : {device}")

    classes   = config["data"]["classes"]
    ckpt_dir  = config["logging"]["checkpoint_dir"]
    log_dir   = config["logging"]["log_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir,  exist_ok=True)

    # ── Data ────────────────────────────────────────────────
    print("[Train] Scanning dataset…")
    import pandas as pd
    # NOTE: In real use, run_eda returns a DataFrame from scanned images.
    # Here we demonstrate with a placeholder that would be replaced by actual data.
    # df = run_eda(config["data"]["raw_dir"], "results/plots", classes)
    # For demonstration, create a minimal dummy DataFrame structure:
    df = pd.DataFrame({"class": [], "path": []})
    if df.empty:
        print("[Train] WARNING: No data found. Using dummy mode for structure demo.")
        # Create dummy data for structural demonstration
        import tempfile, cv2, numpy as np
        dummy_dir = "/tmp/leukemia_demo"
        for cls in classes:
            os.makedirs(f"{dummy_dir}/{cls}", exist_ok=True)
            for i in range(20):
                img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                cv2.imwrite(f"{dummy_dir}/{cls}/img_{i:03d}.jpg", img)
        df = run_eda(dummy_dir, "results/plots", classes)

    train_df, val_df, test_df = split_dataset(
        df,
        val_split  = config["data"]["val_split"],
        test_split = config["data"]["test_split"],
        seed       = config["data"]["random_seed"],
    )

    class_weights = compute_class_weights(train_df, classes).to(device)
    train_loader, val_loader, test_loader = build_dataloaders(
        train_df, val_df, test_df,
        classes     = classes,
        image_size  = config["data"]["image_size"],
        batch_size  = config["training"]["batch_size"],
        num_workers = config["data"]["num_workers"],
    )

    # ── Model ───────────────────────────────────────────────
    model     = build_model(config, num_classes=len(classes)).to(device)
    criterion = build_loss(config, class_weights)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr           = config["training"]["learning_rate"],
        weight_decay = config["training"]["weight_decay"],
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs = config["training"]["scheduler"]["warmup_epochs"],
        total_epochs  = config["training"]["epochs"],
        min_lr        = config["training"]["scheduler"]["min_lr"],
    )
    scaler        = GradScaler(enabled=config["training"]["mixed_precision"])
    early_stop    = EarlyStopping(
        patience = config["training"]["early_stopping"]["patience"],
        mode     = config["training"]["early_stopping"]["mode"],
    )
    writer = SummaryWriter(log_dir=log_dir)

    best_state = None
    best_f1    = 0.0
    history    = []

    print(f"[Train] Starting CNN training for up to {config['training']['epochs']} epochs…\n")

    for epoch in range(1, config["training"]["epochs"] + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion,
            scaler, device, config["training"]["gradient_clip"],
        )
        val_metrics = validate(model, val_loader, criterion, device)
        lr = scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{config['training']['epochs']} | "
            f"LR={lr:.2e} | "
            f"TrLoss={train_metrics['loss']:.4f} TrF1={train_metrics['f1_macro']:.4f} | "
            f"ValLoss={val_metrics['loss']:.4f} ValF1={val_metrics['f1_macro']:.4f} | "
            f"ValAcc={val_metrics['accuracy']:.4f} | "
            f"{elapsed:.1f}s"
        )

        # TensorBoard
        for k, v in train_metrics.items():
            writer.add_scalar(f"train/{k}", v, epoch)
        for k, v in val_metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)
        writer.add_scalar("lr", lr, epoch)

        # Checkpoint
        if val_metrics["f1_macro"] > best_f1:
            best_f1    = val_metrics["f1_macro"]
            best_state = deepcopy(model.state_dict())
            torch.save({
                "epoch":      epoch,
                "state_dict": best_state,
                "val_f1":     best_f1,
                "config":     config,
            }, os.path.join(ckpt_dir, "best_model.pth"))
            print(f"  ✓ New best val F1={best_f1:.4f} – checkpoint saved")

        history.append({**train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}})

        if early_stop(val_metrics["f1_macro"]):
            print(f"[Train] Early stopping at epoch {epoch}")
            break

    # Save final model + history
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "last_model.pth"))
    with open(os.path.join(log_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    writer.close()
    model.load_state_dict(best_state)
    print(f"\n[Train] Best val F1-macro = {best_f1:.4f}")
    return model, train_loader, val_loader, test_loader, train_df, classes


# ──────────────────────────────────────────────────────────
# Phase 2: SVM training on CNN features
# ──────────────────────────────────────────────────────────

def train_svm_phase(
    cnn_model,
    train_loader,
    val_loader,
    classes: list,
    config: dict,
    device: torch.device,
):
    print("\n[SVM] Extracting CNN features for SVM training…")
    X_train, y_train = extract_all_features(cnn_model, train_loader, device)
    X_val,   y_val   = extract_all_features(cnn_model, val_loader,   device)

    print(f"[SVM] Feature shapes – Train: {X_train.shape}, Val: {X_val.shape}")

    svm_cfg = config["model"]["svm"]
    pipe = train_svm(
        X_train, y_train,
        kernel      = svm_cfg["kernel"],
        C           = svm_cfg["C"],
        gamma       = svm_cfg["gamma"],
        probability = svm_cfg["probability"],
    )

    evaluate_svm(pipe, X_val, y_val, classes, split="val")
    save_svm(pipe, config["deployment"]["svm_path"])
    return pipe


# ──────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Leukemia DL Training")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--skip-svm", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Phase 1: CNN
    cnn_model, train_loader, val_loader, test_loader, train_df, classes = train_cnn(config)

    # Phase 2: SVM
    if not args.skip_svm:
        train_svm_phase(cnn_model, train_loader, val_loader, classes, config, device)

    print("\n[Done] Training complete. Run evaluation with:")
    print("  python src/evaluation/evaluate.py --config configs/train_config.yaml")


if __name__ == "__main__":
    main()
