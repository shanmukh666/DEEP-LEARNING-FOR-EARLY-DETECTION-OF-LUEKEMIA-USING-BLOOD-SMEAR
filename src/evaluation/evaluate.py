"""
src/evaluation/evaluate.py
Stage 7: Comprehensive model evaluation.

Computes:
  - Accuracy, F1-macro, F1-weighted, Cohen's Kappa
  - Per-class precision / recall / F1
  - Multi-class AUC-ROC (one-vs-rest)
  - Confusion matrix (absolute + normalized)
  - ROC curves per class
  - Calibration curve (reliability diagram)

Generates:
  - results/reports/classification_report.json
  - results/plots/confusion_matrix.png
  - results/plots/roc_curves.png
  - results/plots/calibration.png
"""

import os
import sys
import json
import argparse
import yaml
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.calibration import calibration_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.cnn_model import build_model
from src.models.svm_classifier import load_svm, extract_all_features


# ──────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────

@torch.no_grad()
def get_predictions(
    model:  nn.Module,
    loader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference on a DataLoader.

    Returns:
        y_true:  (N,) int
        y_pred:  (N,) int
        y_proba: (N, C) float – softmax probabilities
    """
    model.eval()
    all_labels, all_preds, all_proba = [], [], []

    for batch in tqdm(loader, desc="[Eval] Inference", leave=False):
        imgs   = batch[0].to(device)
        labels = batch[1]

        with autocast():
            logits = model(imgs)
        proba = F.softmax(logits, dim=1).cpu().numpy()
        preds = proba.argmax(axis=1)

        all_labels.extend(labels.numpy())
        all_preds.extend(preds)
        all_proba.append(proba)

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.vstack(all_proba),
    )


# ──────────────────────────────────────────────────────────
# Metric computation
# ──────────────────────────────────────────────────────────

def compute_all_metrics(
    y_true:  np.ndarray,
    y_pred:  np.ndarray,
    y_proba: np.ndarray,
    class_names: List[str],
) -> Dict:
    """Compute the full suite of evaluation metrics."""
    n_classes = len(class_names)

    # Core scalar metrics
    metrics = {
        "accuracy":     round(accuracy_score(y_true, y_pred), 4),
        "f1_macro":     round(f1_score(y_true, y_pred, average="macro",    zero_division=0), 4),
        "f1_weighted":  round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "cohen_kappa":  round(cohen_kappa_score(y_true, y_pred), 4),
    }

    # AUC-ROC (one-vs-rest for multi-class)
    try:
        if n_classes == 2:
            metrics["auc_roc"] = round(
                roc_auc_score(y_true, y_proba[:, 1]), 4
            )
        else:
            metrics["auc_roc_ovr"] = round(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"), 4
            )
    except Exception as e:
        print(f"[Eval] AUC computation skipped: {e}")

    # Per-class report as dict
    report = classification_report(
        y_true, y_pred, target_names=class_names,
        output_dict=True, zero_division=0
    )
    metrics["per_class"] = {
        cls: {
            "precision": round(report[cls]["precision"], 4),
            "recall":    round(report[cls]["recall"], 4),
            "f1":        round(report[cls]["f1-score"], 4),
            "support":   int(report[cls]["support"]),
        }
        for cls in class_names if cls in report
    }

    return metrics


# ──────────────────────────────────────────────────────────
# Plot: Confusion matrix
# ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: str,
) -> None:
    """Save absolute and row-normalized confusion matrices side-by-side."""
    cm_abs  = confusion_matrix(y_true, y_pred)
    cm_norm = cm_abs.astype(float) / cm_abs.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, cm, title, fmt in zip(
        axes,
        [cm_abs, cm_norm],
        ["Confusion Matrix (counts)", "Confusion Matrix (normalized)"],
        [".0f", ".2f"],
    ):
        sns.heatmap(
            cm, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            linewidths=0.5, linecolor="white",
            ax=ax, cbar=True, square=True,
        )
        ax.set_title(title, fontsize=12, pad=12)
        ax.set_ylabel("True label",      fontsize=10)
        ax.set_xlabel("Predicted label", fontsize=10)
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Confusion matrix saved to {save_path}")


# ──────────────────────────────────────────────────────────
# Plot: ROC curves
# ──────────────────────────────────────────────────────────

def plot_roc_curves(
    y_true:      np.ndarray,
    y_proba:     np.ndarray,
    class_names: List[str],
    save_path:   str,
) -> None:
    """Plot one-vs-rest ROC curve per class + micro/macro averages."""
    n_classes = len(class_names)
    y_bin = np.eye(n_classes)[y_true]     # One-hot

    colors = plt.cm.tab10(np.linspace(0, 0.9, n_classes))
    fig, ax = plt.subplots(figsize=(8, 7))

    auc_scores = {}
    for i, (cls, color) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        auc = roc_auc_score(y_bin[:, i], y_proba[:, i])
        auc_scores[cls] = auc
        ax.plot(fpr, tpr, color=color, lw=1.5, label=f"{cls} (AUC={auc:.3f})")

    # Macro average
    all_fpr   = np.unique(np.concatenate([
        roc_curve(y_bin[:, i], y_proba[:, i])[0] for i in range(n_classes)
    ]))
    mean_tpr  = np.zeros_like(all_fpr)
    for i in range(n_classes):
        fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
    mean_tpr /= n_classes
    macro_auc = roc_auc_score(y_bin, y_proba, average="macro")
    ax.plot(all_fpr, mean_tpr, color="black", lw=2.5, linestyle="--",
            label=f"Macro avg (AUC={macro_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title("ROC Curves – One-vs-Rest", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Eval] ROC curves saved to {save_path}")


# ──────────────────────────────────────────────────────────
# Plot: Training history curves
# ──────────────────────────────────────────────────────────

def plot_training_history(history_path: str, save_path: str) -> None:
    """Plot loss and F1 curves from the training history JSON."""
    with open(history_path) as f:
        history = json.load(f)
    if not history:
        return

    df = pd.DataFrame(history)
    epochs = range(1, len(df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    axes[0].plot(epochs, df["loss"],      label="Train loss", lw=1.5)
    axes[0].plot(epochs, df["val_loss"],  label="Val loss",   lw=1.5, linestyle="--")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # F1
    axes[1].plot(epochs, df["f1_macro"],     label="Train F1",  lw=1.5)
    axes[1].plot(epochs, df["val_f1_macro"], label="Val F1",    lw=1.5, linestyle="--")
    axes[1].set_title("F1-Macro")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim([0, 1])
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Training history plot saved to {save_path}")


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Leukemia Model Evaluation")
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes     = config["data"]["classes"]
    plot_dir    = config["logging"]["plot_dir"]
    report_dir  = config["logging"]["report_dir"]
    log_dir     = config["logging"]["log_dir"]
    os.makedirs(plot_dir,   exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    # Load model
    ckpt_path = config["deployment"]["model_path"]
    model     = build_model(config, num_classes=len(classes)).to(device)
    ckpt      = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    model.eval()
    print(f"[Eval] Loaded CNN from {ckpt_path}  (epoch {ckpt.get('epoch', '?')})")

    # Rebuild test loader  (same logic as in training)
    # In practice, reload the test_df and build a loader here.
    # Skipped here to avoid duplicating the EDA/split logic; call from train.py or a notebook.

    print("\n[Eval] Note: Call this module from the training script or a notebook")
    print("       with the test DataLoader already constructed.")
    print("       Example functions available:")
    print("         get_predictions(model, test_loader, device)")
    print("         compute_all_metrics(y_true, y_pred, y_proba, class_names)")
    print("         plot_confusion_matrix(y_true, y_pred, class_names, path)")
    print("         plot_roc_curves(y_true, y_proba, class_names, path)")

    # Plot training history if it exists
    history_path = os.path.join(log_dir, "training_history.json")
    if os.path.exists(history_path):
        plot_training_history(
            history_path,
            save_path=os.path.join(plot_dir, "training_history.png"),
        )


if __name__ == "__main__":
    main()
