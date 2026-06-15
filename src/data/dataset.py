"""
src/data/dataset.py
Stage 1 & 2: Dataset class, EDA utilities, preprocessing, and augmentation.

Handles:
- Stratified train/val/test splitting (preserves class balance)
- Albumentations augmentation pipeline
- Class weight computation for imbalanced datasets
- PyTorch Dataset and DataLoader wrappers
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split

# ──────────────────────────────────────────────────────────
# Stage 1: EDA utilities
# ──────────────────────────────────────────────────────────

def run_eda(data_dir: str, output_dir: str, classes: List[str]) -> pd.DataFrame:
    """
    Scan the raw data directory and produce an EDA report.

    Expects:
        data_dir/
            ALL/   *.jpg|.png
            AML/   *.jpg|.png
            ...

    Returns:
        DataFrame with per-image metadata (class, path, size, channels).
    """
    records = []
    for cls in classes:
        cls_dir = Path(data_dir) / cls
        if not cls_dir.exists():
            print(f"[EDA] Warning: {cls_dir} not found – skipping")
            continue
        for img_path in cls_dir.glob("*.*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            try:
                img = cv2.imread(str(img_path))
                h, w = img.shape[:2]
                records.append({
                    "class":    cls,
                    "path":     str(img_path),
                    "height":   h,
                    "width":    w,
                    "channels": img.shape[2] if img.ndim == 3 else 1,
                })
            except Exception as e:
                print(f"[EDA] Could not read {img_path}: {e}")

    df = pd.DataFrame(records)
    if df.empty:
        print("[EDA] No images found. Returning empty DataFrame.")
        return df

    os.makedirs(output_dir, exist_ok=True)

    # 1. Class distribution bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    counts = df["class"].value_counts()
    axes[0].bar(counts.index, counts.values, color="steelblue", edgecolor="white")
    axes[0].set_title("Class Distribution")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 5, str(v), ha="center", fontsize=9)

    # 2. Image size scatter
    axes[1].scatter(df["width"], df["height"], alpha=0.3, s=10, c="coral")
    axes[1].set_title("Image Dimensions")
    axes[1].set_xlabel("Width (px)")
    axes[1].set_ylabel("Height (px)")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_overview.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Summary stats
    summary_path = os.path.join(output_dir, "eda_summary.json")
    summary = {
        "total_images": len(df),
        "classes": counts.to_dict(),
        "imbalance_ratio": round(counts.max() / counts.min(), 2),
        "median_height": int(df["height"].median()),
        "median_width":  int(df["width"].median()),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[EDA] Total images : {summary['total_images']}")
    print(f"[EDA] Class counts : {summary['classes']}")
    print(f"[EDA] Imbalance ratio : {summary['imbalance_ratio']}×")
    return df


def split_dataset(
    df: pd.DataFrame,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / val / test split that preserves class ratios."""
    train_val, test = train_test_split(
        df, test_size=test_split, stratify=df["class"], random_state=seed
    )
    val_ratio = val_split / (1 - test_split)
    train, val = train_test_split(
        train_val, test_size=val_ratio, stratify=train_val["class"], random_state=seed
    )
    print(f"[Split] Train={len(train)}, Val={len(val)}, Test={len(test)}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ──────────────────────────────────────────────────────────
# Stage 2: Augmentation pipelines
# ──────────────────────────────────────────────────────────

def build_train_transform(image_size: int = 224) -> A.Compose:
    """
    Heavy augmentation for training.
    All transforms preserve the medical relevance of the stain colors
    (avoid hue shifts > 20° to keep H&E/Giemsa stain integrity).
    """
    return A.Compose([
        A.RandomResizedCrop(size=(image_size, image_size), scale=(0.8, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=30, p=0.7),
        A.OneOf([
            A.GaussNoise(var_limit=(10, 50)),
            A.GaussianBlur(blur_limit=(3, 5)),
            A.ISONoise(color_shift=(0.01, 0.05)),
        ], p=0.4),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
        A.CLAHE(clip_limit=2.0, p=0.3),          # Enhances local contrast (useful for nuclei)
        A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.2),
        A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.3),  # Simulates occlusion
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def build_val_transform(image_size: int = 224) -> A.Compose:
    """Deterministic val/test pipeline: only resize + normalize."""
    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


# ──────────────────────────────────────────────────────────
# PyTorch Dataset
# ──────────────────────────────────────────────────────────

class LeukemiaDataset(Dataset):
    """
    PyTorch Dataset for blood smear classification.

    Args:
        df:        DataFrame with 'path' and 'class' columns.
        classes:   Ordered list of class names (defines label indices).
        transform: Albumentations Compose pipeline.
        return_path: Whether to return the image path alongside the tensor.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        classes: List[str],
        transform: Optional[A.Compose] = None,
        return_path: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}
        self.transform = transform
        self.return_path = return_path

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = cv2.imread(row["path"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(image=img)["image"]
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        label = self.class_to_idx[row["class"]]

        if self.return_path:
            return img, label, row["path"]
        return img, label


def compute_class_weights(df: pd.DataFrame, classes: List[str]) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for the focal / cross-entropy loss.
    Returns a tensor of shape (num_classes,).
    """
    counts = df["class"].value_counts()
    total = len(df)
    weights = torch.tensor(
        [total / (len(classes) * counts.get(cls, 1)) for cls in classes],
        dtype=torch.float32,
    )
    return weights / weights.sum() * len(classes)   # Normalize so mean ≈ 1


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    test_df:  pd.DataFrame,
    classes:  List[str],
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    oversample: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders.

    If oversample=True, uses WeightedRandomSampler to balance classes
    during training (alternative to loss weighting).
    """
    train_ds = LeukemiaDataset(train_df, classes, build_train_transform(image_size))
    val_ds   = LeukemiaDataset(val_df,   classes, build_val_transform(image_size))
    test_ds  = LeukemiaDataset(test_df,  classes, build_val_transform(image_size), return_path=True)

    # Weighted sampler for oversampling minority classes
    sampler = None
    if oversample:
        class_counts = train_df["class"].value_counts()
        sample_weights = [1.0 / class_counts[c] for c in train_df["class"]]
        sampler = WeightedRandomSampler(sample_weights, len(train_df), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader
