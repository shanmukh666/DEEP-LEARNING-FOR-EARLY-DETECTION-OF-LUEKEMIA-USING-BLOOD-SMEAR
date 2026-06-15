"""
src/models/svm_classifier.py
Stage 4: Hybrid CNN + SVM classifier.

Workflow:
1. Pass images through the frozen/trained CNN backbone.
2. Extract the 512-d embedding from the penultimate layer.
3. Standardize features with StandardScaler.
4. Train an RBF-SVM on top of the extracted features.
5. Predict with calibrated probabilities for ensembling.

Why SVM on top of CNN?
- SVMs are strong in high-dimensional, limited-sample regimes.
- RBF kernel captures non-linear structure in the feature space.
- Probability calibration via Platt scaling enables ensemble fusion.
"""

import os
import joblib
import numpy as np
from tqdm import tqdm
from typing import Tuple, Dict, Optional

import torch
from torch.utils.data import DataLoader
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV


# ──────────────────────────────────────────────────────────
# Feature extraction
# ──────────────────────────────────────────────────────────

@torch.no_grad()
def extract_all_features(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pass the full dataset through the CNN and collect embeddings.

    Returns:
        features: (N, feature_dim) float32 array
        labels:   (N,) int array
    """
    model.eval()
    all_features, all_labels = [], []

    for batch in tqdm(loader, desc="Extracting CNN features", leave=False):
        # test loader returns (img, label, path); train/val returns (img, label)
        imgs = batch[0].to(device)
        labels = batch[1]

        features = model.extract_features(imgs)
        all_features.append(features.cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_features), np.concatenate(all_labels)


# ──────────────────────────────────────────────────────────
# SVM training
# ──────────────────────────────────────────────────────────

def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    kernel: str = "rbf",
    C: float = 10.0,
    gamma: str = "scale",
    probability: bool = True,
    tune_hyperparams: bool = False,
) -> Pipeline:
    """
    Train a StandardScaler + SVM pipeline on CNN embeddings.

    Args:
        X_train, y_train: CNN features and labels.
        tune_hyperparams:  If True, runs a small GridSearchCV.

    Returns:
        Fitted sklearn Pipeline (scaler + SVC).
    """
    svm = SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        probability=probability,
        class_weight="balanced",
        random_state=42,
        verbose=False,
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svc",    svm),
    ])

    if tune_hyperparams:
        print("[SVM] Running GridSearchCV (this may take a few minutes)…")
        param_grid = {
            "svc__C":     [1, 10, 100],
            "svc__gamma": ["scale", "auto", 0.001, 0.0001],
            "svc__kernel": ["rbf", "poly"],
        }
        grid = GridSearchCV(
            pipe, param_grid, cv=5, scoring="f1_macro", n_jobs=-1, verbose=1
        )
        grid.fit(X_train, y_train)
        print(f"[SVM] Best params : {grid.best_params_}")
        print(f"[SVM] Best CV F1  : {grid.best_score_:.4f}")
        return grid.best_estimator_

    pipe.fit(X_train, y_train)
    return pipe


# ──────────────────────────────────────────────────────────
# Prediction and evaluation
# ──────────────────────────────────────────────────────────

def evaluate_svm(
    pipe: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    class_names: list,
    split: str = "val",
) -> Dict[str, float]:
    """Run SVM predictions and print classification report."""
    y_pred = pipe.predict(X)
    f1 = f1_score(y, y_pred, average="macro")
    print(f"\n[SVM] {split.upper()} F1-macro: {f1:.4f}")
    print(classification_report(y, y_pred, target_names=class_names))
    return {"f1_macro": f1}


def predict_proba_svm(
    pipe: Pipeline,
    X: np.ndarray,
) -> np.ndarray:
    """Return probability matrix (N, num_classes) for ensemble fusion."""
    return pipe.predict_proba(X)


# ──────────────────────────────────────────────────────────
# Serialization
# ──────────────────────────────────────────────────────────

def save_svm(pipe: Pipeline, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipe, path)
    print(f"[SVM] Saved to {path}")


def load_svm(path: str) -> Pipeline:
    pipe = joblib.load(path)
    print(f"[SVM] Loaded from {path}")
    return pipe
