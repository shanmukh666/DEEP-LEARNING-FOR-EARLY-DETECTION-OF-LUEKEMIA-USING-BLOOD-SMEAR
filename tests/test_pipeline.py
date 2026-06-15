"""
tests/test_pipeline.py
Unit tests for the full leukemia DL pipeline.

Run with:
    pytest tests/test_pipeline.py -v
"""

import sys
import os
import json
import tempfile
import numpy as np
import pandas as pd
import pytest
import cv2
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import (
    LeukemiaDataset, build_train_transform, build_val_transform,
    compute_class_weights, split_dataset, run_eda,
)
from src.models.cnn_model import LeukemiaCNN, FocalLoss
from src.models.svm_classifier import train_svm, evaluate_svm
from src.models.fusion import (
    CytometryEncoder, EarlyFusion, LateFusion,
    CrossModalAttentionFusion, generate_synthetic_cytometry,
)
from src.explainability.gradcam import GradCAM, vanilla_saliency


CLASSES = ["ALL", "AML", "CLL", "CML", "Normal"]
DEVICE  = torch.device("cpu")


# ──────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def dummy_image_dir(tmp_path_factory):
    """Create a tiny dummy image dataset (5 classes, 10 images each)."""
    base = tmp_path_factory.mktemp("images")
    for cls in CLASSES:
        cls_dir = base / cls
        cls_dir.mkdir()
        for i in range(10):
            img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
            cv2.imwrite(str(cls_dir / f"img_{i:03d}.jpg"), img)
    return str(base)


@pytest.fixture(scope="module")
def dummy_df(dummy_image_dir):
    """Return a DataFrame mimicking the EDA output."""
    records = []
    for cls in CLASSES:
        cls_dir = Path(dummy_image_dir) / cls
        for p in cls_dir.glob("*.jpg"):
            records.append({"class": cls, "path": str(p), "height": 128, "width": 128, "channels": 3})
    return pd.DataFrame(records)


@pytest.fixture(scope="module")
def cnn_model():
    return LeukemiaCNN(num_classes=5, backbone="resnet50", pretrained=False, dropout=0.0)


# ──────────────────────────────────────────────────────────
# Stage 1: EDA
# ──────────────────────────────────────────────────────────

class TestEDA:
    def test_run_eda_returns_dataframe(self, dummy_image_dir, tmp_path):
        df = run_eda(dummy_image_dir, str(tmp_path), CLASSES)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 50
        assert set(df["class"].unique()) == set(CLASSES)

    def test_split_dataset_sizes(self, dummy_df):
        train, val, test = split_dataset(dummy_df, val_split=0.2, test_split=0.2)
        total = len(train) + len(val) + len(test)
        assert total == len(dummy_df)
        assert len(test) > 0
        assert len(val)  > 0

    def test_split_preserves_classes(self, dummy_df):
        train, val, test = split_dataset(dummy_df, val_split=0.2, test_split=0.2)
        for split in [train, val, test]:
            assert set(split["class"].unique()) == set(CLASSES)

    def test_class_weights_shape(self, dummy_df):
        w = compute_class_weights(dummy_df, CLASSES)
        assert w.shape == (len(CLASSES),)
        assert (w > 0).all()


# ──────────────────────────────────────────────────────────
# Stage 2: Augmentation / Dataset
# ──────────────────────────────────────────────────────────

class TestDataset:
    def test_train_transform_output_shape(self):
        tf  = build_train_transform(224)
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        out = tf(image=img)["image"]
        assert out.shape == (3, 224, 224)

    def test_val_transform_deterministic(self):
        tf  = build_val_transform(224)
        img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        a   = tf(image=img.copy())["image"]
        b   = tf(image=img.copy())["image"]
        assert torch.allclose(a, b)

    def test_dataset_length(self, dummy_df):
        tf = build_val_transform(224)
        ds = LeukemiaDataset(dummy_df, CLASSES, tf)
        assert len(ds) == len(dummy_df)

    def test_dataset_item_types(self, dummy_df):
        tf  = build_val_transform(224)
        ds  = LeukemiaDataset(dummy_df, CLASSES, tf)
        img, label = ds[0]
        assert isinstance(img,   torch.Tensor)
        assert isinstance(label, int)
        assert img.shape == (3, 224, 224)
        assert 0 <= label < len(CLASSES)


# ──────────────────────────────────────────────────────────
# Stage 3: CNN model
# ──────────────────────────────────────────────────────────

class TestCNN:
    def test_forward_shape(self, cnn_model):
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out = cnn_model(x)
        assert out.shape == (2, 5)

    def test_forward_with_features_shape(self, cnn_model):
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits, emb = cnn_model.forward_with_features(x)
        assert logits.shape == (2, 5)
        assert emb.shape    == (2, 512)

    def test_extract_features_shape(self, cnn_model):
        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            feat = cnn_model.extract_features(x)
        assert feat.shape == (4, 512)

    def test_focal_loss_backward(self, cnn_model):
        criterion = FocalLoss(gamma=2.0)
        x      = torch.randn(4, 3, 224, 224)
        labels = torch.randint(0, 5, (4,))
        logits = cnn_model(x)
        loss   = criterion(logits, labels)
        loss.backward()
        assert loss.item() >= 0

    def test_focal_loss_with_alpha(self):
        alpha  = torch.ones(5) / 5
        crit   = FocalLoss(gamma=2.0, alpha=alpha)
        logits = torch.randn(8, 5)
        labels = torch.randint(0, 5, (8,))
        loss   = crit(logits, labels)
        assert not torch.isnan(loss)

    def test_unfreeze_all(self, cnn_model):
        cnn_model.unfreeze_all()
        all_grad = all(p.requires_grad for p in cnn_model.parameters())
        assert all_grad


# ──────────────────────────────────────────────────────────
# Stage 4: SVM
# ──────────────────────────────────────────────────────────

class TestSVM:
    def test_svm_train_and_predict(self):
        X = np.random.randn(100, 512)
        y = np.random.randint(0, 5, 100)
        pipe = train_svm(X, y, C=1.0)
        preds = pipe.predict(X)
        assert preds.shape == (100,)
        assert set(preds).issubset(set(range(5)))

    def test_svm_proba_sums_to_one(self):
        X = np.random.randn(50, 512)
        y = np.tile(np.arange(5), 10)
        pipe = train_svm(X, y)
        proba = pipe.predict_proba(X)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_evaluate_svm_returns_dict(self):
        X = np.random.randn(50, 512)
        y = np.tile(np.arange(5), 10)
        pipe = train_svm(X, y)
        metrics = evaluate_svm(pipe, X, y, CLASSES)
        assert "f1_macro" in metrics
        assert 0 <= metrics["f1_macro"] <= 1


# ──────────────────────────────────────────────────────────
# Stage 5: Fusion
# ──────────────────────────────────────────────────────────

class TestFusion:
    def test_cytometry_encoder_shape(self):
        enc = CytometryEncoder(input_dim=16, output_dim=128)
        x   = torch.randn(8, 16)
        out = enc(x)
        assert out.shape == (8, 128)

    def test_early_fusion_shape(self):
        model = EarlyFusion(cnn_dim=512, cyto_dim=128, num_classes=5)
        img   = torch.randn(4, 512)
        cyto  = torch.randn(4, 128)
        out   = model(img, cyto)
        assert out.shape == (4, 5)

    def test_late_fusion_shape(self):
        model = LateFusion(num_classes=5)
        li = torch.randn(4, 5)
        lc = torch.randn(4, 5)
        out = model(li, lc)
        assert out.shape == (4, 5)

    def test_attention_fusion_shape(self):
        model = CrossModalAttentionFusion(cnn_dim=512, cyto_dim=128, num_classes=5)
        img   = torch.randn(4, 512)
        cyto  = torch.randn(4, 128)
        out   = model(img, cyto)
        assert out.shape == (4, 5)

    def test_synthetic_cytometry(self):
        X, y = generate_synthetic_cytometry(n_samples=100)
        assert X.shape == (100, 16)
        assert y.shape == (100,)
        assert X.min() >= 0
        assert X.max() <= 1


# ──────────────────────────────────────────────────────────
# Stage 6: Grad-CAM
# ──────────────────────────────────────────────────────────

class TestGradCAM:
    def test_gradcam_heatmap_shape(self, cnn_model):
        target_layer = list(cnn_model.backbone.children())[-1]
        gcam = GradCAM(cnn_model, target_layer)
        x    = torch.randn(1, 3, 224, 224)
        heatmap, pred_idx = gcam(x)
        assert heatmap.ndim == 2
        assert heatmap.min() >= 0
        assert heatmap.max() <= 1.01    # floating point tolerance
        assert 0 <= pred_idx < 5
        gcam.remove_hooks()

    def test_vanilla_saliency_shape(self, cnn_model):
        x       = torch.randn(1, 3, 224, 224)
        saliency = vanilla_saliency(cnn_model, x)
        assert saliency.ndim == 2
        assert saliency.shape == (224, 224)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
