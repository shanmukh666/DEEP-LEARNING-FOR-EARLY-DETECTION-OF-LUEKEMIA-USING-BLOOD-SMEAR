"""
src/deployment/app.py
Stage 8: Flask REST API for real-time leukemia classification.

Endpoints:
    POST /predict          – Single image → class probabilities + Grad-CAM
    POST /predict/batch    – Multiple images → batch predictions
    GET  /health           – Service health check
    GET  /classes          – Return class names
    GET  /model/info       – Model metadata

Usage:
    python src/deployment/app.py --config configs/train_config.yaml
    curl -X POST /predict -F "image=@cell.jpg"
"""

import os
import sys
import io
import base64
import time
import json
import argparse
import yaml
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.cnn_model import build_model
from src.models.svm_classifier import load_svm
from src.explainability.gradcam import GradCAM, overlay_heatmap


# ──────────────────────────────────────────────────────────
# Global model state
# ──────────────────────────────────────────────────────────

app    = Flask(__name__)
CORS(app)

MODEL   = None
SVM     = None
DEVICE  = None
CLASSES = None
CONFIG  = None
GCAM    = None

# ImageNet normalization for inference
TRANSFORM = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])


def load_models(config: dict) -> None:
    """Load CNN and SVM models into global state."""
    global MODEL, SVM, DEVICE, CLASSES, GCAM

    DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CLASSES = config["data"]["classes"]

    # CNN
    MODEL = build_model(config, num_classes=len(CLASSES)).to(DEVICE)
    ckpt_path = config["deployment"]["model_path"]
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        state = ckpt.get("state_dict", ckpt)
        MODEL.load_state_dict(state)
        print(f"[API] CNN loaded from {ckpt_path}")
    else:
        print(f"[API] WARNING: CNN checkpoint not found at {ckpt_path} – using random weights")
    MODEL.eval()

    # Grad-CAM target layer
    try:
        target_layer = list(MODEL.backbone.children())[-1]
        GCAM = GradCAM(MODEL, target_layer)
    except Exception as e:
        print(f"[API] Grad-CAM setup failed: {e}")
        GCAM = None

    # SVM (optional)
    svm_path = config["deployment"]["svm_path"]
    if os.path.exists(svm_path):
        SVM = load_svm(svm_path)
    else:
        print(f"[API] SVM not found at {svm_path} – CNN-only mode")


# ──────────────────────────────────────────────────────────
# Image preprocessing
# ──────────────────────────────────────────────────────────

def preprocess_image(file_bytes: bytes) -> tuple:
    """
    Decode image bytes → (PIL Image, numpy RGB, tensor).
    Returns:
        pil_img:    PIL Image for display.
        np_img:     (H, W, 3) uint8 numpy array (original size, RGB).
        tensor:     (1, 3, 224, 224) float tensor ready for inference.
    """
    pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    np_img  = np.array(pil_img)

    augmented = TRANSFORM(image=np_img)
    tensor    = augmented["image"].unsqueeze(0).to(DEVICE)
    return pil_img, np_img, tensor


def tensor_to_base64_png(tensor: torch.Tensor) -> str:
    """Convert a CHW tensor to a base64-encoded PNG string."""
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std  = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    img  = (tensor.cpu().squeeze() * std + mean).clamp(0, 1)
    img  = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    _, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode("utf-8")


def overlay_to_base64(np_img: np.ndarray, heatmap: np.ndarray) -> str:
    """Overlay Grad-CAM heatmap on original image and encode as base64."""
    h, w = np_img.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    overlay    = overlay_heatmap(np_img, hm_resized)
    _, buf     = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode("utf-8")


# ──────────────────────────────────────────────────────────
# Inference helpers
# ──────────────────────────────────────────────────────────

@torch.no_grad()
def cnn_predict(tensor: torch.Tensor) -> tuple:
    """Returns (proba array, predicted class index, feature embedding)."""
    logits, emb = MODEL.forward_with_features(tensor)
    proba = F.softmax(logits, dim=1).cpu().numpy()[0]
    pred  = int(proba.argmax())
    return proba, pred, emb.cpu().numpy()[0]


def svm_predict(embedding: np.ndarray) -> tuple:
    """Returns (svm_proba array, svm_predicted class index)."""
    if SVM is None:
        return None, None
    svm_proba = SVM.predict_proba(embedding[None])[0]
    svm_pred  = int(svm_proba.argmax())
    return svm_proba, svm_pred


def ensemble_predict(cnn_proba, svm_proba, alpha: float = 0.6):
    """Weighted ensemble: CNN probability α + SVM probability (1-α)."""
    if svm_proba is None:
        return cnn_proba
    return alpha * cnn_proba + (1 - alpha) * svm_proba


# ──────────────────────────────────────────────────────────
# API endpoints
# ──────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":  "healthy",
        "model":   "LeukemiaCNN (ResNet50)",
        "svm":     SVM is not None,
        "device":  str(DEVICE),
        "classes": CLASSES,
    })


@app.route("/classes", methods=["GET"])
def get_classes():
    return jsonify({"classes": CLASSES, "num_classes": len(CLASSES)})


@app.route("/model/info", methods=["GET"])
def model_info():
    total_params = sum(p.numel() for p in MODEL.parameters())
    trainable    = sum(p.numel() for p in MODEL.parameters() if p.requires_grad)
    return jsonify({
        "backbone":         "resnet50",
        "total_params":     total_params,
        "trainable_params": trainable,
        "input_size":       "3×224×224",
        "feature_dim":      512,
        "num_classes":      len(CLASSES),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single image prediction.

    Request:
        multipart/form-data with field 'image'.
        Optional query params:
            ?gradcam=true        – include Grad-CAM overlay in response
            ?ensemble=true       – use CNN + SVM ensemble
            ?alpha=0.6           – CNN ensemble weight

    Response JSON:
        {
            "predicted_class":   "ALL",
            "predicted_index":   0,
            "confidence":        0.921,
            "probabilities":     {"ALL": 0.921, "AML": 0.043, ...},
            "svm_probabilities": {...},   (if SVM available)
            "ensemble_probabilities": {...},
            "gradcam_overlay":   "<base64 PNG>",  (if requested)
            "inference_ms":      24.3
        }
    """
    if "image" not in request.files:
        return jsonify({"error": "No image field in request"}), 400

    file_bytes = request.files["image"].read()
    use_gradcam  = request.args.get("gradcam",  "false").lower() == "true"
    use_ensemble = request.args.get("ensemble", "true").lower()  == "true"
    alpha        = float(request.args.get("alpha", 0.6))

    t0 = time.time()
    try:
        pil_img, np_img, tensor = preprocess_image(file_bytes)
    except Exception as e:
        return jsonify({"error": f"Image decode failed: {e}"}), 400

    # CNN prediction
    cnn_proba, cnn_pred, embedding = cnn_predict(tensor)

    # SVM prediction
    svm_proba, svm_pred = svm_predict(embedding)

    # Ensemble
    final_proba = ensemble_predict(cnn_proba, svm_proba, alpha) if use_ensemble else cnn_proba
    final_pred  = int(final_proba.argmax())

    response = {
        "predicted_class":        CLASSES[final_pred],
        "predicted_index":        final_pred,
        "confidence":             round(float(final_proba[final_pred]), 4),
        "probabilities":          {cls: round(float(p), 4) for cls, p in zip(CLASSES, final_proba)},
        "cnn_probabilities":      {cls: round(float(p), 4) for cls, p in zip(CLASSES, cnn_proba)},
        "inference_ms":           round((time.time() - t0) * 1000, 1),
    }

    if svm_proba is not None:
        response["svm_probabilities"] = {
            cls: round(float(p), 4) for cls, p in zip(CLASSES, svm_proba)
        }

    # Grad-CAM overlay
    if use_gradcam and GCAM is not None:
        try:
            heatmap, _ = GCAM(tensor.requires_grad_(True), class_idx=final_pred)
            response["gradcam_overlay"] = overlay_to_base64(np_img, heatmap)
        except Exception as e:
            response["gradcam_error"] = str(e)

    return jsonify(response)


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction for multiple images.

    Request: multipart/form-data with multiple 'images' fields.
    Response: list of prediction results (same schema as /predict).
    """
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "No images provided"}), 400

    results = []
    for f in files:
        try:
            _, _, tensor = preprocess_image(f.read())
            cnn_proba, cnn_pred, embedding = cnn_predict(tensor)
            svm_proba, _                   = svm_predict(embedding)
            final_proba = ensemble_predict(cnn_proba, svm_proba)
            final_pred  = int(final_proba.argmax())
            results.append({
                "filename":        f.filename,
                "predicted_class": CLASSES[final_pred],
                "confidence":      round(float(final_proba[final_pred]), 4),
                "probabilities":   {cls: round(float(p), 4) for cls, p in zip(CLASSES, final_proba)},
            })
        except Exception as e:
            results.append({"filename": f.filename, "error": str(e)})

    return jsonify({"results": results, "total": len(results)})


# ──────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Leukemia Classification API")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--host",   default=None)
    parser.add_argument("--port",   type=int, default=None)
    parser.add_argument("--debug",  action="store_true")
    args = parser.parse_args()

    global CONFIG
    with open(args.config) as f:
        CONFIG = yaml.safe_load(f)

    load_models(CONFIG)

    host  = args.host  or CONFIG["deployment"]["host"]
    port  = args.port  or CONFIG["deployment"]["port"]
    debug = args.debug or CONFIG["deployment"]["debug"]

    print(f"\n[API] Leukemia Detection API running on http://{host}:{port}")
    print(f"[API] Classes: {CLASSES}")
    print(f"[API] Device : {DEVICE}")
    print(f"[API] SVM    : {'loaded' if SVM else 'not found'}")
    print(f"[API] Endpoints: GET /health  POST /predict  POST /predict/batch\n")

    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
