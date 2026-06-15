"""
src/deployment/predict_cli.py
Command-line inference for a single blood smear image.

Usage:
    python src/deployment/predict_cli.py \
        --image path/to/cell.jpg \
        --config configs/train_config.yaml \
        --gradcam \
        --output results/predictions/
"""

import os
import sys
import argparse
import yaml
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.cnn_model import build_model
from src.models.svm_classifier import load_svm
from src.explainability.gradcam import GradCAM, overlay_heatmap


TRANSFORM = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])


def predict_single(image_path: str, config: dict, use_gradcam: bool, output_dir: str):
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = config["data"]["classes"]

    # Load CNN
    model = build_model(config, num_classes=len(classes)).to(device)
    ckpt_path = config["deployment"]["model_path"]
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt.get("state_dict", ckpt))
    model.eval()

    # Load SVM
    svm = None
    svm_path = config["deployment"]["svm_path"]
    if os.path.exists(svm_path):
        svm = load_svm(svm_path)

    # Read and preprocess image
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"ERROR: Cannot read image at {image_path}")
        sys.exit(1)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor  = TRANSFORM(image=img_rgb)["image"].unsqueeze(0).to(device)

    # CNN prediction
    with torch.no_grad():
        logits, emb = model.forward_with_features(tensor)
    cnn_proba = F.softmax(logits, dim=1).cpu().numpy()[0]

    # SVM prediction (if available)
    svm_proba = None
    if svm:
        svm_proba = svm.predict_proba(emb.cpu().numpy())[0]
        final_proba = 0.6 * cnn_proba + 0.4 * svm_proba
    else:
        final_proba = cnn_proba

    pred_idx   = int(final_proba.argmax())
    pred_class = classes[pred_idx]
    confidence = float(final_proba[pred_idx])

    # Print result table
    print(f"\n{'═'*46}")
    print(f"  Image      : {Path(image_path).name}")
    print(f"  Prediction : {pred_class}")
    print(f"  Confidence : {confidence:.1%}")
    print(f"{'─'*46}")
    print(f"  {'Class':<12} {'CNN':>8}  {'SVM':>8}  {'Final':>8}")
    print(f"{'─'*46}")
    for i, cls in enumerate(classes):
        svm_col = f"{svm_proba[i]:.4f}" if svm_proba is not None else "  n/a  "
        marker  = " ◄" if i == pred_idx else ""
        print(f"  {cls:<12} {cnn_proba[i]:>8.4f}  {svm_col:>8}  {final_proba[i]:>8.4f}{marker}")
    print(f"{'═'*46}\n")

    # Save JSON result
    os.makedirs(output_dir, exist_ok=True)
    result = {
        "image":             image_path,
        "predicted_class":   pred_class,
        "predicted_index":   pred_idx,
        "confidence":        round(confidence, 4),
        "probabilities":     {cls: round(float(p), 4) for cls, p in zip(classes, final_proba)},
        "cnn_probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, cnn_proba)},
    }
    json_path = os.path.join(output_dir, "prediction.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    # Grad-CAM visualization
    if use_gradcam:
        try:
            target_layer = list(model.backbone.children())[-1]
            gcam         = GradCAM(model, target_layer)
            tensor.requires_grad_(True)
            heatmap, _   = gcam(tensor, class_idx=pred_idx)

            h, w = img_rgb.shape[:2]
            heatmap_resized = cv2.resize(heatmap, (w, h))
            overlay = overlay_heatmap(img_rgb, heatmap_resized)

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(img_rgb)
            axes[0].set_title("Original", fontsize=11)
            axes[0].axis("off")

            axes[1].imshow(heatmap_resized, cmap="jet")
            axes[1].set_title("Grad-CAM", fontsize=11)
            axes[1].axis("off")

            axes[2].imshow(overlay)
            axes[2].set_title(f"Overlay\n{pred_class} ({confidence:.1%})", fontsize=11)
            axes[2].axis("off")

            plt.tight_layout()
            cam_path = os.path.join(output_dir, "gradcam.png")
            plt.savefig(cam_path, dpi=150, bbox_inches="tight")
            plt.close()
            gcam.remove_hooks()
            print(f"[Grad-CAM] Saved to {cam_path}")
        except Exception as e:
            print(f"[Grad-CAM] Error: {e}")

    print(f"[Done] Results saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",   required=True, help="Path to blood smear image")
    parser.add_argument("--config",  default="configs/train_config.yaml")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM visualization")
    parser.add_argument("--output",  default="results/predictions")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    predict_single(args.image, config, args.gradcam, args.output)


if __name__ == "__main__":
    main()
