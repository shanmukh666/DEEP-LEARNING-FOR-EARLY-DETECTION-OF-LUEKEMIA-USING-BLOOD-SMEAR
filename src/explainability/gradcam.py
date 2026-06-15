"""
src/explainability/gradcam.py
Stage 6: Grad-CAM visual explainability.

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights the
image regions the CNN attended to when making its prediction.

How it works:
    1. Forward pass → record activations at target conv layer.
    2. Backward pass of the class score → record gradients.
    3. Global average pool the gradients → per-channel weights α_k.
    4. Weighted sum of activations + ReLU → coarse heatmap.
    5. Upsample to input resolution and overlay on original image.

References:
    Selvaraju et al. (2017) "Grad-CAM: Visual Explanations from Deep Networks
    via Gradient-based Localization" https://arxiv.org/abs/1610.02391
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────
# Hook-based Grad-CAM
# ──────────────────────────────────────────────────────────

class GradCAM:
    """
    Grad-CAM implementation using forward/backward hooks.

    Usage:
        gcam = GradCAM(model, target_layer=model.backbone[-1])
        heatmap = gcam(image_tensor, class_idx=0)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self._activations = None
        self._gradients   = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        self._bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __call__(
        self,
        x: torch.Tensor,           # (1, 3, H, W) – single image
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute Grad-CAM heatmap.

        Args:
            x:         Input image tensor (batch size = 1).
            class_idx: Target class index. If None, uses the predicted class.

        Returns:
            heatmap: (H, W) float32 array in [0, 1].
        """
        self.model.eval()
        x = x.requires_grad_(True)

        # Forward
        logits = self.model(x)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # Backward for the target class score
        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        # Grad-CAM computation
        # α_k = (1/Z) Σ_{ij} ∂y^c / ∂A^k_{ij}
        grads    = self._gradients[0]        # (C, h, w)
        acts     = self._activations[0]      # (C, h, w)
        weights  = grads.mean(dim=(1, 2))    # (C,) – global avg pool of gradients

        # Weighted sum of feature maps
        cam = (weights[:, None, None] * acts).sum(dim=0)  # (h, w)
        cam = F.relu(cam)                    # Keep only positive contributions

        # Normalize to [0, 1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        heatmap = cam.cpu().numpy()
        return heatmap, class_idx


class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++ (Chattopadhyay et al., 2018).
    Uses second-order gradient information for more precise localization,
    especially when multiple instances of the same class appear in an image.
    """

    def __call__(
        self,
        x: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        self.model.eval()
        x = x.requires_grad_(True)

        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward(retain_graph=True)

        grads = self._gradients[0]      # (C, h, w)
        acts  = self._activations[0]    # (C, h, w)

        # Grad-CAM++ weighting
        grads_sq  = grads ** 2
        grads_cub = grads ** 3
        alpha = grads_sq / (
            2 * grads_sq + (acts * grads_cub).sum(dim=(1, 2), keepdim=True) + 1e-8
        )
        weights = (alpha * F.relu(grads)).sum(dim=(1, 2))   # (C,)

        cam = (weights[:, None, None] * acts).sum(dim=0)
        cam = F.relu(cam)

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam.cpu().numpy(), class_idx


# ──────────────────────────────────────────────────────────
# Overlay and visualization utilities
# ──────────────────────────────────────────────────────────

def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Overlay a Grad-CAM heatmap on the original image.

    Args:
        image:    (H, W, 3) uint8 RGB image.
        heatmap:  (H, W) float32 in [0, 1].
        colormap: OpenCV colormap constant.
        alpha:    Heatmap transparency.

    Returns:
        Overlay (H, W, 3) uint8.
    """
    # Resize heatmap to match image
    h, w = image.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)

    # Apply colormap
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored       = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb   = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = cv2.addWeighted(image, 1 - alpha, colored_rgb, alpha, 0)
    return overlay


def visualize_gradcam_batch(
    model:       nn.Module,
    images:      torch.Tensor,           # (B, 3, H, W)
    labels:      torch.Tensor,           # (B,)
    class_names: List[str],
    target_layer: nn.Module,
    device:      torch.device,
    save_dir:    str,
    n_samples:   int = 8,
    method:      str = "gradcam",        # 'gradcam' or 'gradcam++'
) -> None:
    """
    Generate and save Grad-CAM visualizations for a batch of images.
    Creates a grid figure with original | heatmap | overlay columns.
    """
    os.makedirs(save_dir, exist_ok=True)

    CAMClass = GradCAMPlusPlus if method == "gradcam++" else GradCAM
    gcam = CAMClass(model, target_layer)

    n = min(n_samples, images.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes[None, :]

    # ImageNet denormalization
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std  = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    imgs_denorm = (images[:n].cpu() * std + mean).clamp(0, 1)

    for i in range(n):
        img_tensor = images[i:i+1].to(device)
        img_np     = (imgs_denorm[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)

        heatmap, pred_idx = gcam(img_tensor)

        overlay = overlay_heatmap(img_np, heatmap)

        true_label = class_names[labels[i].item()]
        pred_label = class_names[pred_idx]
        color      = "green" if pred_idx == labels[i].item() else "red"

        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f"Original\nTrue: {true_label}", fontsize=9)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(heatmap, cmap="jet")
        axes[i, 1].set_title("Grad-CAM heatmap", fontsize=9)
        axes[i, 1].axis("off")

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title(f"Overlay\nPred: {pred_label}", fontsize=9, color=color)
        axes[i, 2].axis("off")

    plt.suptitle(f"Grad-CAM Explainability ({method.upper()})", fontsize=13, y=1.01)
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"gradcam_{method}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    gcam.remove_hooks()
    print(f"[Grad-CAM] Saved visualization to {save_path}")


# ──────────────────────────────────────────────────────────
# Saliency map (simpler baseline)
# ──────────────────────────────────────────────────────────

def vanilla_saliency(
    model: nn.Module,
    x: torch.Tensor,
    class_idx: Optional[int] = None,
) -> np.ndarray:
    """
    Compute vanilla saliency (gradient of class score w.r.t. input).

    Simpler and noisier than Grad-CAM; included as a comparison baseline.
    """
    model.eval()
    x = x.requires_grad_(True)
    logits = model(x)
    if class_idx is None:
        class_idx = logits.argmax(1).item()
    model.zero_grad()
    logits[0, class_idx].backward()
    saliency = x.grad[0].abs().max(dim=0)[0].cpu().numpy()
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
    return saliency
