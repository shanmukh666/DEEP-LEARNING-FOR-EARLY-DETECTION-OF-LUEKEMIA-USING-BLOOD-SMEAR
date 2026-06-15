"""
src/models/cnn_model.py
Stage 3: CNN architecture with ResNet50 backbone.

Design:
- Pretrained ResNet50 on ImageNet (transfer learning)
- Option to freeze early backbone layers (fine-tune only later blocks)
- Custom classification head with BatchNorm + Dropout
- Feature extraction mode returns avgpool features for SVM
- Supports timm backbones (EfficientNet, ConvNeXt) as drop-in replacements
"""

from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import timm


class LeukemiaCNN(nn.Module):
    """
    Transfer-learning CNN for leukemia subtype classification.

    Args:
        num_classes: Number of output classes (default 5).
        backbone:    Backbone name – 'resnet50', 'efficientnet_b3', 'convnext_small'.
        pretrained:  Load ImageNet pretrained weights.
        freeze_layers: Number of layer groups to freeze (0 = fine-tune all).
        dropout:     Dropout probability before the final FC layer.
        feature_dim: Size of the penultimate embedding (used for SVM input).
    """

    SUPPORTED_BACKBONES = {"resnet50", "efficientnet_b3", "convnext_small"}

    def __init__(
        self,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        freeze_layers: int = 6,
        dropout: float = 0.4,
        feature_dim: int = 512,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.feature_dim = feature_dim

        # ── Build backbone ──────────────────────────────────
        if backbone == "resnet50":
            base = tvm.resnet50(
                weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            )
            in_features = base.fc.in_features          # 2048
            self.backbone = nn.Sequential(*list(base.children())[:-2])   # drop avgpool + fc
            self.pool = nn.AdaptiveAvgPool2d((1, 1))

        elif backbone.startswith("efficientnet") or backbone.startswith("convnext"):
            # Use timm for modern backbones
            self.backbone = timm.create_model(
                backbone, pretrained=pretrained, num_classes=0, global_pool=""
            )
            in_features = self.backbone.num_features
            self.pool = nn.AdaptiveAvgPool2d((1, 1))

        else:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from {self.SUPPORTED_BACKBONES}")

        # ── Freeze early layers ──────────────────────────────
        if freeze_layers > 0:
            params = list(self.backbone.parameters())
            n_freeze = int(len(params) * (freeze_layers / 10))
            for p in params[:n_freeze]:
                p.requires_grad = False

        # ── Custom classification head ───────────────────────
        self.head = nn.Sequential(
            nn.Linear(in_features, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )

        # ── Weight initialization for the head ──────────────
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward – returns class logits."""
        feat = self.backbone(x)
        feat = self.pool(feat).flatten(1)
        return self.head(feat)

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (logits, features) where features are the 512-d embedding
        BEFORE the final classification layer – used as SVM input.
        """
        feat = self.backbone(x)
        feat = self.pool(feat).flatten(1)
        embedding = self.head[:4](feat)   # up to and including Dropout
        logits = self.head[4](embedding)
        return logits, embedding

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return only the embedding (for SVM training)."""
        _, embedding = self.forward_with_features(x)
        return embedding

    def get_gradcam_layer(self) -> nn.Module:
        """Return the target layer for Grad-CAM (last conv block)."""
        if self.backbone_name == "resnet50":
            # layer4 is index -1 of the Sequential backbone (before pool)
            return list(self.backbone.children())[-1]
        return list(self.backbone.children())[-1]

    def unfreeze_all(self):
        """Unfreeze all parameters (call after warmup epochs)."""
        for p in self.parameters():
            p.requires_grad = True


class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification.

    FL(p_t) = -α_t (1 - p_t)^γ log(p_t)

    Reduces the relative loss for well-classified examples
    (high p_t), focusing training on hard examples.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.exp(log_probs)

        # Gather probabilities for ground-truth classes
        log_pt = log_probs.gather(1, targets.view(-1, 1)).squeeze(1)
        pt = probs.gather(1, targets.view(-1, 1)).squeeze(1)
        focal_weight = (1 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device)[targets]
            loss = -alpha_t * focal_weight * log_pt
        else:
            loss = -focal_weight * log_pt

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def build_model(config: dict, num_classes: int) -> LeukemiaCNN:
    """Factory function – builds model from config dict."""
    m = config["model"]
    return LeukemiaCNN(
        num_classes=num_classes,
        backbone=m["backbone"],
        pretrained=m["pretrained"],
        freeze_layers=m["freeze_layers"],
        dropout=m["dropout"],
    )


def build_loss(config: dict, class_weights: Optional[torch.Tensor] = None) -> nn.Module:
    """Return Focal or weighted CrossEntropy based on config."""
    loss_cfg = config["training"]["loss"]
    if loss_cfg["type"] == "focal":
        return FocalLoss(gamma=loss_cfg["gamma"], alpha=class_weights)
    return nn.CrossEntropyLoss(weight=class_weights)
