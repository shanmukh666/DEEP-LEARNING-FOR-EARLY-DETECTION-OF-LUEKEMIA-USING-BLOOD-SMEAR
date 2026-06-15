"""
src/models/fusion.py
Stage 5: Multi-modal fusion of CNN image features + flow cytometry data.

Flow cytometry provides quantitative cellular measurements (FSC, SSC,
CD markers) that complement morphological features from images.

Fusion strategies implemented:
  1. Late fusion   – average / learned weighted ensemble of separate predictions
  2. Early fusion  – concatenate CNN embedding + cytometry features → shared MLP
  3. Attention fusion – cross-modal attention weights cytometry by image context

Architecture:
    [Image]  → ResNet50 backbone → 512-d embedding ─┐
                                                      ├→ FusionHead → logits
    [CytoFt] → CytometryEncoder → 128-d embedding  ─┘
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────
# 1. Cytometry feature encoder
# ──────────────────────────────────────────────────────────

class CytometryEncoder(nn.Module):
    """
    Encodes a vector of flow cytometry markers into a dense embedding.

    Typical cytometry features:
        FSC-A, SSC-A, FSC-H, SSC-H,
        CD45, CD19, CD10, CD34, CD3, CD4, CD8,
        CD20, CD5, CD23, CD38, CD138  (16 dims)

    Args:
        input_dim:  Number of cytometry marker channels.
        hidden_dim: Hidden MLP width.
        output_dim: Embedding size (should match or be compatible with CNN embedding).
        dropout:    Dropout between FC layers.
    """

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dim: int = 256,
        output_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ──────────────────────────────────────────────────────────
# 2. Fusion strategies
# ──────────────────────────────────────────────────────────

class LateFusion(nn.Module):
    """
    Late (decision-level) fusion.

    Each modality produces its own class probability vector; a learnable
    scalar weight α blends them:
        P_fused = α * P_image + (1 - α) * P_cyto
    """

    def __init__(self, num_classes: int = 5):
        super().__init__()
        # Learnable fusion weight per class (initialized to 0.5)
        self.alpha = nn.Parameter(torch.ones(num_classes) * 0.5)

    def forward(
        self,
        logits_image: torch.Tensor,   # (B, C)
        logits_cyto:  torch.Tensor,   # (B, C)
    ) -> torch.Tensor:
        alpha = torch.sigmoid(self.alpha)   # keep in (0, 1)
        prob_image = F.softmax(logits_image, dim=1)
        prob_cyto  = F.softmax(logits_cyto,  dim=1)
        fused_prob = alpha * prob_image + (1 - alpha) * prob_cyto
        # Return log-probs for NLLLoss or logit-equivalent
        return torch.log(fused_prob + 1e-8)


class EarlyFusion(nn.Module):
    """
    Early (feature-level) fusion.

    Concatenates CNN embedding and cytometry embedding, then passes
    through a shared classification MLP.
    """

    def __init__(
        self,
        cnn_dim:   int = 512,
        cyto_dim:  int = 128,
        hidden_dim: int = 256,
        num_classes: int = 5,
        dropout:   float = 0.4,
    ):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(cnn_dim + cyto_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(
        self,
        feat_image: torch.Tensor,   # (B, cnn_dim)
        feat_cyto:  torch.Tensor,   # (B, cyto_dim)
    ) -> torch.Tensor:
        x = torch.cat([feat_image, feat_cyto], dim=1)
        return self.head(x)


class CrossModalAttentionFusion(nn.Module):
    """
    Cross-modal attention fusion.

    Uses the cytometry embedding as a query to attend over the CNN
    embedding, producing a context-aware weighted combination.

    This lets the model say: "given what the cytometry markers suggest,
    focus on the image regions that confirm or refute that hypothesis."
    """

    def __init__(
        self,
        cnn_dim:    int = 512,
        cyto_dim:   int = 128,
        attn_dim:   int = 128,
        num_classes: int = 5,
        dropout:    float = 0.4,
    ):
        super().__init__()
        # Project both modalities to a common attention space
        self.q_proj = nn.Linear(cyto_dim, attn_dim)
        self.k_proj = nn.Linear(cnn_dim,  attn_dim)
        self.v_proj = nn.Linear(cnn_dim,  attn_dim)

        self.out_proj = nn.Sequential(
            nn.Linear(attn_dim + cyto_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        self.scale = attn_dim ** -0.5

    def forward(
        self,
        feat_image: torch.Tensor,   # (B, cnn_dim)
        feat_cyto:  torch.Tensor,   # (B, cyto_dim)
    ) -> torch.Tensor:
        q = self.q_proj(feat_cyto)                        # (B, attn_dim)
        k = self.k_proj(feat_image)                       # (B, attn_dim)
        v = self.v_proj(feat_image)                       # (B, attn_dim)

        # Scalar dot-product attention (single token, so reduces to weighted v)
        attn_weight = torch.sigmoid((q * k).sum(dim=1, keepdim=True) * self.scale)
        context = attn_weight * v                         # (B, attn_dim)

        out = self.out_proj(torch.cat([context, feat_cyto], dim=1))
        return out


# ──────────────────────────────────────────────────────────
# 3. Unified multi-modal model
# ──────────────────────────────────────────────────────────

class MultiModalLeukemiaModel(nn.Module):
    """
    Full multi-modal model that wraps the CNN + cytometry encoder + fusion.

    Args:
        cnn_model:    Trained LeukemiaCNN (from cnn_model.py).
        fusion_type:  'late' | 'early' | 'attention'.
        cyto_input_dim: Number of flow cytometry marker channels.
        num_classes:  Number of leukemia subtypes.
    """

    def __init__(
        self,
        cnn_model:      nn.Module,
        fusion_type:    str = "early",
        cyto_input_dim: int = 16,
        num_classes:    int = 5,
    ):
        super().__init__()
        self.cnn = cnn_model
        self.cyto_encoder = CytometryEncoder(
            input_dim=cyto_input_dim, output_dim=128
        )

        if fusion_type == "late":
            # Need separate logit heads for each modality
            self.image_head = nn.Linear(512, num_classes)
            self.cyto_head  = nn.Linear(128, num_classes)
            self.fusion = LateFusion(num_classes)

        elif fusion_type == "early":
            self.fusion = EarlyFusion(
                cnn_dim=512, cyto_dim=128, num_classes=num_classes
            )

        elif fusion_type == "attention":
            self.fusion = CrossModalAttentionFusion(
                cnn_dim=512, cyto_dim=128, num_classes=num_classes
            )

        else:
            raise ValueError(f"Unknown fusion_type '{fusion_type}'")

        self.fusion_type = fusion_type

    def forward(
        self,
        images:  torch.Tensor,           # (B, 3, H, W)
        cyto_ft: torch.Tensor,           # (B, cyto_input_dim)
        return_features: bool = False,
    ) -> torch.Tensor:
        # CNN embedding (512-d)
        _, img_emb = self.cnn.forward_with_features(images)
        # Cytometry embedding (128-d)
        cyto_emb = self.cyto_encoder(cyto_ft)

        if self.fusion_type == "late":
            logits_image = self.image_head(img_emb)
            logits_cyto  = self.cyto_head(cyto_emb)
            logits = self.fusion(logits_image, logits_cyto)
        else:
            logits = self.fusion(img_emb, cyto_emb)

        if return_features:
            return logits, img_emb, cyto_emb
        return logits


# ──────────────────────────────────────────────────────────
# 4. Synthetic cytometry data generator (for testing)
# ──────────────────────────────────────────────────────────

def generate_synthetic_cytometry(
    n_samples: int,
    num_classes: int = 5,
    input_dim: int = 16,
    noise: float = 0.1,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate synthetic flow cytometry data for prototyping.

    Each class has a distinct mean marker profile based on known
    immunophenotypic patterns:
        ALL:    High CD19, CD10, CD34; Low CD3
        AML:    High CD34, CD13, CD33; Low CD19
        CLL:    High CD19, CD5, CD23; Low CD10
        CML:    High CD13, CD14; Low lymphocyte markers
        Normal: Balanced mature lymphocyte profile
    """
    torch.manual_seed(seed)

    # Class-specific mean profiles (simplified)
    profiles = torch.tensor([
        [0.8, 0.2, 0.7, 0.8, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.1, 0.1, 0.6, 0.1],  # ALL
        [0.6, 0.3, 0.2, 0.7, 0.1, 0.2, 0.1, 0.1, 0.7, 0.3, 0.1, 0.2, 0.1, 0.1, 0.1, 0.8],  # AML
        [0.3, 0.5, 0.8, 0.2, 0.1, 0.1, 0.9, 0.8, 0.1, 0.1, 0.1, 0.9, 0.8, 0.7, 0.3, 0.1],  # CLL
        [0.4, 0.6, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.8, 0.4, 0.8, 0.2, 0.1, 0.1, 0.1, 0.7],  # CML
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],  # Normal
    ])

    per_class = n_samples // num_classes
    X_list, y_list = [], []
    for cls in range(num_classes):
        samples = profiles[cls].unsqueeze(0).expand(per_class, -1)
        samples = samples + torch.randn(per_class, input_dim) * noise
        samples = torch.clamp(samples, 0, 1)
        X_list.append(samples)
        y_list.append(torch.full((per_class,), cls, dtype=torch.long))

    return torch.cat(X_list), torch.cat(y_list)
