"""Model factory + class weighting for RIAWELC fine-tuning.

Uses AdaBN (Adaptive Batch Normalization) for domain adaptation:
    BatchNorm running statistics are updated for all layers, but only the head
    and last 2 blocks have trainable weights. This regularizes the model
    and adapts it to the X-ray intensity distribution.
"""

from __future__ import annotations

from collections import Counter

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.eval import CLASSES


def build_efficientnet_b0(num_classes: int = 4, unfreeze_last_blocks: int = 2) -> nn.Module:
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if unfreeze_last_blocks == -1:
        for p in model.features.parameters():
            p.requires_grad = True
    elif unfreeze_last_blocks > 0:
        for block in list(model.features)[-unfreeze_last_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"Model: EfficientNet-B0 | trainable: {n_trainable:,} / {n_total:,} "
        f"({100 * n_trainable / n_total:.1f}%)"
    )
    return model


def compute_class_weights(items: list[dict], boost: dict[str, float] | None = None) -> torch.Tensor:
    if boost is None:
        boost = {}
    counts = Counter(it["class"] for it in items)
    n = sum(counts.values())
    k = len(CLASSES)
    weights = [n / (k * counts[cls]) * boost.get(cls, 1.0) for cls in CLASSES]
    weights = torch.tensor(weights, dtype=torch.float32)
    print(f"Class counts:  {dict(counts)}")
    print(
        f"Class weights: {dict(zip(CLASSES, [round(float(w), 3) for w in weights], strict=False))}"
    )
    return weights


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def set_train_mode(model: nn.Module) -> None:
    """AdaBN: Update BatchNorm statistics for all layers during training."""
    model.train()
