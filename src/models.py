"""Model factory + class weighting for RIAWELC fine-tuning.

Kept separate from scripts so that ablations/ensembles reuse the same
construction logic.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from src.eval import CLASSES, CLS_TO_IDX


def build_efficientnet_b0(num_classes: int = 4,
                          unfreeze_last_blocks: int = 2) -> nn.Module:
    """EfficientNet-B0 with new classifier head.

    unfreeze_last_blocks: how many of the last feature blocks to train.
                          0 = only classifier head (frozen backbone).
                          2 = last two MBConv blocks + head (recommended).
                          -1 = full backbone (danger: overfitting on 14k).
    """
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Replace classifier: Dropout + Linear(1280 -> num_classes)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )

    # Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    # Always train classifier head
    for p in model.classifier.parameters():
        p.requires_grad = True

    # Optionally unfreeze last N feature blocks
    if unfreeze_last_blocks == -1:
        for p in model.features.parameters():
            p.requires_grad = True
    elif unfreeze_last_blocks > 0:
        for block in list(model.features)[-unfreeze_last_blocks:]:
            for p in block.parameters():
                p.requires_grad = True

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Model: EfficientNet-B0 | trainable: {n_trainable:,} / {n_total:,} "
          f"({100 * n_trainable / n_total:.1f}%)")
    return model


def compute_class_weights(items: list[dict],
                          boost: dict[str, float] | None = None
                          ) -> torch.Tensor:
    """Balanced class weights × per-class boost.

    boost defaults: ND ×1.3, D4 ×1.5 (identified as weak classes in M1);
    D1, D2 stay at 1.0 (well-learned already).
    """
    if boost is None:
        boost = {"NoDifetto": 1.3, "Difetto1": 1.0, "Difetto2": 1.0, "Difetto4": 1.5}

    counts = Counter(it["class"] for it in items)
    n = sum(counts.values())
    k = len(CLASSES)
    weights = []
    for cls in CLASSES:
        w = n / (k * counts[cls]) * boost.get(cls, 1.0)
        weights.append(w)
    weights = torch.tensor(weights, dtype=torch.float32)
    print(f"Class counts: {dict(counts)}")
    print(f"Class weights: {dict(zip(CLASSES, [round(float(w), 3) for w in weights]))}")
    return weights


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
