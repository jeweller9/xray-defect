"""Model factory + class weighting for RIAWELC fine-tuning."""
from __future__ import annotations

from collections import Counter

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from src.eval import CLASSES


def build_efficientnet_b0(num_classes: int = 4,
                          unfreeze_last_blocks: int = 2) -> nn.Module:
    """EfficientNet-B0 with new classifier head.

    unfreeze_last_blocks: 0 = only head (frozen backbone),
                          2 = last two MBConv blocks + head,
                          -1 = full backbone.
    """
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
    print(f"Model: EfficientNet-B0 | trainable: {n_trainable:,} / {n_total:,} "
          f"({100 * n_trainable / n_total:.1f}%)")
    return model


def compute_class_weights(items: list[dict],
                          boost: dict[str, float] | None = None
                          ) -> torch.Tensor:
    """Balanced class weights, optionally with per-class boost.

    Default: NO boost (pure balanced). This is the control condition.
    Pass boost={"Difetto4": 1.5, ...} explicitly if you want to test it.
    """
    if boost is None:
        boost = {}  # no boost by default

    counts = Counter(it["class"] for it in items)
    n = sum(counts.values())
    k = len(CLASSES)
    weights = [n / (k * counts[cls]) * boost.get(cls, 1.0) for cls in CLASSES]
    weights = torch.tensor(weights, dtype=torch.float32)
    print(f"Class counts:  {dict(counts)}")
    print(f"Class weights: {dict(zip(CLASSES, [round(float(w), 3) for w in weights]))}")
    return weights


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def freeze_backbone_batchnorm(model: nn.Module) -> None:
    """Force all BatchNorm2d in backbone into eval mode.

    Must be called AFTER model.train() in each epoch. Without this,
    BN running stats update even when requires_grad=False, changing
    the features the head sees and effectively leaking train statistics.
    """
    for m in model.features.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def set_train_mode(model: nn.Module) -> None:
    """Set model.train() but keep backbone BatchNorm in eval mode."""
    model.train()
    freeze_backbone_batchnorm(model)
