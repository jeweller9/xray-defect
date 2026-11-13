"""M2.2 - Fine-tune EfficientNet-B0 on source-holdout split of RIAWELC.

Protocol (locked from M1):
    - Train: source-holdout train set (excludes HOLDOUT_SOURCES)
    - Eval:  source-holdout holdout set (entire sources held out)
    - Selection: best epoch by holdout accuracy (NEVER per-image val)
    - Report: via src.eval.evaluate() with bootstrap CI

Runs on MPS if available, falls back to CPU if MPS fails.

Usage:
    python scripts/finetune_efficientnet.py --epochs 15 --batch-size 32

Outputs:
    models/efficientnet_b0_finetuned.pt          - best checkpoint
    reports/finetune_history.csv                  - per-epoch train/val metrics
    reports/finetune_holdout_report.txt           - final report on holdout
    models/finetune_hyperparameters.json          - reproducibility
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score

from src.eval import (
    CLASSES, CLS_TO_IDX, HOLDOUT_SOURCES,
    load_items, source_holdout_indices, evaluate, save_report,
)
from src.models import (build_efficientnet_b0, compute_class_weights, get_device,
                        set_train_mode)


# --------------------------- Dataset ---------------------------

class RIAWELCDataset(Dataset):
    """Returns (image_tensor, label_int) - images resized to 224."""

    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        img = Image.open(it["path"]).convert("RGB")  # EfficientNet expects 3-ch
        return self.transform(img), CLS_TO_IDX[it["class"]]


def build_transforms(aug_level: str = "mild"):
    """Train: augment. Eval: resize + normalize only. No flips (X-ray asymmetric).

    aug_level:
      none  - no augmentation (control condition)
      mild  - rotation + affine only (safe for X-ray)
      heavy - adds color jitter + random erasing (was used in M2.2 - suspect)
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    ops = [transforms.Resize((224, 224))]

    if aug_level in ("mild", "heavy"):
        ops += [
            transforms.RandomRotation(degrees=15, fill=0),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05),
                                    scale=(0.95, 1.05), fill=0),
        ]
    if aug_level == "heavy":
        ops += [
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]

    ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ]
    if aug_level == "heavy":
        ops += [transforms.RandomErasing(p=0.2, scale=(0.02, 0.05), value=0)]

    train_tf = transforms.Compose(ops)
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])
    return train_tf, eval_tf


# --------------------------- Training helpers ---------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    set_train_mode(model)
    running_loss = 0.0
    n_correct = 0
    n_total = 0
    t0 = time.time()
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        n_correct += (logits.argmax(1) == y).sum().item()
        n_total += x.size(0)

        if (i + 1) % 50 == 0:
            print(f"  batch {i+1}/{len(loader)} | loss={running_loss/n_total:.4f} "
                  f"| acc={n_correct/n_total:.4f} | {time.time()-t0:.0f}s", flush=True)

    return running_loss / n_total, n_correct / n_total


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        preds = logits.argmax(1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(y.numpy())
    return np.concatenate(all_labels), np.concatenate(all_preds)


# --------------------------- Main ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--unfreeze-blocks", type=int, default=2)
    parser.add_argument("--aug-level", type=str, default="mild",
                        choices=["none", "mild", "heavy"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None,
                        help="Force device: mps/cuda/cpu. Default: auto.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = args.device or get_device()
    print(f"Device: {device}")
    print(f"Args: {vars(args)}")

    # ---- Data ----
    print("\n[1/6] Loading data and source-holdout split...")
    items = load_items("data/splits/riawelc_splits.json", ("train", "val"))
    tr_idx, ho_idx = source_holdout_indices(items)
    train_items = [items[i] for i in tr_idx]
    holdout_items = [items[i] for i in ho_idx]
    print(f"  train: {len(train_items)}, holdout: {len(holdout_items)}")

    # ---- Transforms + DataLoaders ----
    print("\n[2/6] Building transforms and dataloaders...")
    train_tf, eval_tf = build_transforms(args.aug_level)
    train_ds = RIAWELCDataset(train_items, train_tf)
    holdout_ds = RIAWELCDataset(holdout_items, eval_tf)

    nw = 2  # MPS DataLoader workers; >2 causes issues on some macOS setups
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=nw, drop_last=True)
    holdout_loader = DataLoader(holdout_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=nw)

    # ---- Model + loss + optimizer ----
    print("\n[3/6] Building model, loss, optimizer...")
    model = build_efficientnet_b0(num_classes=4,
                                  unfreeze_last_blocks=args.unfreeze_blocks).to(device)
    class_weights = compute_class_weights(train_items, boost=None).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    backbone_params = [p for n, p in model.named_parameters()
                       if p.requires_grad and not n.startswith("classifier")]
    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and n.startswith("classifier")]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone},
        {"params": head_params,     "lr": args.lr_head},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)

    # ---- Training loop ----
    print(f"\n[4/6] Training ({args.epochs} epochs, early stop patience {args.patience})...")
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    history = []
    best_holdout_acc = 0.0
    best_epoch = -1
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion,
                                                optimizer, device)
        y_ho, y_pred_ho = predict(model, holdout_loader, device)
        holdout_acc = accuracy_score(y_ho, y_pred_ho)
        scheduler.step()

        print(f"  train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
              f"holdout_acc={holdout_acc:.4f} | {time.time()-t0:.0f}s")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "holdout_acc": holdout_acc,
            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"],
        })

        if holdout_acc > best_holdout_acc:
            best_holdout_acc = holdout_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), "models/efficientnet_b0_finetuned.pt")
            print(f"  ✓ new best (holdout_acc={best_holdout_acc:.4f}), checkpoint saved")
        else:
            epochs_without_improvement += 1
            print(f"  no improvement ({epochs_without_improvement}/{args.patience})")
            if epochs_without_improvement >= args.patience:
                print(f"  early stopping at epoch {epoch}")
                break

    # ---- Save artifacts ----
    print(f"\n[5/6] Saving history and hyperparameters...")
    with open("reports/finetune_history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    with open("models/finetune_hyperparameters.json", "w") as f:
        json.dump({
            "args": vars(args),
            "best_epoch": best_epoch,
            "best_holdout_acc": best_holdout_acc,
            "holdout_sources": sorted(HOLDOUT_SOURCES),
            "n_train": len(train_items),
            "n_holdout": len(holdout_items),
            "classes": CLASSES,
        }, f, indent=2)

    # ---- Final eval with best checkpoint ----
    print(f"\n[6/6] Final evaluation of best checkpoint (epoch {best_epoch})...")
    model.load_state_dict(torch.load("models/efficientnet_b0_finetuned.pt",
                                     map_location=device, weights_only=True))
    y_ho, y_pred_ho = predict(model, holdout_loader, device)
    result = evaluate(y_ho, y_pred_ho,
                     title=f"EfficientNet-B0 fine-tuned (epoch {best_epoch}) - source-holdout",
                     include_ci=True)
    save_report(result, "reports/finetune_holdout_report.txt")

    # ---- Summary comparison ----
    print("\n=== M2.2 summary ===")
    print(f"Frozen LP baseline (source-holdout): 0.8646")
    print(f"Fine-tuned (source-holdout):         {result['accuracy']:.4f}")
    delta = result["accuracy"] - 0.8646
    print(f"Delta:                               {delta:+.4f}")
    if delta > 0:
        print("✓ Fine-tune improves over frozen LP. Use fine-tuned model.")
    else:
        print("⚠ Fine-tune does NOT beat frozen LP. Consider:")
        print("  - keep frozen LP as final model")
        print("  - try --unfreeze-blocks 1 or 3")
        print("  - reduce augmentations (they may be too aggressive)")
        print("  - more epochs / different lr")


if __name__ == "__main__":
    main()
