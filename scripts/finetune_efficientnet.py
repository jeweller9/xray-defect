"""M2.2 - Fine-tune EfficientNet-B0 using Grouped Splits (Train / Dev)."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.eval import CLS_TO_IDX
from src.models import build_efficientnet_b0, compute_class_weights, get_device, set_train_mode


class RIAWELCDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        it = self.items[idx]
        img = Image.open(it["path"]).convert("RGB")
        return self.transform(img), CLS_TO_IDX[it["class"]]

def build_transforms(aug_level="mild"):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    ops = [transforms.Resize((224, 224))]
    if aug_level in ("mild", "heavy"):
        ops += [
            transforms.RandomRotation(degrees=15, fill=0),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=0),
        ]
    if aug_level == "heavy":
        ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2))
    ops += [transforms.ToTensor(), transforms.Normalize(mean=imagenet_mean, std=imagenet_std)]
    if aug_level == "heavy":
        ops.append(transforms.RandomErasing(p=0.2, scale=(0.02, 0.05), value=0))
    return transforms.Compose(ops), transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

def set_seed(seed: int):
    """Set seed for all random number generators + determinism (T4)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Note: use_deterministic_algorithms may fail on some ops; enable cautiously
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def _worker_init_fn(worker_id: int):
    """Init worker process with its own seed (T4)."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)

def train_one_epoch(model, loader, criterion, optimizer, device):
    set_train_mode(model) 
    running_loss, n_correct, n_total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        n_correct += (logits.argmax(1) == y).sum().item()
        n_total += x.size(0)
    return running_loss / n_total, n_correct / n_total

@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        all_preds.append(logits.argmax(1).cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_labels), np.concatenate(all_preds)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--unfreeze-blocks", type=int, default=2)
    parser.add_argument("--aug-level", type=str, default="mild", choices=["none", "mild", "heavy"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = args.device or get_device()
    print(f"Device: {device} | Seed: {args.seed}")

    split_json = "data/splits/riawelc_grouped_splits.json"
    with open(split_json) as f:
        splits = json.load(f)
    train_items = splits["train"]
    dev_items = splits["dev"]

    print(f"Train: {len(train_items)}, Dev: {len(dev_items)}")

    train_tf, eval_tf = build_transforms(args.aug_level)
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        RIAWELCDataset(train_items, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        worker_init_fn=_worker_init_fn,
        generator=train_generator,
    )
    dev_loader = DataLoader(RIAWELCDataset(dev_items, eval_tf), batch_size=args.batch_size, shuffle=False)

    model = build_efficientnet_b0(num_classes=4, unfreeze_last_blocks=args.unfreeze_blocks).to(device)
    class_weights = compute_class_weights(train_items).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("classifier")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("classifier")]
    
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone},
        {"params": head_params, "lr": args.lr_head},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_dir = Path(f"models/runs/seed_{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    history = []
    best_dev_f1 = 0.0
    best_epoch = -1
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        y_dev, y_pred_dev = predict(model, dev_loader, device)
        
        dev_acc = accuracy_score(y_dev, y_pred_dev)
        dev_f1 = f1_score(y_dev, y_pred_dev, average="macro", zero_division=0)
        scheduler.step()

        print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | dev_acc={dev_acc:.4f} | dev_macro_f1={dev_f1:.4f}")

        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "dev_acc": dev_acc, "dev_f1": dev_f1})

        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), run_dir / "best_model.pt")
            print(f"  -> New best dev_f1: {best_dev_f1:.4f}, checkpoint saved.")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping.")
                break

    with open(run_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    print(f"Training complete. Best epoch: {best_epoch} (dev_f1={best_dev_f1:.4f})")

if __name__ == "__main__":
    main()
