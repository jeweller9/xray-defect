"""EfficientNet-B0 frozen + LogisticRegression on RIAWELC.

Pipeline:
1. Frozen ImageNet-pretrained EfficientNet-B0 as feature extractor (1280-d).
2. Cache features to disk (data/features/efficientnet_b0/) to avoid recompute.
3. Train LogisticRegression on cached features.
4. Report accuracy + bootstrap CI, compare with classical baseline (0.5422).
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

SPLIT_JSON = "data/splits/riawelc_splits.json"
CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
FEAT_DIR = Path("data/features/efficientnet_b0")
FEAT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
NUM_WORKERS = 2
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class RIAWELCImages(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        img = Image.open(it["path"]).convert("RGB")
        return self.transform(img), CLS_TO_IDX[it["class"]]


def load_split(split):
    with open(SPLIT_JSON) as f:
        return json.load(f)[split]


def build_model():
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)
    model.classifier = nn.Identity()  # output = 1280-d features
    model.eval()
    return model.to(DEVICE)


def _cache_key(split: str) -> str:
    """D9: cache key includes hash of splits JSON + checkpoint."""
    import hashlib
    with open(SPLIT_JSON, "rb") as f:
        splits_hash = hashlib.md5(f.read()).hexdigest()[:8]
    return f"{split}_b0_{splits_hash}"


def extract_features(split, model, transform):
    cache_path = FEAT_DIR / f"{_cache_key(split)}.npz"
    if cache_path.exists():
        print(f"  loading cached features from {cache_path}", flush=True)
        d = np.load(cache_path)
        return d["X"], d["y"]

    items = load_split(split)
    ds = RIAWELCImages(items, transform)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    feats, labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, (x, y) in enumerate(dl):
            x = x.to(DEVICE)
            f = model(x)
            feats.append(f.cpu().numpy())
            labels.append(y.numpy())
            if (i + 1) % 25 == 0:
                elapsed = time.time() - t0
                done = (i + 1) * BATCH_SIZE
                rate = done / elapsed
                eta = (len(items) - done) / rate if rate > 0 else 0
                print(
                    f"  batch {i + 1}/{len(dl)} ({done}/{len(items)}) "
                    f"{elapsed:.0f}s, ETA {eta:.0f}s",
                    flush=True,
                )

    X = np.concatenate(feats, axis=0)
    y = np.concatenate(labels, axis=0)
    print(f"  extracted {X.shape} in {time.time() - t0:.1f}s", flush=True)

    np.savez_compressed(cache_path, X=X, y=y)
    print(f"  cached to {cache_path}", flush=True)
    return X, y


def bootstrap_ci(y_true, y_pred, n_boot=1000, alpha=0.05, seed=42):
    correct = (y_pred == y_true).astype(int)
    n = len(correct)
    rng = np.random.default_rng(seed)
    accs = np.array([correct[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return (
        correct.mean(),
        np.percentile(accs, 100 * alpha / 2),
        np.percentile(accs, 100 * (1 - alpha / 2)),
    )


def main():
    print(f"Device: {DEVICE}", flush=True)
    if DEVICE == "mps":
        print(f"  MPS available: {torch.backends.mps.is_available()}", flush=True)

    print("\nBuilding frozen EfficientNet-B0...", flush=True)
    model = build_model()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  parameters: {n_params:,}", flush=True)

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    print("\nExtracting train features...", flush=True)
    X_tr, y_tr = extract_features("train", model, transform)
    print("\nExtracting val features...", flush=True)
    X_va, y_va = extract_features("val", model, transform)

    print(f"\nShapes: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)

    print("\nTraining LogisticRegression...", flush=True)
    t0 = time.time()
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    clf.fit(X_tr_s, y_tr)
    print(f"  trained in {time.time() - t0:.1f}s", flush=True)

    print("\nEvaluating on val...", flush=True)
    y_pred = clf.predict(X_va_s)
    report = classification_report(y_va, y_pred, target_names=CLASSES, digits=4)
    print(report)
    cm = confusion_matrix(y_va, y_pred)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)
    print(f"Classes order: {CLASSES}")

    acc, lo, hi = bootstrap_ci(y_va, y_pred)
    print(f"\nAccuracy = {acc:.4f} [95% CI: {lo:.4f}, {hi:.4f}]")

    with open("reports/efficientnet_linear_probe_val.txt", "w") as f:
        f.write("EfficientNet-B0 (frozen, ImageNet1K) + LogisticRegression\n")
        f.write(f"Device: {DEVICE}\n")
        f.write(f"Feature dim: {X_tr.shape[1]}\n")
        f.write(f"Train: {len(X_tr)}, Val: {len(X_va)}\n\n")
        f.write(report)
        f.write(f"\nConfusion matrix (rows=true, cols=pred):\n{cm}\n")
        f.write(f"Classes order: {CLASSES}\n")
        f.write(f"Accuracy = {acc:.4f} [95% CI: {lo:.4f}, {hi:.4f}]\n")

    joblib.dump(
        {"scaler": scaler, "clf": clf, "classes": CLASSES},
        "models/efficientnet_b0_linear_probe.joblib",
    )
    print(
        "\nSaved: reports/efficientnet_linear_probe_val.txt, models/efficientnet_b0_linear_probe.joblib"
    )

    print("\n=== Comparison with classical baseline ===")
    print("Classical (HOG+SVM): 0.5422 [0.5297, 0.5543]")
    print(f"EfficientNet-B0 LP: {acc:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"Delta: {acc - 0.5422:+.4f}")


if __name__ == "__main__":
    main()
