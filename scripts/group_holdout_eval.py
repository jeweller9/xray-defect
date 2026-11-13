"""Source-level hold-out evaluation for EfficientNet-B0 features.

Splits RRT-*/bam5-* sources into train/holdout GROUPS (not per-image).
Trains LogisticRegression on train sources, evaluates on fully disjoint sources.
If accuracy drops dramatically vs. the standard per-image val (0.9856),
source leakage is confirmed.
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Hold-out sources chosen to cover all 4 classes
# RRT-15R: ND-only; RRT-20R: D4-rich; RRT-12R: ND/D2 balanced;
# RRT-99R: D1-rich; RRT-88R: D1/D2 mixed
HOLDOUT_SOURCES = {"RRT-15R", "RRT-20R", "RRT-12R", "RRT-99R", "RRT-88R"}


def source_prefix(path):
    """Everything before the first underscore: 'RRT-15R_Img1_...' -> 'RRT-15R'."""
    name = Path(path).name
    return name.split("_")[0]


with open("data/splits/riawelc_splits.json") as f:
    splits = json.load(f)

items = splits["train"] + splits["val"]
print(f"Total (train+val): {len(items)}")

# Diagnostic: what sources exist, and how they distribute over classes
print("\nSource distribution across classes:")
src_class = {}
for it in items:
    src = source_prefix(it["path"])
    src_class.setdefault(src, Counter())[it["class"]] += 1
for src in sorted(src_class, key=lambda s: -sum(src_class[s].values()))[:15]:
    total = sum(src_class[src].values())
    parts = ", ".join(f"{c}:{n}" for c, n in sorted(src_class[src].items()))
    print(f"  {src:12s} total={total:5d}  {parts}")

train_idx, holdout_idx = [], []
for i, it in enumerate(items):
    src = source_prefix(it["path"])
    if src in HOLDOUT_SOURCES:
        holdout_idx.append(i)
    else:
        train_idx.append(i)

print(f"\nTrain (by source):   {len(train_idx)}")
print(f"Holdout (by source): {len(holdout_idx)}")
print(f"Holdout sources: {sorted(HOLDOUT_SOURCES)}")

# Verify class coverage
print("\nClass distribution per group:")
for name, idx in [("train", train_idx), ("holdout", holdout_idx)]:
    counts = Counter(items[i]["class"] for i in idx)
    print(f"  {name}: {dict(counts)}")
    if len(counts) < len(CLASSES):
        missing = set(CLASSES) - set(counts.keys())
        raise RuntimeError(f"{name} is missing classes: {missing}. Adjust HOLDOUT_SOURCES.")

# Load cached features
d_tr = np.load("data/features/efficientnet_b0/train_b0.npz")
d_va = np.load("data/features/efficientnet_b0/val_b0.npz")
X_all = np.concatenate([d_tr["X"], d_va["X"]], axis=0)
y_all = np.concatenate([d_tr["y"], d_va["y"]], axis=0)

y_from_items = np.array([CLS_TO_IDX[it["class"]] for it in items])
assert np.array_equal(y_all, y_from_items), "label mismatch"
assert X_all.shape[0] == len(items), f"feature count mismatch: {X_all.shape[0]} vs {len(items)}"

X_tr, y_tr = X_all[train_idx], y_all[train_idx]
X_ho, y_ho = X_all[holdout_idx], y_all[holdout_idx]

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_ho_s = scaler.transform(X_ho)

clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
clf.fit(X_tr_s, y_tr)

y_pred = clf.predict(X_ho_s)
acc = accuracy_score(y_ho, y_pred)
cm = confusion_matrix(y_ho, y_pred, labels=range(len(CLASSES)))

print(f"\n=== Source-holdout accuracy = {acc:.4f} ===")
print(classification_report(y_ho, y_pred, target_names=CLASSES, digits=4))
print("Confusion matrix (rows=true, cols=pred):")
print(cm)
print(f"Classes order: {CLASSES}")

print("\nComparison:")
print(f"  Standard val (per-image split):    0.9856")
print(f"  Source-holdout (per-source split): {acc:.4f}")
print(f"  Gap = {0.9856 - acc:+.4f}")

if acc < 0.75:
    print("\n>>> SOURCE LEAKAGE CONFIRMED. Standard val accuracy is inflated.")
    print(">>> All reported metrics must use source-holdout from now on.")
elif acc < 0.90:
    print("\n>>> Source leakage LIKELY. Investigate further (per-class breakdown above).")
else:
    print("\n>>> Model generalizes across sources. Leakage is not the main issue.")

# Save report
Path("reports").mkdir(exist_ok=True)
with open("reports/source_holdout_val.txt", "w") as f:
    f.write("Source-level hold-out evaluation (EfficientNet-B0 frozen + LR)\n")
    f.write(f"Holdout sources: {sorted(HOLDOUT_SOURCES)}\n")
    f.write(f"Train: {len(train_idx)}, Holdout: {len(holdout_idx)}\n\n")
    f.write(classification_report(y_ho, y_pred, target_names=CLASSES, digits=4))
    f.write(f"\nConfusion matrix (rows=true, cols=pred):\n{cm}\n")
    f.write(f"Classes order: {CLASSES}\n")
    f.write(f"\nSource-holdout accuracy = {acc:.4f}\n")
    f.write(f"Standard val accuracy  = 0.9856\n")
    f.write(f"Gap = {0.9856 - acc:+.4f}\n")
print("\nSaved: reports/source_holdout_val.txt")
