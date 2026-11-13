"""Same source-holdout protocol, but for classical HOG features.

Purpose: fair comparison with EfficientNet-B0 (0.8646 on this holdout).
If classical also drops by ~12 pp, then the leakage affects both methods
equally and DL advantage is real. If classical drops more, DL advantage is
larger than the per-image comparison suggests.
"""
import json
import re
from pathlib import Path
from collections import Counter

import numpy as np
import cv2
import joblib
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

SPLIT_JSON = "data/splits/riawelc_splits.json"
CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE = 128
HOLDOUT_SOURCES = {"RRT-15R", "RRT-20R", "RRT-12R", "RRT-99R", "RRT-88R"}
FEAT_CACHE = Path("data/features/hog_128")
FEAT_CACHE.mkdir(parents=True, exist_ok=True)


def source_prefix(path):
    return Path(path).name.split("_")[0]


def feats(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return hog(img, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), visualize=False)


def get_features(items, tag):
    cache = FEAT_CACHE / f"{tag}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["y"]
    print(f"Extracting HOG for {tag} ({len(items)})...", flush=True)
    X = np.stack([feats(it["path"]) for it in items])
    y = np.array([CLS_TO_IDX[it["class"]] for it in items])
    np.savez_compressed(cache, X=X, y=y)
    return X, y


with open(SPLIT_JSON) as f:
    splits = json.load(f)
items = splits["train"] + splits["val"]

train_idx, holdout_idx = [], []
for i, it in enumerate(items):
    src = source_prefix(it["path"])
    (holdout_idx if src in HOLDOUT_SOURCES else train_idx).append(i)

print(f"Train: {len(train_idx)}, Holdout: {len(holdout_idx)}")
print("Train classes:", dict(Counter(items[i]["class"] for i in train_idx)))
print("Holdout classes:", dict(Counter(items[i]["class"] for i in holdout_idx)))

X_all, y_all = get_features(items, "all")
X_tr, y_tr = X_all[train_idx], y_all[train_idx]
X_ho, y_ho = X_all[holdout_idx], y_all[holdout_idx]

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_ho_s = scaler.transform(X_ho)

clf = LinearSVC(C=0.1, max_iter=2000, class_weight="balanced")
clf.fit(X_tr_s, y_tr)

y_pred = clf.predict(X_ho_s)
acc = accuracy_score(y_ho, y_pred)
cm = confusion_matrix(y_ho, y_pred, labels=range(len(CLASSES)))

print(f"\n=== Classical HOG+SVM, source-holdout accuracy = {acc:.4f} ===")
print(classification_report(y_ho, y_pred, target_names=CLASSES, digits=4))
print("Confusion matrix (rows=true, cols=pred):")
print(cm)

print("\n=== HEAD-TO-HEAD on same source-holdout ===")
print(f"  Classical (HOG+SVM):        {acc:.4f}")
print(f"  EfficientNet-B0 (frozen):   0.8646")
print(f"  DL advantage on holdout:    {0.8646 - acc:+.4f}")
print(f"\n  For reference on per-image val:")
print(f"  Classical:  0.5422")
print(f"  EfficientNet: 0.9856")
print(f"  DL advantage on per-image:  +0.4434")

Path("reports").mkdir(exist_ok=True)
with open("reports/source_holdout_classical.txt", "w") as f:
    f.write("Classical HOG+SVM, source-holdout evaluation\n")
    f.write(f"Holdout sources: {sorted(HOLDOUT_SOURCES)}\n")
    f.write(f"Train: {len(train_idx)}, Holdout: {len(holdout_idx)}\n\n")
    f.write(classification_report(y_ho, y_pred, target_names=CLASSES, digits=4))
    f.write(f"\nConfusion matrix (rows=true, cols=pred):\n{cm}\n")
    f.write(f"Source-holdout accuracy = {acc:.4f}\n")
    f.write(f"EfficientNet-B0 source-holdout = 0.8646\n")
    f.write(f"DL advantage = {0.8646 - acc:+.4f}\n")
print("\nSaved: reports/source_holdout_classical.txt")
