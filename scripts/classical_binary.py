"""Sanity check: binary (defect vs no-defect) with same HOG+LinearSVC pipeline."""
import json, time
from pathlib import Path
import cv2
import numpy as np
import joblib
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

SPLIT_JSON = "data/splits/riawelc_splits.json"
IMG_SIZE = 128


def load_split(split):
    with open(SPLIT_JSON) as f:
        return json.load(f)[split]


def feats(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return hog(img, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), visualize=False)


def extract(items, tag):
    print(f"Extracting {tag} ({len(items)})...", flush=True)
    t0 = time.time()
    X = np.stack([feats(it["path"]) for it in items])
    y = np.array([0 if it["class"] == "NoDifetto" else 1 for it in items])
    print(f"  {X.shape} in {time.time()-t0:.1f}s", flush=True)
    return X, y


X_tr, y_tr = extract(load_split("train"), "train")
X_va, y_va = extract(load_split("val"), "val")

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_va = scaler.transform(X_va)

clf = LinearSVC(C=0.1, max_iter=2000, class_weight="balanced")
clf.fit(X_tr, y_tr)

y_pred = clf.predict(X_va)
print("\nBinary classification report (0=NoDefect, 1=Defect):")
print(classification_report(y_va, y_pred, target_names=["NoDefect", "Defect"], digits=4))
print("Confusion matrix (rows=true, cols=pred):")
print(confusion_matrix(y_va, y_pred))

acc = (y_pred == y_va).mean()
print(f"\nBinary accuracy = {acc:.4f}")

Path("reports").mkdir(exist_ok=True)
with open("reports/classical_binary_val.txt", "w") as f:
    f.write("Binary sanity check: CLAHE + HOG + LinearSVC\n")
    f.write("Target: 0=NoDefect, 1=Defect (any type)\n\n")
    f.write(classification_report(y_va, y_pred, target_names=["NoDefect", "Defect"], digits=4))
    f.write(f"\nConfusion matrix:\n{confusion_matrix(y_va, y_pred)}\n")
    f.write(f"\nBinary accuracy = {acc:.4f}\n")
