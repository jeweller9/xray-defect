"""Classical baseline: CLAHE + HOG + LinearSVC for RIAWELC classification."""
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SPLIT_JSON = "data/splits/riawelc_splits.json"
CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE = 128


def load_split(split):
    with open(SPLIT_JSON) as f:
        return json.load(f)[split]


def extract_features(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    return hog(img, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), visualize=False)


def extract_all(items, tag):
    print(f"Extracting features for {tag} ({len(items)} images)...", flush=True)
    t0 = time.time()
    X = np.stack([extract_features(it["path"]) for it in items])
    y = np.array([CLS_TO_IDX[it["class"]] for it in items])
    print(f"  -> shape {X.shape} in {time.time() - t0:.1f}s", flush=True)
    return X, y


def main():
    X_tr, y_tr = extract_all(load_split("train"), "train")
    X_va, y_va = extract_all(load_split("val"), "val")

    print("Standardizing features...", flush=True)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_va = scaler.transform(X_va)

    print("Training LinearSVC (C=0.1, class_weight='balanced')...", flush=True)
    t0 = time.time()
    clf = LinearSVC(C=0.1, max_iter=2000, class_weight="balanced")
    clf.fit(X_tr, y_tr)
    print(f"  trained in {time.time() - t0:.1f}s", flush=True)

    print("\nEvaluating on val...", flush=True)
    y_pred = clf.predict(X_va)
    report = classification_report(y_va, y_pred, target_names=CLASSES, digits=4)
    print(report)

    cm = confusion_matrix(y_va, y_pred)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)
    print(f"Classes order: {CLASSES}")

    correct = (y_pred == y_va).astype(int)
    rng = np.random.default_rng(42)
    accs = []
    n = len(correct)
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        accs.append(correct[idx].mean())
    accs = np.array(accs)
    ci_lo, ci_hi = np.percentile(accs, [2.5, 97.5])
    print(f"\nAccuracy = {correct.mean():.4f} [95% CI: {ci_lo:.4f}, {ci_hi:.4f}]")

    Path("reports").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    with open("reports/classical_baseline_val.txt", "w") as f:
        f.write("Classical baseline: CLAHE + HOG + LinearSVC\n")
        f.write(f"Image size: {IMG_SIZE}x{IMG_SIZE}, feature dim: {X_tr.shape[1]}\n")
        f.write(f"Train: {len(X_tr)}, Val: {len(X_va)}\n\n")
        f.write(report)
        f.write(f"\nConfusion matrix (rows=true, cols=pred):\n{cm}\n")
        f.write(f"\nClasses order: {CLASSES}\n")
        f.write(f"Accuracy = {correct.mean():.4f} [95% CI: {ci_lo:.4f}, {ci_hi:.4f}]\n")

    joblib.dump({"scaler": scaler, "clf": clf, "classes": CLASSES},
                "models/classical_hog_svm.joblib")
    print("\nSaved: reports/classical_baseline_val.txt, models/classical_hog_svm.joblib")


if __name__ == "__main__":
    main()
