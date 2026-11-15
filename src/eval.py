"""Canonical evaluation module.

Every model evaluation must go through this module so that metric definitions,
splits, and reporting are identical across baselines, fine-tuning, ablations,
and the final write-up.

Exports:
    CLASSES                  - canonical class order
    HOLDOUT_SOURCES          - sources excluded from training for honest eval
    source_prefix(path)      - 'RRT-13R_Img1_...' -> 'RRT-13R'
    source_holdout_indices() - split items into train/holdout by source
    bootstrap_ci()           - bootstrap CI for any metric
    evaluate()               - full report: accuracy, per-class P/R/F1, CM
    save_report()            - write text report to disk
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Chosen to cover all 4 classes; fixed once, never changed mid-project.
HOLDOUT_SOURCES = {"RRT-12R", "RRT-15R", "RRT-20R", "RRT-88R", "RRT-99R"}


def source_prefix(path: str | Path) -> str:
    """'RRT-13R_Img1_A80_S9_[2][20].png' -> 'RRT-13R'."""
    return Path(path).name.split("_")[0]


def source_holdout_indices(items: list[dict],
                           holdout_sources: set[str] | None = None
                           ) -> tuple[list[int], list[int]]:
    """Split items into (train_idx, holdout_idx) by source prefix.

    items: list of {"path": str, "class": str}
    Raises if any split is missing a class - adjust HOLDOUT_SOURCES if needed.
    """
    holdout_sources = holdout_sources or HOLDOUT_SOURCES
    train_idx, holdout_idx = [], []
    for i, it in enumerate(items):
        src = source_prefix(it["path"])
        (holdout_idx if src in holdout_sources else train_idx).append(i)

    for name, idx in [("train", train_idx), ("holdout", holdout_idx)]:
        counts = Counter(items[i]["class"] for i in idx)
        missing = set(CLASSES) - set(counts.keys())
        if missing:
            raise RuntimeError(
                f"{name} split is missing classes: {missing}. "
                f"Current: {dict(counts)}. Adjust HOLDOUT_SOURCES."
            )
        print(f"  {name}: {len(idx)} items, {dict(counts)}")
    return train_idx, holdout_idx


def load_items(split_json: str, splits: tuple[str, ...] = ("train", "val")
               ) -> list[dict]:
    """Concatenate multiple splits from the frozen split JSON."""
    with open(split_json) as f:
        data = json.load(f)
    items = []
    for s in splits:
        items.extend(data[s])
    return items


def bootstrap_ci(y_true, y_pred, metric_fn=None, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """Return (point, lo, hi) for a metric.

    Default metric: accuracy. Pass metric_fn(y_true, y_pred) -> float for others.
    """
    if metric_fn is None:
        metric_fn = accuracy_score
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    point = metric_fn(y_true, y_pred)
    vals = [metric_fn(y_true[idx], y_pred[idx])
            for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    vals = np.asarray(vals)
    return point, float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def evaluate(y_true, y_pred, title: str = "",
             include_ci: bool = True) -> dict:
    """Full classification report as dict + printed summary."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(CLASSES)))

    if include_ci:
        acc, acc_lo, acc_hi = bootstrap_ci(y_true, y_pred)
    else:
        acc, acc_lo, acc_hi = accuracy_score(y_true, y_pred), float("nan"), float("nan")

    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    macro_f1 = float(f1.mean())

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_txt = classification_report(
        y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0)

    print(f"\n=== {title or 'Evaluation'} ===")
    print(f"Accuracy = {acc:.4f}"
          + (f" [95% CI: {acc_lo:.4f}, {acc_hi:.4f}]" if include_ci else ""))
    print(f"Macro F1 = {macro_f1:.4f}")
    print(report_txt)
    print("Confusion matrix (rows=true, cols=pred, order=ND/D1/D2/D4):")
    print(cm)

    return {
        "title": title,
        "n": int(len(y_true)),
        "accuracy": float(acc),
        "accuracy_ci": (acc_lo, acc_hi) if include_ci else None,
        "macro_f1": macro_f1,
        "per_class_f1": {c: float(f1[i]) for i, c in enumerate(CLASSES)},
        "per_class_support": {c: int(sup[i]) for i, c in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(),
        "classes": CLASSES,
        "classification_report": report_txt,
    }


def save_report(result: dict, out_path: str | Path) -> None:
    """Write structured text report to disk."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(f"# {result['title']}\n\n")
        f.write(f"Samples: {result['n']}\n")
        ci = result.get("accuracy_ci")
        if ci:
            f.write(f"Accuracy: {result['accuracy']:.4f} "
                    f"[95% CI: {ci[0]:.4f}, {ci[1]:.4f}]\n")
        else:
            f.write(f"Accuracy: {result['accuracy']:.4f}\n")
        f.write(f"Macro F1: {result['macro_f1']:.4f}\n\n")
        f.write(result["classification_report"])
        f.write("\nConfusion matrix (rows=true, cols=pred):\n")
        for row in result["confusion_matrix"]:
            f.write(f"  {row}\n")
        f.write(f"\nClasses order: {result['classes']}\n")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    items = load_items("data/splits/riawelc_splits.json", ("train", "val"))
    print(f"Loaded {len(items)} items (train+val)")
    print("Source-holdout split:")
    tr, ho = source_holdout_indices(items)
    print(f"  train={len(tr)}, holdout={len(ho)}")

    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 4, 1000)
    y_pred = rng.integers(0, 4, 1000)
    res = evaluate(y_true, y_pred, title="Synthetic random (sanity)")
    print(f"\nSanity accuracy (should be ~0.25): {res['accuracy']:.3f}")
