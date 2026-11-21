"""Canonical evaluation module."""
from __future__ import annotations

import json
import re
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


def group_id(path: str | Path) -> str:
    """Extract radiogram group ID (e.g., 'RRT-20R_Img1')."""
    name = Path(path).name
    match = re.match(r"([A-Za-z0-9]+_[Ii]mg\d+)", name)
    if match:
        return match.group(1)
    parts = name.split("_")
    if len(parts) >= 2 and "Img" in parts[1]:
        return f"{parts[0]}_{parts[1]}"
    return name.split("_")[0]


def radiogram_id(path: str | Path) -> str:
    """Extract radiogram ID including series (e.g., 'RRT-20R_Img1_A80_S9').
    
    Used for GROUPED BOOTSTRAP (D7): windows within the same radiogram overlap,
    so they must be resampled together. Different series of the same Img are
    treated as independent.
    """
    name = Path(path).stem
    match = re.match(r"([A-Za-z0-9]+_[Ii]mg\d+_A\d+_S\d+)", name)
    if match:
        return match.group(1)
    # Fallback to group_id if series not present
    return group_id(path)


def source_prefix(path: str | Path) -> str:
    """Extract source (e.g., 'RRT-20R')."""
    return Path(path).name.split("_")[0]


def load_items(split_json: str, splits: tuple[str, ...] = ("train", "val")) -> list[dict]:
    with open(split_json) as f:
        data = json.load(f)
    items = []
    for s in splits:
        if s in data:
            items.extend(data[s])
    return items


def bootstrap_ci(y_true, y_pred, groups: list[str], metric_fn=None, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """Grouped bootstrap CI. Resamples at the radiogram level."""
    if metric_fn is None:
        metric_fn = accuracy_score
    
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    
    rng = np.random.default_rng(seed)
    point = metric_fn(y_true, y_pred)
    vals = []
    
    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, n_groups, replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in sampled_groups])
        vals.append(metric_fn(y_true[idx], y_pred[idx]))
        
    vals = np.asarray(vals)
    return point, float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def evaluate(y_true, y_pred, groups: list[str] = None, title: str = "", include_ci: bool = True) -> dict:
    """Full classification report as dict + printed summary."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(CLASSES)))

    # Если группы не переданы, создаем фиктивные (каждый снимок - своя группа)
    if groups is None:
        groups = [str(i) for i in range(len(y_true))]

    if include_ci:
        acc, acc_lo, acc_hi = bootstrap_ci(y_true, y_pred, groups=groups)
    else:
        acc, acc_lo, acc_hi = accuracy_score(y_true, y_pred), float("nan"), float("nan")

    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    macro_f1 = float(f1.mean())

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_txt = classification_report(
        y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0)

    print(f"\n=== {title or 'Evaluation'} ===")
    print(f"Accuracy = {acc:.4f}" + (f" [95% CI: {acc_lo:.4f}, {acc_hi:.4f}]" if include_ci else ""))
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
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(f"# {result['title']}\n\n")
        f.write(f"Samples: {result['n']}\n")
        ci = result.get("accuracy_ci")
        if ci:
            f.write(f"Accuracy: {result['accuracy']:.4f} [95% CI: {ci[0]:.4f}, {ci[1]:.4f}]\n")
        else:
            f.write(f"Accuracy: {result['accuracy']:.4f}\n")
        f.write(f"Macro F1: {result['macro_f1']:.4f}\n\n")
        f.write(result["classification_report"])
        f.write("\nConfusion matrix (rows=true, cols=pred):\n")
        for row in result["confusion_matrix"]:
            f.write(f"  {row}\n")
        f.write(f"\nClasses order: {result['classes']}\n")
    print(f"Saved: {out_path}")
