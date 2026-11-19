"""M2 - Model strength visualizations based on REAL grouped-split results."""
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
    "axes.titlesize": 12, "axes.labelsize": 10, "axes.grid": True,
    "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
})
sns.set_palette("colorblind")

CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
SHORT_CLASSES = ["ND", "D1", "D2", "D4"]

MODELS = [
    ("Random\n(4-class)", 0.2500, None),
    ("Classical\nHOG+SVM", 0.4181, None),
    ("Old Protocol\n(Leaky)", 0.9225, None), # Оставляем для истории
    ("Grouped Test\n(Honest)", 0.8534, (0.7121, 0.9222)),
]

def fig1_accuracy_progression():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    names = [m[0] for m in MODELS]
    accs = np.array([m[1] for m in MODELS])
    
    colors = ["#d9d9d9", "#bdbdbd", "#fdae6b", "#3182bd"]
    ax.bar(range(len(names)), accs, color=colors, edgecolor="black", linewidth=0.8, zorder=3)

    for i, (acc, ci) in enumerate([(m[1], m[2]) for m in MODELS]):
        if ci:
            ax.errorbar(i, acc, yerr=[[acc - ci[0]], [ci[1] - acc]], fmt="none", ecolor="black", capsize=5, capthick=1.5, zorder=4)
        ax.text(i, acc + 0.02, f"{acc:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.axhline(0.25, color="red", linestyle="--", alpha=0.5, linewidth=1, label="Random baseline")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title("Model Progression: From Leaky Splits to Honest Grouped Evaluation", fontweight="bold")
    ax.legend(loc="upper left")
    
    fig.tight_layout()
    fig.savefig(OUT / "fig1_accuracy_progression.png", bbox_inches="tight")
    plt.close(fig)

def fig6_error_anatomy():
    csv_path = Path("reports/misclassified_B_prime.csv")
    if not csv_path.exists():
        print("WARNING: misclassified_B_prime.csv not found, skipping fig6")
        return
        
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        errors = list(reader)
        
    pair_counts = Counter(f"{e['true_class']}→{e['pred_class']}" for e in errors)
    top_pairs = pair_counts.most_common(6)
    other_count = sum(pair_counts.values()) - sum(c for _, c in top_pairs)
    
    labels = [p[0] for p in top_pairs] + ["Other"]
    values = [p[1] for p in top_pairs] + [other_count]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], edgecolor="black")
    
    for b, v in zip(bars, values[::-1], strict=False):
        ax.text(v + 2, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=10, fontweight="bold")
        
    ax.set_xlabel("Number of errors")
    ax.set_title(f"Error Anatomy (Total: {len(errors)})", fontweight="bold")
    ax.set_xlim(0, max(values) * 1.15)
    
    fig.tight_layout()
    fig.savefig(OUT / "fig6_error_anatomy.png", bbox_inches="tight")
    plt.close(fig)

def fig7_task_difficulty():
    fig, ax = plt.subplots(figsize=(8, 5))
    tasks = ["4-class", "Binary\n(defect vs no)"]
    classical = [0.4181, 0.8526]
    dl = [0.8534, None]
    
    x = np.arange(len(tasks))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, classical, width, label="Classical HOG+SVM", color="#bdbdbd", edgecolor="black")
    bars2 = ax.bar([x[0] + width/2], [dl[0]], width, label="EfficientNet-B0 (Grouped)", color="#08519c", edgecolor="black")
    
    for b, v in zip(bars1, classical, strict=False):
        ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
    for b, v in zip(bars2, [dl[0]], strict=False):
        ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Task Difficulty Analysis", fontweight="bold")
    ax.legend(loc="upper right")
    
    fig.tight_layout()
    fig.savefig(OUT / "fig7_task_difficulty.png", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    print("Generating updated figures...")
    fig1_accuracy_progression()
    fig6_error_anatomy()
    fig7_task_difficulty()
    print("Done.")
