"""M2 — Model strength visualizations.

Generates 6 figures in reports/figures/:
    fig1_accuracy_progression.png  - all models, acc + CI, log story
    fig2_training_curves.png       - A' and B' train/holdout curves
    fig3_confusion_matrices.png    - side-by-side A' and B' CMs (heatmaps)
    fig4_per_class_f1.png          - per-class F1: A' vs B' vs LP
    fig5_gradcam_attention.png     - D4->D1 errors center_mass distribution
    fig6_error_anatomy.png         - 2-panel: split of errors + source composition

Reads:
    reports/finetune_history_A_prime.csv
    reports/finetune_history_B_prime.csv
    reports/gradcam_split_stats.json
    (hardcoded LP/A'/B' confusion matrices + per-class F1s from previous runs)

Run:
    python -m scripts.make_figures
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)

# ----- Style -----
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
sns.set_palette("colorblind")

CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
SHORT_CLASSES = ["ND", "D1", "D2", "D4"]

# ----- Hardcoded results (from previous runs) -----
# Order matters: chronological story
MODELS = [
    ("Random\n(4-class)", 0.2500, None, None),
    ("Classical\nHOG+SVM", 0.4181, None, None),
    ("Frozen LP\n(ImageNet)", 0.8646, 0.8580, 0.8712),
    ("A' fine-tune\n(frozen BB)", 0.8861, 0.8775, 0.8942),
    ("B' fine-tune\n(unfreeze-2)", 0.9225, 0.9152, 0.9294),
]

# Per-class F1 (from M1 LP, M2.2 A', M2.2 B')
PER_CLASS_F1 = {
    "Frozen LP": [0.853, 0.924, 0.852, 0.764],  # Corrected: honest source-holdout
    "A'": [0.898, 0.921, 0.937, 0.754],
    "B'": [0.986, 0.914, 0.951, 0.801],
}

# Confusion matrices (rows=true, cols=pred, order ND/D1/D2/D4)
CM_A_PRIME = np.array(
    [
        [1381, 0, 10, 253],
        [37, 1886, 31, 69],
        [13, 31, 887, 31],
        [0, 157, 3, 788],
    ]
)
CM_B_PRIME = np.array(
    [
        [1601, 0, 2, 41],
        [4, 1889, 44, 86],
        [0, 14, 916, 32],
        [0, 206, 3, 739],
    ]
)

# Binary vs 4-class gap (classical)
BINARY_CLASSICAL = 0.8526
CLASSICAL_4CLS = 0.4181


# ============================================================
# FIG 1: Accuracy progression
# ============================================================
def fig1_accuracy_progression():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    names = [m[0] for m in MODELS]
    accs = np.array([m[1] for m in MODELS])
    lows = np.array([m[1] - (m[2] if m[2] else 0) for m in MODELS])
    highs = np.array([m[1] + (m[3] if m[3] else 0) for m in MODELS])

    colors = ["#d9d9d9", "#bdbdbd", "#6baed6", "#3182bd", "#08519c"]
    bars = ax.bar(range(len(names)), accs, color=colors, edgecolor="black", linewidth=0.8, zorder=3)

    # Error bars only for models with CI
    for i, (lo, hi, has_ci) in enumerate(zip(lows, highs, [m[2] for m in MODELS], strict=False)):
        if has_ci:
            ax.errorbar(
                i,
                accs[i],
                yerr=[[accs[i] - lo], [hi - accs[i]]],
                fmt="none",
                ecolor="black",
                capsize=5,
                capthick=1.5,
                zorder=4,
            )

    # Value labels
    for i, (acc, has_ci) in enumerate(zip(accs, [m[2] for m in MODELS], strict=False)):
        lbl = f"{acc:.3f}" + ("\n±CI" if has_ci else "")
        ax.text(i, acc + 0.02, lbl, ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Reference line: random
    ax.axhline(
        0.25,
        color="red",
        linestyle="--",
        alpha=0.5,
        linewidth=1,
        label="Random baseline (0.25)",
        zorder=2,
    )

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Accuracy (source-holdout)")
    ax.set_ylim(0, 1.02)
    ax.set_title(
        "Model strength progression on RIAWELC source-holdout " "(the honest protocol)",
        fontweight="bold",
    )
    ax.legend(loc="upper left", framealpha=0.9)

    # Highlight the winner
    best_idx = int(np.argmax(accs))
    bars[best_idx].set_edgecolor("darkgreen")
    bars[best_idx].set_linewidth(2.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig1_accuracy_progression.png", bbox_inches="tight")
    plt.close(fig)
    print("  saved fig1_accuracy_progression.png")


# ============================================================
# FIG 2: Training curves
# ============================================================
def _load_history(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "epoch": int(r["epoch"]),
                    "train_loss": float(r["train_loss"]),
                    "train_acc": float(r["train_acc"]),
                    "holdout_acc": float(r["holdout_acc"]),
                }
            )
    return rows


def fig2_training_curves():
    hist_a = _load_history("reports/finetune_history_A_prime.csv")
    hist_b = _load_history("reports/finetune_history_B_prime.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    for ax, hist, name, best_epoch in [
        (axes[0], hist_a, "A' (frozen backbone, head only)", 2),
        (axes[1], hist_b, "B' (unfreeze last 2 blocks)", 3),
    ]:
        eps = [h["epoch"] for h in hist]
        tr = [h["train_acc"] for h in hist]
        ho = [h["holdout_acc"] for h in hist]

        ax.plot(eps, tr, marker="o", label="Train accuracy", linewidth=2)
        ax.plot(eps, ho, marker="s", label="Holdout accuracy", linewidth=2)
        ax.axhline(
            0.8646, color="gray", linestyle=":", label="Frozen LP baseline (0.8646)", linewidth=1
        )
        ax.axvline(
            best_epoch, color="green", linestyle="--", alpha=0.6, label=f"Best epoch ({best_epoch})"
        )

        # Annotate final gap
        final_tr = tr[-1]
        final_ho = ho[-1]
        gap = final_tr - final_ho
        ax.text(
            0.02,
            0.05,
            f"Final gap: {gap:+.3f}",
            transform=ax.transAxes,
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7),
        )

        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylim(0.6, 1.0)
        ax.legend(fontsize=8, loc="lower right")

    axes[0].set_ylabel("Accuracy")
    fig.suptitle("Training dynamics: A' vs B' (both with BN-leak fix)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_training_curves.png", bbox_inches="tight")
    plt.close(fig)
    print("  saved fig2_training_curves.png")


# ============================================================
# FIG 3: Confusion matrices side by side
# ============================================================
def fig3_confusion_matrices():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, cm, title, _ in [
        (axes[0], CM_A_PRIME, f"A' - accuracy {0.8861:.3f}", 0.8861),
        (axes[1], CM_B_PRIME, f"B' - accuracy {0.9225:.3f}", 0.9225),
    ]:
        # Normalize by row for interpretation (recall)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        sns.heatmap(
            cm_norm,
            annot=cm,
            fmt="d",
            cmap="Blues",
            xticklabels=SHORT_CLASSES,
            yticklabels=SHORT_CLASSES,
            ax=ax,
            cbar_kws={"label": "Row-normalized fraction"},
            vmin=0,
            vmax=1,
        )
        ax.set_title(title + "  (rows=true, cols=pred)", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.grid(False)

        # Highlight D4 row (weakest)
        for i in range(4):
            for j in range(4):
                if i == 3 and cm_norm[i, j] > 0.15 and i != j:
                    ax.text(
                        j + 0.5,
                        i + 0.5,
                        "!",
                        color="darkred",
                        fontsize=20,
                        ha="center",
                        va="center",
                        fontweight="bold",
                    )

    fig.suptitle(
        "Error structure: what does B' fix over A'? "
        "ND->D4 FP drops 253->41; remaining D4->D1 gap persists",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig3_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)
    print("  saved fig3_confusion_matrices.png")


# ============================================================
# FIG 4: Per-class F1
# ============================================================
def fig4_per_class_f1():
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(CLASSES))
    width = 0.26
    model_names = ["Frozen LP", "A'", "B'"]
    colors = ["#6baed6", "#3182bd", "#08519c"]

    for i, (mname, color) in enumerate(zip(model_names, colors, strict=False)):
        f1s = PER_CLASS_F1[mname]
        offset = (i - 1) * width
        bars = ax.bar(
            x + offset, f1s, width, label=mname, color=color, edgecolor="black", linewidth=0.5
        )
        for b, v in zip(bars, f1s, strict=False):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.005,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("F1 score")
    ax.set_ylim(0.7, 1.02)
    ax.set_title(
        "Per-class F1 across models — B' lifts D4 from 0.764 to 0.801 (+3.7pp) "
        "and ND from 0.853 to 0.986",
        fontweight="bold",
    )
    ax.legend(loc="lower left", framealpha=0.9)
    ax.axhline(0.90, color="red", linestyle=":", alpha=0.5)
    ax.text(
        len(CLASSES) - 0.5, 0.902, "F1 = 0.90", color="red", fontsize=8, ha="right", va="bottom"
    )

    fig.tight_layout()
    fig.savefig(OUT / "fig4_per_class_f1.png", bbox_inches="tight")
    plt.close(fig)
    print("  saved fig4_per_class_f1.png")


# ============================================================
# FIG 5: Grad-CAM attention distribution
# ============================================================
def fig5_gradcam_attention():
    with open("reports/gradcam_split_stats.json") as f:
        stats = json.load(f)

    fig, ax = plt.subplots(figsize=(10, 5))
    threshold = stats["threshold"]

    n_edge = stats["edge_focus"]["n"]
    n_center = stats["center_focus"]["n"]
    mu_e = stats["edge_focus"]["center_mass_mean"]
    mu_c = stats["center_focus"]["center_mass_mean"]

    # Use actual raw values
    raw = stats.get("raw_center_masses", [])
    edge = [v for v in raw if v < threshold]
    center = [v for v in raw if v >= threshold]

    bins = np.linspace(0, 1, 26)
    ax.hist(
        edge,
        bins=bins,
        alpha=0.75,
        color="#d62728",
        label=f"Edge-focus  (n={n_edge}, μ={mu_e:.2f})",
        edgecolor="black",
        linewidth=0.5,
    )
    ax.hist(
        center,
        bins=bins,
        alpha=0.75,
        color="#2ca02c",
        label=f"Center-focus  (n={n_center}, μ={mu_c:.2f})",
        edgecolor="black",
        linewidth=0.5,
    )

    ax.axvline(
        threshold, color="black", linestyle="--", linewidth=2, label=f"Threshold = {threshold}"
    )
    ax.axvline(
        0.513, color="blue", linestyle=":", linewidth=1.5, label="Correct D4 baseline (0.51)"
    )
    ax.axvline(
        0.25, color="gray", linestyle=":", linewidth=1, label="Random-attention reference (0.25)"
    )

    ax.set_xlabel("center_mass  (fraction of CAM attention in central 60% of image)")
    ax.set_ylabel("Number of errors")
    ax.set_title(
        f"Grad-CAM attention split on all {n_edge+n_center} D4→D1 errors: "
        f"{100*n_center/(n_edge+n_center):.0f}% look at the defect, "
        f"{100*n_edge/(n_edge+n_center):.0f}% shortcut to edges",
        fontweight="bold",
    )
    ax.legend(loc="upper center", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(OUT / "fig5_gradcam_attention.png", bbox_inches="tight")
    plt.close(fig)
    print("  saved fig5_gradcam_attention.png")


# ============================================================
# FIG 6: Error anatomy - 2 panels
# ============================================================
def fig6_error_anatomy():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel A: D4->D1 split
    with open("reports/gradcam_split_stats.json") as f:
        stats = json.load(f)
    n_edge = stats["edge_focus"]["n"]
    n_center = stats["center_focus"]["n"]
    total = n_edge + n_center

    ax = axes[0]
    wedges, texts, autotexts = ax.pie(
        [n_center, n_edge],
        labels=[f"Center-focus\n(morphology, n={n_center})", f"Edge-focus\n(artifact, n={n_edge})"],
        colors=["#2ca02c", "#d62728"],
        autopct=lambda p: f"{p:.1f}%",
        startangle=90,
        wedgeprops=dict(edgecolor="black", linewidth=1.5),
        textprops={"fontsize": 10},
    )
    for at in autotexts:
        at.set_fontsize(12)
        at.set_fontweight("bold")
        at.set_color("white")
    ax.set_title(f"D4→D1 errors on unseen RRT-20R\n(n={total})", fontweight="bold")
    ax.grid(False)

    # Panel B: All misclassifications breakdown by type
    ax = axes[1]
    # From misclassified_B_prime.csv: total 432 errors
    # Breakdown by (true, pred):
    breakdown = {
        "D4→D1\n(morphology)": 150,
        "D4→D1\n(artifact)": 56,
        "D1→D4": 86,
        "D2→D1": 44,
        "D1→D2": 44,
        "ND→D4": 41,
        "Other": 11,
    }
    colors_map = ["#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]

    names = list(breakdown.keys())
    vals = list(breakdown.values())
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, vals, color=colors_map, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, vals, strict=False):
        ax.text(
            v + 2,
            b.get_y() + b.get_height() / 2,
            str(v),
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of errors")
    ax.set_title(
        "All 432 misclassifications in B'\n(holdout n=5577, " "error rate = 7.75%)",
        fontweight="bold",
    )
    ax.set_xlim(0, max(vals) * 1.15)

    fig.suptitle(
        "Where do B' errors come from? "
        "D4→D1 dominates, split roughly 73% morphology / 27% artifact",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig6_error_anatomy.png", bbox_inches="tight")
    plt.close(fig)
    print("  saved fig6_error_anatomy.png")


# ============================================================
# FIG 7: Binary vs 4-class gap (classical vs DL)
# ============================================================
def fig7_task_difficulty():
    fig, ax = plt.subplots(figsize=(8, 5))

    tasks = ["4-class", "Binary\n(defect vs no)"]
    classical = [0.4181, BINARY_CLASSICAL]
    dl = [0.9225, None]  # we didn't compute DL binary, but we can note it

    x = np.arange(len(tasks))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        classical,
        width,
        label="Classical HOG+SVM",
        color="#bdbdbd",
        edgecolor="black",
    )
    # Only bar for 4-class DL (binary not measured)
    bars2 = ax.bar(
        [x[0] + width / 2],
        [dl[0]],
        width,
        label="EfficientNet-B0 B'",
        color="#08519c",
        edgecolor="black",
    )

    for b, v in zip(bars1, classical, strict=False):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.02,
            f"{v:.3f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    for b, v in zip(bars2, [dl[0]], strict=False):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.02,
            f"{v:.3f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    # Annotation for the gap
    ax.annotate(
        "+31pp gap\n→ fine-grained\ntask is the\nhard part",
        xy=(0, 0.67),
        xytext=(0.5, 0.75),
        arrowprops=dict(arrowstyle="->", color="red", lw=2),
        fontsize=9,
        color="red",
        fontweight="bold",
        bbox=dict(boxstyle="round", facecolor="lightyellow"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_ylabel("Accuracy (source-holdout)")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "Task difficulty analysis: classical methods solve "
        "'defect vs no-defect' but fail at fine-grained types;\n"
        "DL closes the gap on 4-class",
        fontweight="bold",
    )
    ax.legend(loc="upper right", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(OUT / "fig7_task_difficulty.png", bbox_inches="tight")
    plt.close(fig)
    print("  saved fig7_task_difficulty.png")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print(f"Generating figures to {OUT}/")
    fig1_accuracy_progression()
    fig2_training_curves()
    fig3_confusion_matrices()
    fig4_per_class_f1()
    fig5_gradcam_attention()
    fig6_error_anatomy()
    fig7_task_difficulty()
    print("\nDone. All figures in reports/figures/")
    for f in sorted(OUT.glob("*.png")):
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name:35s}  {size_kb:6.1f} KB")
