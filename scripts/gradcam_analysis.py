"""M2.4 - Grad-CAM analysis on misclassified D4->D1 cases (and controls).

Pipeline:
    1. Load B' (EfficientNet-B0, unfreeze 2, BN fix).
    2. Run inference on source-holdout.
    3. Save all misclassifications to CSV.
    4. Source distribution of D4->D1 errors (is it one source?).
    5. Pick stratified sample: 12 D4->D1 errors + 6 correct D4 controls.
    6. Grad-CAM per sample (manual hooks, no grad-cam package).
    7. Attention stats (center of mass, center mass fraction) for correct vs incorrect.
    8. Save montage PNG + stats JSON.

Runs inference on MPS; Grad-CAM on CPU (40 images, ~30s).

Outputs:
    reports/misclassified_B_prime.csv
    reports/gradcam_d4_to_d1.png
    reports/gradcam_stats.json
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.eval import (
    CLASSES,
    CLS_TO_IDX,
    HOLDOUT_SOURCES,
    load_items,
    source_holdout_indices,
    source_prefix,
)
from src.models import build_efficientnet_b0, get_device, set_train_mode


CKPT = "models/efficientnet_b0_B_prime.pt"
MODEL_CFG = {"unfreeze_last_blocks": 2, "num_classes": 4}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

OUT_DIR = Path("reports")
OUT_DIR.mkdir(exist_ok=True)


class ImageOnly(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        img = Image.open(it["path"]).convert("RGB")
        return self.transform(img), idx


def make_eval_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


# --------------------------- Grad-CAM (manual, no package) ---------------------------


class GradCAM:
    """Grad-CAM using retain_grad + backward (works with partially frozen models)."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self._hook = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, input, output):
        # Keep the graph connected for backward; retain_grad is required
        # for intermediate tensors when model is partially frozen.
        self.activations = output
        self.activations.retain_grad()

    def compute(self, x, target_class):
        """x: [1, 3, H, W] on CPU. Returns CAM [H, W] normalized to [0, 1]."""
        self.model.zero_grad(set_to_none=True)
        self.activations = None

        logits = self.model(x)
        score = logits[0, target_class]
        score.backward(retain_graph=False)

        activation = self.activations[0]  # [C, h, w]
        grads = self.activations.grad[0]  # [C, h, w]

        weights = grads.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]
        cam = (weights * activation).sum(dim=0)  # [h, w]
        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam

    def remove_hook(self):
        self._hook.remove()


def upscale_cam(cam, target_size=224):
    return cv2.resize(cam, (target_size, target_size), interpolation=cv2.INTER_CUBIC)


def overlay_cam(gray_img, cam, alpha=0.4):
    """gray_img: HxW uint8. cam: HxW float [0,1]. Returns RGB uint8 overlay."""
    colored = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    gray_rgb = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
    return (alpha * colored + (1 - alpha) * gray_rgb).astype(np.uint8)


def attention_stats(cam):
    """Center of mass + fraction of attention in central 60% region."""
    h, w = cam.shape
    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    total = cam.sum() + 1e-8
    cy = (cam * y).sum() / total / h
    cx = (cam * x).sum() / total / w
    y0, y1 = int(h * 0.2), int(h * 0.8)
    x0, x1 = int(w * 0.2), int(w * 0.8)
    center_mass = cam[y0:y1, x0:x1].sum() / total
    return {
        "center_y": float(cy),
        "center_x": float(cx),
        "center_mass": float(center_mass),
    }


# --------------------------- Inference ---------------------------


@torch.no_grad()
def run_holdout_inference(model, holdout_items, device, transform):
    ds = ImageOnly(holdout_items, transform)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    model.eval()
    preds_all = []
    for x, _ in dl:
        x = x.to(device)
        logits = model(x)
        preds_all.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds_all)


# --------------------------- Main ---------------------------


def main():
    print("[1/6] Loading model + data...")
    device = get_device()
    model = build_efficientnet_b0(**MODEL_CFG).to(device)
    state = torch.load(CKPT, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"  loaded {CKPT} on {device}")

    items = load_items("data/splits/riawelc_splits.json", ("train", "val"))
    _, ho_idx = source_holdout_indices(items)
    holdout_items = [items[i] for i in ho_idx]
    print(f"  holdout: {len(holdout_items)}")

    transform = make_eval_transform()

    print("\n[2/6] Running inference on holdout...")
    preds = run_holdout_inference(model, holdout_items, device, transform)
    y_true = np.array([CLS_TO_IDX[it["class"]] for it in holdout_items])

    # ---- Misclassification table ----
    print("\n[3/6] Saving misclassifications...")
    rows = []
    for i, (yt, yp) in enumerate(zip(y_true, preds)):
        if yt != yp:
            it = holdout_items[i]
            rows.append(
                {
                    "path": it["path"],
                    "source": source_prefix(it["path"]),
                    "true_class": CLASSES[yt],
                    "pred_class": CLASSES[yp],
                }
            )

    import csv

    with open(OUT_DIR / "misclassified_B_prime.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["path", "source", "true_class", "pred_class"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"  saved {len(rows)} errors to {OUT_DIR / 'misclassified_B_prime.csv'}")

    # ---- D4->D1 source distribution ----
    print("\n[4/6] Source distribution of D4->D1 errors:")
    d4_to_d1 = [
        r
        for r in rows
        if r["true_class"] == "Difetto4" and r["pred_class"] == "Difetto1"
    ]
    from collections import Counter

    src_counts = Counter(r["source"] for r in d4_to_d1)
    total_d4_to_d1 = len(d4_to_d1)
    for src, n in src_counts.most_common():
        pct = 100 * n / total_d4_to_d1 if total_d4_to_d1 else 0
        print(f"  {src:12s} {n:4d} ({pct:5.1f}%)")
    print(f"  TOTAL D4->D1: {total_d4_to_d1}")

    # How many D4 total per source in holdout?
    d4_holdout_by_src = Counter(
        source_prefix(it["path"])
        for it, yt in zip(holdout_items, y_true)
        if CLASSES[yt] == "Difetto4"
    )
    print("\n  D4 holdout composition (for reference):")
    for src, n in d4_holdout_by_src.most_common():
        print(f"  {src:12s} {n:4d}")

    # ---- Pick samples ----
    print("\n[5/6] Picking Grad-CAM samples...")
    # Take up to 12 D4->D1 errors (random sample, seed-controlled).
    # If they all come from one source, we accept that and sample from it.
    rng_sel = np.random.default_rng(0)
    if len(d4_to_d1) <= 12:
        chosen_errors = list(d4_to_d1)
    else:
        idxs = rng_sel.choice(len(d4_to_d1), 12, replace=False)
        chosen_errors = [d4_to_d1[i] for i in idxs]

    # 6 correct D4 controls
    correct_d4 = [
        holdout_items[i]
        for i in range(len(holdout_items))
        if CLASSES[y_true[i]] == "Difetto4" and preds[i] == CLS_TO_IDX["Difetto4"]
    ]
    rng = np.random.default_rng(42)
    chosen_controls = [
        correct_d4[j] for j in rng.choice(len(correct_d4), 6, replace=False)
    ]

    print(f"  errors selected: {len(chosen_errors)}, controls: {len(chosen_controls)}")

    # ---- Grad-CAM (on CPU, MPS backward can be flaky) ----
    print("\n[6/6] Computing Grad-CAM on CPU...")
    model_cpu = model.to("cpu")
    model_cpu.train(False)
    target_layer = model_cpu.features[-1]
    cam_engine = GradCAM(model_cpu, target_layer)

    stats = {"d4_to_d1_errors": [], "correct_d4": []}
    panels = []

    def render_one(item, true_cls, pred_cls, is_error):
        raw = Image.open(item["path"]).convert("L").resize((224, 224))
        gray = np.array(raw)
        x = transform(Image.open(item["path"]).convert("RGB")).unsqueeze(0)
        x.requires_grad_(True)
        cam_small = cam_engine.compute(x, target_class=CLS_TO_IDX[pred_cls])
        cam = upscale_cam(cam_small, 224)
        overlay = overlay_cam(gray, cam)
        s = attention_stats(cam)
        s["true"] = true_cls
        s["pred"] = pred_cls
        s["source"] = source_prefix(item["path"])
        (stats["d4_to_d1_errors"] if is_error else stats["correct_d4"]).append(s)
        return gray, cam, overlay, true_cls, pred_cls, source_prefix(item["path"])

    for r in chosen_errors:
        item = {"path": r["path"]}
        panels.append(render_one(item, r["true_class"], r["pred_class"], is_error=True))
    for it in chosen_controls:
        panels.append(render_one(it, "Difetto4", "Difetto4", is_error=False))

    # ---- Build montage ----
    # Layout: 6 rows x 6 cols. Each sample uses 3 columns (orig, cam, overlay).
    # So 3 rows x 2 samples per row = 6 samples... but we have 18.
    # Alternative: 6 rows, each row = one sample with 3 panels + text column.
    # Simpler: 9 rows x 2 cols of triplets → too tall.
    # Do: 6 rows x 3 samples per row = 18 samples. Each triplet is 3 columns.
    # Grid: 6 rows * 3 triplets = 18. Columns = 9 (3 panels * 3 samples).
    rows_n = 6
    cols_n = 3
    tile = 224
    gap = 4
    label_h = 24
    per_row_h = tile + label_h + gap
    per_triplet_w = 3 * tile + 2 * gap
    canvas_w = cols_n * per_triplet_w + (cols_n - 1) * 8
    canvas_h = rows_n * per_row_h
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    def put_text(img, text, org, color=(0, 0, 0)):
        cv2.putText(
            img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA
        )

    for idx, (gray, cam, overlay, tc, pc, src) in enumerate(panels):
        row = idx // cols_n
        col = idx % cols_n
        x_off = col * (per_triplet_w + 8)
        y_off = row * per_row_h

        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        cam_rgb = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cam_rgb = cv2.cvtColor(cam_rgb, cv2.COLOR_BGR2RGB)

        canvas[y_off : y_off + tile, x_off : x_off + tile] = gray_rgb
        canvas[y_off : y_off + tile, x_off + tile + gap : x_off + 2 * tile + gap] = (
            cam_rgb
        )
        canvas[
            y_off : y_off + tile,
            x_off + 2 * tile + 2 * gap : x_off + 3 * tile + 2 * gap,
        ] = overlay

        marker = "ERR" if tc != pc else "OK "
        color = (200, 0, 0) if tc != pc else (0, 120, 0)
        label = f"{marker} {tc}->{pc} ({src})"
        put_text(canvas, label, (x_off + 2, y_off + tile + 16), color=color)

    cv2.imwrite(
        str(OUT_DIR / "gradcam_d4_to_d1.png"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    )
    print(f"  saved {OUT_DIR / 'gradcam_d4_to_d1.png'}")

    # ---- Attention stats comparison ----
    def summarize(group):
        if not group:
            return {}
        cm = np.array([s["center_mass"] for s in group])
        cy = np.array([s["center_y"] for s in group])
        cx = np.array([s["center_x"] for s in group])
        return {
            "n": len(group),
            "center_mass_mean": float(cm.mean()),
            "center_mass_std": float(cm.std()),
            "center_y_mean": float(cy.mean()),
            "center_y_std": float(cy.std()),
            "center_x_mean": float(cx.mean()),
            "center_x_std": float(cx.std()),
        }

    summary = {
        "errors_d4_to_d1": summarize(stats["d4_to_d1_errors"]),
        "correct_d4": summarize(stats["correct_d4"]),
        "raw": stats,
    }

    with open(OUT_DIR / "gradcam_stats.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Attention stats ===")
    print(
        f"  D4->D1 errors (n={len(stats['d4_to_d1_errors'])}): "
        f"center_mass={summary['errors_d4_to_d1']['center_mass_mean']:.3f} "
        f"± {summary['errors_d4_to_d1']['center_mass_std']:.3f}"
    )
    print(
        f"  Correct D4    (n={len(stats['correct_d4'])}): "
        f"center_mass={summary['correct_d4']['center_mass_mean']:.3f} "
        f"± {summary['correct_d4']['center_mass_std']:.3f}"
    )

    cam_engine.remove_hook()
    print("\nDone.")


if __name__ == "__main__":
    main()
