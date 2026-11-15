"""M2.4b - split D4->D1 errors by attention pattern (edge vs center).

Loads previously saved gradcam_stats.json, splits D4->D1 errors by
center_mass threshold (<0.4 = edge-focus, >=0.4 = center-focus), and
recomputes stats + saves a side-by-side montage per group.

Reads reports/gradcam_stats.json and reports/misclassified_B_prime.csv.
Regenerates Grad-CAM only for the two subsets.
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.eval import CLS_TO_IDX
from src.models import build_efficientnet_b0

CKPT = "models/efficientnet_b0_B_prime.pt"
MODEL_CFG = {"unfreeze_last_blocks": 2, "num_classes": 4}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
OUT_DIR = Path("reports")
THRESHOLD = 0.4

transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self._hook = target_layer.register_forward_hook(self._save)

    def _save(self, m, i, o):
        self.activations = o
        o.retain_grad()

    def compute(self, x, target_class):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[0, target_class].backward()
        act = self.activations[0]
        grads = self.activations.grad[0]
        w = grads.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((w * act).sum(dim=0))
        cam = cam.detach().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam

    def remove(self):
        self._hook.remove()


def attention_stats(cam):
    h, w = cam.shape
    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    total = cam.sum() + 1e-8
    y0, y1 = int(h * 0.2), int(h * 0.8)
    x0, x1 = int(w * 0.2), int(w * 0.8)
    return float(cam[y0:y1, x0:x1].sum() / total)


def render_panel(cam_engine, item_path, target_class, transform):
    raw = Image.open(item_path).convert("L").resize((224, 224))
    gray = np.array(raw)
    x = transform(Image.open(item_path).convert("RGB")).unsqueeze(0)
    x.requires_grad_(True)
    cam = cam_engine.compute(x, target_class)
    cam = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
    return gray, cam


def build_montage(panels, title, out_path):
    tile = 224
    gap = 4
    label_h = 24
    per_row_h = tile + label_h + gap
    per_triplet_w = 3 * tile + 2 * gap
    n = len(panels)
    if n == 0:
        return
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    W = cols * per_triplet_w + (cols - 1) * 8
    H = rows * per_row_h + 40
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, title, (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    for idx, (gray, cam, label, cm_val) in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x0 = c * (per_triplet_w + 8)
        y0 = 40 + r * per_row_h
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        cam_rgb = cv2.cvtColor(
            cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
        )
        overlay = (0.4 * cam_rgb + 0.6 * gray_rgb).astype(np.uint8)
        canvas[y0 : y0 + tile, x0 : x0 + tile] = gray_rgb
        canvas[y0 : y0 + tile, x0 + tile + gap : x0 + 2 * tile + gap] = cam_rgb
        canvas[y0 : y0 + tile, x0 + 2 * tile + 2 * gap : x0 + 3 * tile + 2 * gap] = overlay
        cv2.putText(
            canvas,
            f"{label} cm={cm_val:.2f}",
            (x0 + 2, y0 + tile + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    print(f"Saved {out_path}")


def main():
    print("[1/4] Loading model + D4->D1 misclassified paths...")
    device = "cpu"
    model = build_efficientnet_b0(**MODEL_CFG)
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    model.eval()

    d4_to_d1 = []
    with open(OUT_DIR / "misclassified_B_prime.csv") as f:
        for row in csv.DictReader(f):
            if row["true_class"] == "Difetto4" and row["pred_class"] == "Difetto1":
                d4_to_d1.append(row)
    print(f"  found {len(d4_to_d1)} D4->D1 errors")

    print("[2/4] Computing Grad-CAM for all D4->D1...")
    cam_engine = GradCAM(model, model.features[-1])
    all_panels = []
    for i, r in enumerate(d4_to_d1):
        gray, cam = render_panel(cam_engine, r["path"], CLS_TO_IDX["Difetto1"], transform)
        cm = attention_stats(cam)
        all_panels.append((gray, cam, r["source"], cm))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(d4_to_d1)}")

    print("\n[3/4] Splitting by center_mass...")
    edge_group = [p for p in all_panels if p[3] < THRESHOLD]
    center_group = [p for p in all_panels if p[3] >= THRESHOLD]
    print(f"  edge-focus (cm < {THRESHOLD}):   n={len(edge_group)}")
    print(f"  center-focus (cm >= {THRESHOLD}): n={len(center_group)}")

    def stats_of(group):
        cms = np.array([p[3] for p in group]) if group else np.array([0.0])
        return {
            "n": len(group),
            "center_mass_mean": float(cms.mean()),
            "center_mass_std": float(cms.std()),
            "center_mass_min": float(cms.min()),
            "center_mass_max": float(cms.max()),
        }

    result = {
        "threshold": THRESHOLD,
        "total_d4_to_d1": len(d4_to_d1),
        "edge_focus": stats_of(edge_group),
        "center_focus": stats_of(center_group),
        "raw_center_masses": [float(p[3]) for p in all_panels],
    }
    print("\n=== Stats ===")
    print(json.dumps(result, indent=2))
    with open(OUT_DIR / "gradcam_split_stats.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\n[4/4] Building montages (12 from each group)...")
    rng = np.random.default_rng(0)
    edge_sample = (
        [
            edge_group[i]
            for i in rng.choice(len(edge_group), min(12, len(edge_group)), replace=False)
        ]
        if edge_group
        else []
    )
    center_sample = (
        [
            center_group[i]
            for i in rng.choice(len(center_group), min(12, len(center_group)), replace=False)
        ]
        if center_group
        else []
    )

    def to_panels(samples, tag):
        return [(g, c, f"{tag}", cm) for g, c, _, cm in samples]

    build_montage(
        to_panels(edge_sample, "EDGE"),
        f"EDGE-FOCUS errors (center_mass < {THRESHOLD}, n={len(edge_group)}/{len(d4_to_d1)})",
        OUT_DIR / "gradcam_d4_to_d1_edge.png",
    )
    build_montage(
        to_panels(center_sample, "CENTER"),
        f"CENTER-FOCUS errors (center_mass >= {THRESHOLD}, n={len(center_group)}/{len(d4_to_d1)})",
        OUT_DIR / "gradcam_d4_to_d1_center.png",
    )

    cam_engine.remove()
    print("\nDone.")


if __name__ == "__main__":
    main()
