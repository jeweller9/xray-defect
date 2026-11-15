"""Save sample images per class and print dataset statistics."""

import json
from collections import Counter
from pathlib import Path

from PIL import Image

SPLIT_JSON = "data/splits/riawelc_splits.json"
OUT_DIR = Path("reports/data_samples")
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(SPLIT_JSON) as f:
    data = json.load(f)

print("Split sizes:")
for split in ["train", "val", "test"]:
    counts = Counter(item["class"] for item in data[split])
    print(f"  {split}: {len(data[split])} total, {dict(counts)}")

print("\nSaving 3 samples per class from train to reports/data_samples/ ...")
for cls in ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]:
    samples = [it for it in data["train"] if it["class"] == cls][:3]
    for i, it in enumerate(samples):
        Image.open(it["path"]).convert("L").save(OUT_DIR / f"{cls}_{i}.png")
        print(f"  {cls}_{i}.png  <- {Path(it['path']).name}")
