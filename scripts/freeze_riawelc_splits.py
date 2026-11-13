import json
from pathlib import Path

ROOT = Path("data/raw/RIAWELC")
SPLITS = {"train": "training", "val": "validation", "test": "testing"}
CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
EXTS = {".png", ".jpg", ".jpeg"}

out = {}
for split_name, dir_name in SPLITS.items():
    files = []
    for cls in CLASSES:
        for p in sorted((ROOT / dir_name / cls).glob("*")):
            if p.suffix.lower() in EXTS:
                files.append({"path": str(p), "class": cls})
    out[split_name] = files
    print(f"{split_name}: {len(files)}")

Path("data/splits").mkdir(parents=True, exist_ok=True)
with open("data/splits/riawelc_splits.json", "w") as f:
    json.dump(out, f, indent=2)

print(f"TOTAL: {sum(len(v) for v in out.values())}")
