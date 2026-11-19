"""Create strictly grouped splits (Train / Dev / Test) by Radiogram ID."""
import json
import re
from pathlib import Path
from collections import defaultdict

SPLIT_JSON = "data/splits/riawelc_splits.json"
OUT_JSON = "data/splits/riawelc_grouped_splits.json"

def get_group_id(path_str: str) -> str:
    # Извлекаем источник и номер радиограммы: RRT-20R_Img1_A80_S9_[...] -> RRT-20R_Img1
    name = Path(path_str).name
    match = re.match(r"([A-Za-z0-9]+_[Ii]mg\d+)", name)
    if match:
        return match.group(1)
    # Fallback для файлов без стандартного имени (например bam5_Img2...)
    parts = name.split("_")
    if len(parts) >= 2 and "Img" in parts[1]:
        return f"{parts[0]}_{parts[1]}"
    return name.split("_")[0] # крайний случай

def main():
    with open(SPLIT_JSON, "r") as f:
        data = json.load(f)

    # Собираем все снимки
    all_items = data["train"] + data["val"] + data["test"]
    
    # Группируем по радиограммам
    groups = defaultdict(list)
    for item in all_items:
        gid = get_group_id(item["path"])
        groups[gid].append(item)

    # Сортируем группы для воспроизводимости и делим 80% / 10% / 10%
    group_ids = sorted(list(groups.keys()))
    n = len(group_ids)
    train_end = int(n * 0.8)
    dev_end = int(n * 0.9)

    train_gids = group_ids[:train_end]
    dev_gids = group_ids[train_end:dev_end]
    test_gids = group_ids[dev_end:]

    new_splits = {"train": [], "dev": [], "test": []}
    
    def add_to_split(gids, split_name):
        for gid in gids:
            new_splits[split_name].extend(groups[gid])

    add_to_split(train_gids, "train")
    add_to_split(dev_gids, "dev")
    add_to_split(test_gids, "test")

    Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(new_splits, f, indent=2)

    print(f"Generated grouped splits: {OUT_JSON}")
    for split, items in new_splits.items():
        from collections import Counter
        counts = Counter(it["class"] for it in items)
        print(f"  {split}: {len(items)} images, classes: {dict(counts)}")

if __name__ == "__main__":
    main()
