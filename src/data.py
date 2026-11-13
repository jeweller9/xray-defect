"""Shared data loading for RIAWELC classification."""
import json
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def load_split(split_json: str, split: str):
    with open(split_json) as f:
        data = json.load(f)
    if split not in data:
        raise KeyError(f"Split '{split}' not found in {split_json}")
    return data[split]


class RIAWELCDataset(Dataset):
    def __init__(self, split_json, split="train", transform=None):
        self.items = load_split(split_json, split)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        img = Image.open(item["path"]).convert("L")
        if self.transform:
            img = self.transform(img)
        else:
            img = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).unsqueeze(0)
        label = CLASS_TO_IDX[item["class"]]
        return img, label
