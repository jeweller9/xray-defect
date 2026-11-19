"""Evaluate the best model on the untouched Test split."""
import json
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score

from src.eval import CLASSES, CLS_TO_IDX, evaluate, save_report, group_id
from src.models import build_efficientnet_b0, get_device

class RIAWELCDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        it = self.items[idx]
        img = Image.open(it["path"]).convert("RGB")
        return self.transform(img), CLS_TO_IDX[it["class"]]

def main():
    device = get_device()
    print(f"Device: {device}")

    # 1. Загружаем веса лучшей модели
    ckpt_path = "models/runs/seed_42/best_model.pt"
    print(f"Loading model weights from {ckpt_path}...")
    model = build_efficientnet_b0(num_classes=4, unfreeze_last_blocks=2).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    # 2. Загружаем Test данные
    split_json = "data/splits/riawelc_grouped_splits.json"
    with open(split_json) as f:
        test_items = json.load(f)["test"]
    
    print(f"Test samples: {len(test_items)}")

    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_loader = DataLoader(RIAWELCDataset(test_items, eval_tf), batch_size=32, shuffle=False)

    # 3. Инференс
    all_preds, all_labels, all_groups = [], [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(test_loader):
            x = x.to(device)
            logits = model(x)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(y.numpy())
            
            # Собираем группы для бутстрэпа
            batch_items = test_items[i*32 : (i+1)*32]
            all_groups.extend([group_id(it["path"]) for it in batch_items])

    # 4. Оценка с групповым бутстрэпом
    result = evaluate(
        y_true=all_labels,
        y_pred=all_preds,
        groups=all_groups,
        title="EfficientNet-B0 (Grouped Splits) - FINAL TEST",
        include_ci=True
    )
    
    # 5. Сохраняем отчёт
    save_report(result, "reports/final_test_report.txt")
    
    print("\n--- FINAL TEST METRICS ---")
    print(f"Accuracy: {result['accuracy']:.4f} (95% CI: {result['accuracy_ci'][0]:.4f} - {result['accuracy_ci'][1]:.4f})")
    print(f"Macro F1: {result['macro_f1']:.4f}")
    print("--------------------------")

if __name__ == "__main__":
    main()
