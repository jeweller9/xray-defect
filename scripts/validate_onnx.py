"""Compare PyTorch and ONNX predictions on the Test split."""
import json
import numpy as np
import torch
import onnxruntime as ort
from PIL import Image
from pathlib import Path
from sklearn.metrics import accuracy_score

from src.eval import CLASSES, CLS_TO_IDX
from src.models import get_device
from src.models import build_efficientnet_b0
from src.preprocess import get_eval_transforms, preprocess_pil_for_onnx

def main():
    device = get_device()
    print(f"Device: {device}")

    # Load Test items
    with open("data/splits/riawelc_grouped_splits.json") as f:
        test_items = json.load(f)["test"][:200]  # Берем 200 картинок для быстроты

    # 1. PyTorch
    model = build_efficientnet_b0(num_classes=4, unfreeze_last_blocks=2).to(device)
    model.load_state_dict(torch.load("models/runs/seed_42/best_model.pt", map_location=device, weights_only=True))
    model.eval()
    
    tf = get_eval_transforms()
    pt_preds = []
    with torch.no_grad():
        for it in test_items:
            img = Image.open(it["path"]).convert("RGB")
            x = tf(img).unsqueeze(0).to(device)
            pred = model(x).argmax(1).item()
            pt_preds.append(pred)

    # 2. ONNX
    sess = ort.InferenceSession("models/efficientnet_b0_grouped.onnx", providers=["CPUExecutionProvider"])
    onnx_preds = []
    for it in test_items:
        img = Image.open(it["path"])
        x = preprocess_pil_for_onnx(img)
        pred = sess.run(None, {"input": x})[0][0].argmax()
        onnx_preds.append(pred)

    # 3. Compare
    y_true = [CLS_TO_IDX[it["class"]] for it in test_items]
    
    pt_acc = accuracy_score(y_true, pt_preds)
    onnx_acc = accuracy_score(y_true, onnx_preds)
    match_rate = np.mean(np.array(pt_preds) == np.array(onnx_preds))

    print(f"PyTorch Accuracy on 200 test images: {pt_acc:.4f}")
    print(f"ONNX Accuracy on 200 test images:    {onnx_acc:.4f}")
    print(f"Prediction Match Rate (PT vs ONNX):  {match_rate:.4f}")

    if match_rate < 0.99:
        print("WARNING: Significant difference between PyTorch and ONNX!")
    else:
        print("OK: ONNX matches PyTorch.")

if __name__ == "__main__":
    main()
