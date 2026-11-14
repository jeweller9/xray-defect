"""Inference logic for the MLOps service."""
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from src.models import build_efficientnet_b0
from src.eval import CLASSES, CLS_TO_IDX

DEVICE = "cpu" # В контейнерах на Mac лучше использовать CPU
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class DefectPredictor:
    def __init__(self, model_path: str):
        self.model = build_efficientnet_b0(unfreeze_last_blocks=2)
        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
        self.model.eval()
        self.model.to(DEVICE)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        img_tensor = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
        logits = self.model(img_tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
        
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        
        return {
            "class_name": CLASSES[pred_idx],
            "class_id": pred_idx,
            "confidence": confidence,
            "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)}
        }
