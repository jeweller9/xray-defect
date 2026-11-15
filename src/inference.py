"""Inference logic using ONNX Runtime (production-grade, no torch dependency)."""

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.eval import CLASSES

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_SIZE = 224


class DefectPredictor:
    def __init__(self, model_path: str):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        print(f"[inference] ONNX loaded: {model_path}")

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        img = image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        arr = arr.transpose(2, 0, 1)
        return np.expand_dims(arr, axis=0).astype(np.float32)

    def predict(self, image: Image.Image) -> dict:
        x = self._preprocess(image)
        logits = self.session.run(None, {self.input_name: x})[0][0]
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        pred_idx = int(np.argmax(probs))
        return {
            "class_name": CLASSES[pred_idx],
            "class_id": pred_idx,
            "confidence": float(probs[pred_idx]),
            "probabilities": {c: float(p) for c, p in zip(CLASSES, probs, strict=False)},
        }
