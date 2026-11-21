"""Inference logic using ONNX Runtime (production-grade, fast, small footprint)."""
import numpy as np
import onnxruntime as ort
from PIL import Image

from src.labels import CLASSES
from src.preprocess import preprocess_pil_for_onnx


import os

# P15: temperature scaling for calibrated confidence
# T=1.0 = raw softmax (default), T>1.0 = softer, T<1.0 = sharper
TEMPERATURE = float(os.getenv("MODEL_TEMPERATURE", "1.0"))


class DefectPredictor:
    def __init__(self, model_path: str):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 1  # B6: limit CPU threads
        self.session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.num_classes = self.session.get_outputs()[0].shape[1]
        if self.num_classes != len(CLASSES):
            raise ValueError(f"Model outputs {self.num_classes} classes, expected {len(CLASSES)}")
        print(f"[inference] ONNX loaded: {model_path}")

    def predict(self, image: Image.Image) -> dict:
        x = preprocess_pil_for_onnx(image)
        logits = self.session.run(None, {self.input_name: x})[0][0]
        
        # P15: apply temperature scaling
        logits = logits / TEMPERATURE

        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()

        pred_idx = int(np.argmax(probs))
        return {
            "class_name": CLASSES[pred_idx],
            "class_id": pred_idx,
            "confidence": float(probs[pred_idx]),
            "probabilities": {c: float(p) for c, p in zip(CLASSES, probs, strict=True)},
        }
