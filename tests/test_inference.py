"""Unit test for ONNX inference (no DB required)."""
import os
import numpy as np
from PIL import Image
from src.inference import DefectPredictor


def test_predictor_loads_and_predicts():
    model_path = os.getenv("MODEL_PATH", "models/efficientnet_b0_grouped.onnx")
    if not os.path.exists(model_path):
        import pytest
        pytest.skip(f"Model not found at {model_path}")

    predictor = DefectPredictor(model_path)
    img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    result = predictor.predict(img)

    assert "class_name" in result
    assert "confidence" in result
    assert "probabilities" in result
    assert 0.0 <= result["confidence"] <= 1.0
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-3
