"""Unit tests for preprocessing (no DB required, CI-friendly)."""
import numpy as np
from PIL import Image
from src.preprocess import preprocess_pil_for_onnx, get_eval_transforms


def test_onnx_preprocess_shape():
    img = Image.new("RGB", (512, 512), color=(128, 128, 128))
    x = preprocess_pil_for_onnx(img)
    assert x.shape == (1, 3, 224, 224), f"Expected (1,3,224,224), got {x.shape}"
    assert x.dtype == np.float32


def test_onnx_preprocess_values():
    """Mid-gray image should become near-zero after ImageNet normalization."""
    img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    x = preprocess_pil_for_onnx(img)
    # After mean/std normalization, mid-gray is ~ -0.05 to 0.0
    assert -0.5 < x.mean() < 0.5, f"Mean out of range: {x.mean()}"


def test_eval_transforms():
    from PIL import Image
    tf = get_eval_transforms()
    img = Image.new("RGB", (100, 100), color=(0, 0, 0))
    x = tf(img)
    assert x.shape == (3, 224, 224)
