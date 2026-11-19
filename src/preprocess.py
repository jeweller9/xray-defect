"""Unified preprocessing for training, evaluation, and ONNX inference.

Important: torchvision is imported lazily inside the training functions so that
`preprocess_pil_for_onnx` can be used in the production container without
torch/torchvision installed.
"""
import numpy as np
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = 224


def get_train_transforms(aug_level: str = "mild"):
    """Training transforms with augmentations (requires torchvision)."""
    from torchvision import transforms
    ops = [transforms.Resize((INPUT_SIZE, INPUT_SIZE))]
    if aug_level in ("mild", "heavy"):
        ops += [
            transforms.RandomRotation(degrees=15, fill=0),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=0),
        ]
    if aug_level == "heavy":
        ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2))
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    if aug_level == "heavy":
        ops.append(transforms.RandomErasing(p=0.2, scale=(0.02, 0.05), value=0))
    return transforms.Compose(ops)


def get_eval_transforms():
    """Evaluation/inference transforms (requires torchvision)."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def preprocess_pil_for_onnx(image: Image.Image) -> np.ndarray:
    """Preprocess a PIL image for ONNX Runtime (NCHW float32 format).

    Uses BILINEAR to match torchvision.transforms.Resize behavior.
    Only depends on numpy and Pillow — safe for production container.
    """
    img = image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    return np.expand_dims(arr, axis=0).astype(np.float32)
