"""Export EfficientNet-B0 to ONNX using legacy TorchScript exporter (dynamo=False)."""

import os

import torch

from src.models import build_efficientnet_b0

CKPT = "models/efficientnet_b0_B_prime.pt"
ONNX_OUT = "models/efficientnet_b0_B_prime.onnx"

print(f"Loading {CKPT}...")
model = build_efficientnet_b0(unfreeze_last_blocks=2)
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
model.eval()

dummy = torch.randn(1, 3, 224, 224)

print(f"Exporting to {ONNX_OUT} (dynamo=False, legacy exporter)...")
torch.onnx.export(
    model,
    dummy,
    ONNX_OUT,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
    do_constant_folding=True,
    dynamo=False,  # force legacy TorchScript exporter
)

size_mb = os.path.getsize(ONNX_OUT) / (1024 * 1024)
print(f"✓ Saved {ONNX_OUT} ({size_mb:.1f} MB)")
if size_mb < 10:
    raise SystemExit(f"ERROR: file is only {size_mb:.1f} MB — weights likely missing!")
