"""Export the best grouped-split model to ONNX."""
import os

import torch

from src.models import build_efficientnet_b0

CKPT = "models/runs/seed_42/best_model.pt"
ONNX_OUT = "models/efficientnet_b0_grouped.onnx"

print(f"Loading {CKPT}...")
model = build_efficientnet_b0(num_classes=4, unfreeze_last_blocks=2)
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
model.eval()

dummy = torch.randn(1, 3, 224, 224)
print(f"Exporting to {ONNX_OUT} (legacy exporter)...")
torch.onnx.export(
    model,
    dummy,
    ONNX_OUT,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
    do_constant_folding=True,
    dynamo=False,
)

size_mb = os.path.getsize(ONNX_OUT) / (1024 * 1024)
print(f"Saved {ONNX_OUT} ({size_mb:.1f} MB)")
if size_mb < 10:
    raise SystemExit("ERROR: File is too small, weights likely missing.")
