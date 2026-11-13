# M2.2 — Fine-tune EfficientNet-B0: initial result + ablation plan

## Initial run (M2.2, commit at tag `m1-baselines-complete` + subsequent)

### Config
- unfreeze_last_blocks=2, lr_backbone=1e-4, lr_head=1e-3
- augmentation: heavy (rotation + affine + ColorJitter + RandomErasing)
- class weights: **boost** D4 x1.5, ND x1.3 (MISTAKE)

### Result
- Best epoch: 8 / 15 (early stopped at 13)
- Train acc: 0.935, holdout acc: **0.7803** (down from frozen LP 0.8646)
- Delta vs LP: **-0.0843**

### Confusion matrix (rows=true, cols=pred, order=ND/D1/D2/D4)
```
[[1027   15   90  512]   ND recall 0.62 (512 ND -> D4 FP)
 [  23 1713   89  198]
 [   9   26  887   40]
 [   1  213    9  725]]  D4 precision 0.49 (half are FP)
```

### Diagnosis
1. **Class-weight boost backfired.** Boost for D4 caused over-prediction of D4,
   which pulled 512/1644 ND samples into D4. Precision D4 dropped to 0.49.
2. **Overfitting.** Train 93.5% vs holdout 78.0% (gap 15 pp on 14k images).
3. **Aggressive augmentation likely harmful.** RandomErasing on X-ray looks like
   a defect; ColorJitter distorts real intensity cues.

## Ablation plan (controlled, 5 epochs each, ~7 min per run)

| Run | Frozen | Augment | Weights | Purpose |
|-----|--------|---------|---------|---------|
| A   | yes    | none    | balanced | Control - CE logic on frozen feats |
| B   | no (2) | none    | balanced | Does unfreeze help at all? |
| C   | no (2) | mild    | balanced | Does mild aug help? |

Decision:
- If A ≈ 0.86: pipeline works, then compare B and C against it.
- If best(A,B,C) ≤ 0.8646: **frozen LP remains the final model**, and fine-tune is
  reported as a negative result ("fine-tune on RIAWELC does not exceed frozen
  ImageNet features due to overfitting on 14k images with domain gap").
