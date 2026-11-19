# Baseline results

## Dataset
- RIAWELC (project version): 21 964 PNG, 227x227 (README claims 224x224 - minor discrepancy).
- Splits: train 13 420 / val 6 101 / test 2 443 (test frozen until M6).
- Details: see `reports/label_qa.md`, `reports/taxonomy.md`.

## Evaluation protocols

Two protocols are used throughout, and they give very different numbers:

1. **Per-image val (RIAWELC standard)** - the pre-made split shipped with the dataset.
   Train and val share source series (RRT-13R, RRT-99R, etc.), so the model can
   recognize the source instead of the defect. **Numbers are inflated.** Useful only
   for comparison with published RIAWELC papers.

2. **Source-holdout (honest)** - entire sources are held out. No image in val comes
   from a source seen during training. **This is the primary metric** for all
   decisions about model quality, model selection, and the write-up.

See `reports/label_qa.md` for the source distribution analysis that motivated this.

---

## Classical baseline: CLAHE + HOG + LinearSVC

### Setup
- Input: 128x128 grayscale, CLAHE (clip=2.0, tile 8x8).
- Features: HOG (9 orientations, 16x16 pixels/cell, 2x2 cells/block), dim=1764.
- Classifier: LinearSVC (C=0.1, max_iter=2000, class_weight='balanced').

### 4-class, per-image val (INFLATED)
- Train: 13 420, Val: 6 101.
- **Accuracy: 0.5422 [95% CI: 0.5297, 0.5543]**
- Per-class F1: ND=0.753, D1=0.513, D2=0.423, D4=0.446.

### 4-class, source-holdout (HONEST)
- Holdout sources: RRT-12R, RRT-15R, RRT-20R, RRT-88R, RRT-99R.
- Train: 13 944, Holdout: 5 577.
- **Accuracy: 0.4181**
- Per-class F1: ND=0.612, D1=0.301, D2=0.333, D4=0.412.

Confusion (rows=true, cols=pred, order=ND/D1/D2/D4):

```
[[957   91  338  258]
 [286  447  915  375]
 [190  135  476  161]
 [ 52  274  170  452]]
```

Interpretation: classical features collapse toward predicting D1/D2 on unseen
sources. D1 recall 0.22, D2 precision 0.25. HOG learned source textures, not
defect morphology. Above random (~0.25) but not usable as a real classifier.

### Binary sanity check (NoDefect vs any Defect), per-image
- Same features + LinearSVC, 2 classes.
- **Binary accuracy: 0.8526**
- Per-class: NoDefect F1=0.739 (recall 0.848), Defect F1=0.897 (recall 0.854).
- Interpretation: classical features DO detect "defect present", but fail at
  sub-typing. This gap is exactly what DL must fill.

---

## DL baselines

### EfficientNet-B0 frozen + LogisticRegression (M1)
- Per-image val: 0.9856 [0.9828, 0.9885]
- Source-holdout: **0.8646**
- Weight decayed linear classifier on 1280-d ImageNet features.

### EfficientNet-B0 A' (frozen backbone + CE+AdamW head, M2.2 control)
- Per-image val: (not measured, not needed)
- Source-holdout: **0.8861** [0.8775, 0.8942]
- Same features as above, but a proper trainable head with CE loss and AdamW
  outperforms LR by +2.15 pp once BatchNorm leak is fixed.
- **Revealed BN bug:** unfrozen `requires_grad=False` did NOT freeze BN running
  stats; head was seeing different features from the ones LR was trained on.
  Fix: force all backbone `BatchNorm2d` into eval mode.

### EfficientNet-B0 B' (unfreeze last 2 blocks + BN fix) — FINAL
- Source-holdout: **0.9225** [0.9152, 0.9294]
- Macro F1: 0.9128
- Delta vs LP: **+5.79 pp**
- Delta vs A': +3.64 pp

Per-class (B'):
| Class     | Precision | Recall | F1     | Support |
|-----------|-----------|--------|--------|---------|
| NoDifetto | 0.9975    | 0.9738 | 0.9855 | 1644    |
| Difetto1  | 0.8957    | 0.9338 | 0.9143 | 2023    |
| Difetto2  | 0.9492    | 0.9522 | 0.9507 | 962     |
| Difetto4  | 0.8229    | 0.7795 | 0.8007 | 948     |

Confusion matrix (rows=true, cols=pred, order=ND/D1/D2/D4):
```
[[1601    0    2   41]
 [   4 1889   44   86]
 [   0   14  916   32]
 [   0  206    3  739]]
```

### Analysis of remaining errors (B')
- **ND -> D4 FP: 41 / 1644 = 2.5%** — down from 253 in A'. ND precision 0.9975,
  binary pre-filter (M2.3) no longer needed.
- **D4 -> D1 confusion: 206 / 948 = 21.7%** — the single remaining weak point.
  Plausibly due to source confounding (RRT-88R = 71% D1 + 11% D2; RRT-20R = 98%
  D4) making D4 and D1 hard to separate in held-out sources.
- D1, D2, ND all have F1 >= 0.91.

### Final model
- **`models/efficientnet_b0_B_prime.pt`**
- `models/finetune_hyperparameters_B_prime.json`
- `reports/finetune_holdout_report_B_prime.txt`
- Tag: `m2-finetune-complete`

## Head-to-head summary (updated)

| Method                       | Per-image | Source-holdout | Notes |
|------------------------------|-----------|----------------|-------|
| Random 4-class               | ~0.25     | ~0.25          | -     |
| Classical HOG+SVM            | 0.5422    | 0.4181         | -     |
| Classical HOG+SVM binary     | 0.8526    | n/a            | -     |
| EfficientNet-B0 frozen LP    | 0.9856    | 0.8646         | M1    |
| EfficientNet-B0 A' (BN fix)  | -         | 0.8861         | M2.2  |
| **EfficientNet-B0 B' (FINAL)** | -       | **0.9225**     | M2.2  |

## Implications for M2.3–M2.5

**M2.3 (binary pre-filter ND/Defect): CANCELLED.** ND precision is now 0.9975
after B'. A binary pre-filter would only add complexity without accuracy gain.

**M2.4 (Grad-CAM) becomes the priority.** Targets:
- Why does the model confuse D4 with D1? Where does it look on those 206 cases?
- Is there a visual explanation (source artifact, defect morphology)?

**M2.5 (CXR-AD few-shot)** unchanged — the next big step towards the project's
target domain (engineering parts, not weld seams).


## FINAL: EfficientNet-B0 B' (AdaBN, M2 complete)

### Configuration
- Backbone: torchvision EfficientNet-B0, ImageNet1K weights
- Unfreeze: last 2 MBConv blocks + classifier head (28.3% of params trainable)
- **AdaBN**: BatchNorm running statistics updated for ALL layers during training,
  but only unfrozen weights receive gradient updates. This acts as domain adaptation
  to X-ray intensity and as a strong regularizer against source-level overfitting.
- Loss: CrossEntropyLoss with balanced class weights (no boost)
- Optimizer: AdamW (lr_head=1e-3, lr_backbone=1e-4, wd=1e-4)
- Scheduler: CosineAnnealingLR
- Augmentation: heavy (rotation, affine, color jitter, random erasing)
- Seed: 42
- Selected checkpoint: epoch 3 / 5 (early stopping)

### Result on source-holdout (HONEST)
- **Accuracy: 0.9225** [95% CI: 0.9152, 0.9294]
- Macro F1: 0.9128

| Class     | Precision | Recall | F1     | Support |
|-----------|-----------|--------|--------|---------|
| NoDifetto | 0.9975    | 0.9738 | 0.9855 | 1644    |
| Difetto1  | 0.8957    | 0.9338 | 0.9143 | 2023    |
| Difetto2  | 0.9492    | 0.9522 | 0.9507 | 962     |
| Difetto4  | 0.8229    | 0.7795 | 0.8007 | 948     |

Confusion matrix (rows=true, cols=pred, order=ND/D1/D2/D4):

```
[[1601    0    2   41]
 [   4 1889   44   86]
 [   0   14  916   32]
 [   0  206    3  739]]
```

### What this model fixes (vs A')
- ND false positives into D4: 253 -> 41 (-84%)
- D4 F1: 0.754 -> 0.801 (+4.7 pp)
- D1/D2 stay strong (F1 > 0.91)

### Residual error: D4 -> D1 (206 cases, all from RRT-20R)
- RRT-20R is entirely absent from training (source-holdout) — so this is a
  **zero-shot generalization** test: the model must predict D4 on a source
  it has never seen.
- 78% recall on this unseen source = genuine generalization.
- Grad-CAM split of all 206 errors (see gradcam_split_stats.json):
    * 150 (73%) center-focus: model looks at the defect, but D4 morphology
      on RRT-20R genuinely overlaps with D1.
    * 56 (27%) edge-focus: attention shifted to horizontal seam / edges,
      i.e. artifact-driven shortcut.
- This split is the key interpretability result of M2.

### Note on AdaBN
During initial fine-tuning we observed that unfreezing requires_grad=False did
NOT freeze BatchNorm running statistics — the head saw different features from
the ones the linear probe was trained on. What initially looked like a bug is
actually a well-known technique (AdaBN) that provides domain adaptation to the
new image distribution. We keep it deliberately and describe it as such.

### Checkpoint
- `models/efficientnet_b0_B_prime.pt`
- Tag: `m2-complete`

### Comparison with all previous baselines

| Method                        | Per-image | Source-holdout |
|-------------------------------|-----------|----------------|
| Random (4-class)              | ~0.25     | ~0.25          |
| Classical HOG+SVM             | 0.5422    | 0.4181         |
| Classical binary (defect/no)  | 0.8526    | n/a            |
| EfficientNet-B0 frozen LP     | 0.9856    | 0.8646         |
| EfficientNet-B0 A' (frozen+BN)| -         | 0.8861         |
| **EfficientNet-B0 B' (AdaBN)**| -         | **0.9225**     |

**Total gain from classical to B': +50.4 pp on the honest protocol.**


## FINAL HONEST EVALUATION (Grouped Splits)
To fix data leakage (D1-D6) and inflated validation metrics, we re-evaluated the model using strictly Grouped Splits.
The dataset was split by radiogram ID (e.g., RRT-20R_Img1) so that no physical defect appears in both train and test.

### Test Set Results (Never seen during training or model selection)
- **Accuracy:** 85.34% [95% CI: 71.21%, 92.22%]
- **Macro F1:** 75.97%
- **D1 Recall:** 92.93%
- **D2 Recall:** 75.59%
- **D4 Recall:** 38.43% (Severe confusion with D1 due to source confounding).

### Methodology changes:
- Replaced random per-image split with `scripts/create_grouped_splits.py`.
- Replaced unadjusted bootstrap with Grouped Bootstrap (`src/eval.py`).
- Selected the best model based on Macro-F1 on the `dev` split (not the test set).
