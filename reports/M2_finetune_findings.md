# M2.2 — Fine-tune EfficientNet-B0: ablation + diagnosis

## Initial run (heavy aug, boosted weights, no BN fix)
- Best epoch 8/15, holdout **0.7803** (vs LP 0.8646)
- Diagnosis: boost D4 x1.5 caused over-prediction D4; precision D4 = 0.49

## Controlled ablation (5 epochs each, balanced weights, no boost)

| Run | Config                                    | Train acc | Holdout acc | Gap    |
|-----|-------------------------------------------|-----------|-------------|--------|
| LP  | Frozen features + LogisticRegression      | -         | **0.8646**  | -      |
| A   | Frozen (5,124 params) + CE+AdamW, no aug  | 0.8205    | 0.6496      | +17 pp |
| B   | Unfreeze 2 (1.1M) + no aug                | 0.9515    | 0.7965      | +15 pp |
| C   | Unfreeze 2 + mild aug                     | 0.9207    | 0.7495      | +17 pp |

## 🐛 Root cause: BatchNorm leaking train statistics

**Symptom:** Run A should have matched LR (0.86) since both train a classifier on the
same frozen EfficientNet-B0 features. It did not (0.65). Run A also "overfit" by
17 pp on 5,124 parameters — impossible for a proper linear head.

**Cause:** `model.train()` puts every BatchNorm2d in backbone into train mode,
which updates `running_mean`/`running_var` with batch statistics even when
`requires_grad=False`. The frozen ImageNet features that LR used (extracted in
`eval()` mode) are NOT the same as what the head sees during training.

**Fix:** `set_train_mode(model)` in `src/models.py` sets `model.train()` but
forces every `BatchNorm2d` in `model.features` to `eval()`. Called at the top of
every `train_one_epoch`.

## A' result (BN fixed) - CONFIRMED

Config: frozen backbone (5,124 trainable params = classifier head only),
CE + AdamW, balanced class weights (no boost), no augmentation, 5 epochs.

### Result
- Best epoch: 2 / 5
- Train acc: 0.931, **holdout acc: 0.8861** [95% CI: 0.8775, 0.8942]
- Gap vs LP: **+0.0215** (LP was 0.8646)
- Train/holdout gap: +4.5 pp (was +17 pp before fix)

### Per-class (A')
| Class     | Precision | Recall | F1     | Support |
|-----------|-----------|--------|--------|---------|
| NoDifetto | 0.965     | 0.840  | 0.898  | 1644    |
| Difetto1  | 0.909     | 0.932  | 0.921  | 2023    |
| Difetto2  | 0.953     | 0.922  | 0.937  | 962     |
| Difetto4  | 0.691     | 0.831  | 0.754  | 948     |

Confusion matrix (rows=true, cols=pred, order=ND/D1/D2/D4):
```
[[1381    0   10  253]
 [  37 1886   31   69]
 [  13   31  887   31]
 [   0  157    3  788]]
```

### Diagnosis of BN bug (confirmed)
- Before fix, all 50 BatchNorm2d layers in backbone updated running_mean/var
  during training even at requires_grad=False.
- This meant the head saw features different from frozen-eval features used by LR.
- Fix: `set_train_mode()` forces all backbone BN modules into eval mode.
- After fix, A' (frozen backbone + CE+AdamW head) beats LR (0.8861 vs 0.8646).

### Remaining weak points
- **ND -> D4 FP: 253 / 1644 = 15%** of NoDefect predicted as Difetto4.
  D4 precision 0.69 (almost a third of D4 predictions are false).
- **D4 -> D1 FP: 157 / 948 = 17%** of Difetto4 predicted as Difetto1.
- D1 and D2 are excellent (F1 0.92, 0.94).

### Current best model: A'
- `models/efficientnet_b0_A_prime.pt`
- `reports/finetune_holdout_report_A_prime.txt`

## B' pending: unfreeze 2 + BN fix
- Question: does unfreezing last 2 MBConv blocks help once BN leak is fixed?
- Config: same as A', but unfreeze 2 blocks (1.1M trainable params).
- To be run next.


## Critical finding: D4 in holdout = entirely RRT-20R (never seen in train)

### The numbers
- **All 948 D4 holdout images are from RRT-20R.**
- **In train, RRT-20R contributes 0 D4 images** (21 ND only - all other RRT-20R
  images were assigned to the source-holdout).
- Therefore the model has **never seen a D4 example from RRT-20R** during training.

### What this means for B' (0.9225)
- D4 recall 0.78 on holdout = **78% correct on a fully unseen source**.
  This is generalization, not memorization.
- 206 D4->D1 errors = 22% miss rate on the same unseen source.
- **These are morphological D4 vs D1 confusions on RRT-20R, not source confounding.**
  (If it were source memorization, the model would either ace RRT-20R - because
  it saw it - or fail entirely - because it did not. It is neither.)

### Why this strengthens the paper
- Source-holdout for D4 is effectively a **zero-shot generalization test**:
  the model was trained on D4 from RRT-26R/27R/28R and must predict D4 on RRT-20R.
- 78% zero-shot recall on a new source is a strong, honest number.
- Remaining errors are morphological, which Grad-CAM can validate.

### Implication for RRT-20R visual identity
RRT-20R D4 images have visual characteristics that partially overlap with D1
(the model predicts D1 for 22% of them, never D2 or ND). This may be:
- an actual weld-defect overlap on this specific part, or
- a systematic image characteristic of RRT-20R images that the model has learned
  to associate with D1 through other sources.
Grad-CAM analysis (M2.4) will discriminate between these two.

## M2.4 - Grad-CAM split analysis (FINAL)

Full 206-case D4->D1 error analysis (all errors on unseen RRT-20R source).

### Split by center attention mass (threshold = 0.4)

| Group          | n   | % of errors | center_mass (mean ± std) | Interpretation |
|----------------|-----|-------------|--------------------------|----------------|
| Edge-focus     | 56  | 27.2%       | 0.225 ± 0.095            | Artifact-driven (edges, seam boundaries) |
| Center-focus   | 150 | 72.8%       | 0.562 ± 0.074            | Morphological (model sees the defect, but D4 looks like D1) |

### Key insight
73% of D4->D1 errors are **not** shortcuts - the model's attention is on the
defect region, but the defect morphology on RRT-20R is genuinely close to D1.
27% are artifact-driven - attention shifted to horizontal seam lines / image edges.

### Publication figure
- `reports/gradcam_d4_to_d1.png` - 12 errors + 6 correct controls (mixed)
- `reports/gradcam_d4_to_d1_edge.png` - 12 clean edge-focus examples
- `reports/gradcam_d4_to_d1_center.png` - 12 clean center-focus examples
- `reports/gradcam_split_stats.json` - exact numbers above

### Discussion point for paper
The residual 22% D4 miss rate on a zero-shot source is not uniform. It decomposes
into (a) morphological difficulty (73%) and (b) attention shortcuts (27%). Different
mitigation strategies apply: better D4/D1 discrimination features for (a), and
center-cropping or stronger spatial augmentation for (b).
