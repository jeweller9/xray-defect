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

## DL baseline: EfficientNet-B0 frozen + LogisticRegression

### Setup
- Backbone: torchvision EfficientNet-B0, ImageNet1K weights, frozen.
- Feature dim: 1280.
- Classifier: LogisticRegression (C=1.0, max_iter=2000, class_weight='balanced').
- Features cached to `data/features/efficientnet_b0/`.

### Per-image val (INFLATED)
- Train: 13 420, Val: 6 101.
- **Accuracy: 0.9856 [95% CI: 0.9828, 0.9885]**
- Per-class F1: ND=0.995, D1=0.986, D2=0.983, D4=0.975.

### Source-holdout val (HONEST - cite this)
- Holdout sources: RRT-12R, RRT-15R, RRT-20R, RRT-88R, RRT-99R.
- Train (by source): 13 944. Holdout: 5 577.
- **Accuracy: 0.8646**
- Per-class F1: ND=0.853, D1=0.924, D2=0.852, D4=0.764.

Confusion (rows=true, cols=pred, order=ND/D1/D2/D4):

```
[[1227    2  241  174]
 [   4 1945   38   36]
 [   0   25  929    8]
 [   1  216   10  721]]
```

Per-class analysis:
- D1 recall 0.96, D2 recall 0.97 - well separated on held-out sources.
  The visual similarity D1<->D2 that broke classical features does NOT
  affect EfficientNet features.
- ND recall 0.75 - 25% of ND leaks into D2 (241) and D4 (174).
  Model is over-eager to predict a defect (False Positive bias).
- D4 recall 0.76 - 216/948 D4 predicted as D1. Directional D4->D1 confusion.

---

## Head-to-head summary

| Method                       | Per-image val | Source-holdout | Inflation |
|------------------------------|---------------|----------------|-----------|
| Trivial (random 4-class)     | ~0.25         | ~0.25          | -         |
| Classical HOG+SVM, 4-class   | 0.5422        | **0.4181**     | -0.1241   |
| Classical HOG+SVM, binary    | 0.8526        | n/a            | -         |
| EfficientNet-B0 frozen + LR  | 0.9856        | **0.8646**     | -0.1210   |

**Key facts:**
- Both methods are affected by source leakage **equally** (~12 pp). Leakage is a
  property of the dataset/protocol, not the method.
- The DL advantage is **+44.6 pp on source-holdout** (0.8646 vs 0.4181) and
  **+44.3 pp per-image**. It is NOT an artifact of leakage. It reproduces on the
  honest protocol.
- Classical HOG on holdout barely beats random (0.42 vs 0.25): it learned source
  texture, not defect morphology.

**Gate M1: PASSED.** DL is unambiguously superior; the project continues with DL.

---

## Implications for M2 (fine-tune)

1. **Metric protocol is locked:**
   - Primary: source-holdout. Never use per-image val for checkpoint selection.
   - Optional secondary: GroupKFold by source for variance estimate (5-fold).

2. **Target weak classes**: D4 (F1 0.764) and ND (recall 0.75, FP to D2/D4).

3. **Concrete improvement directions:**
   - Binary pre-filter (ND vs Defect) before multiclass - high binary accuracy
     already known, add specificity on ND.
   - Class-weighted loss emphasizing D4 and ND.
   - Augmentations that break source-specific cues: color jitter, elastic
     deformation, rotation, random erasing.
   - Fine-tune last block(s) of EfficientNet-B0 rather than full backbone on
     ~14k training images.

4. **Expectation management**: fine-tune on 14k images on top of a linear probe
   that already achieves 0.8646 will probably yield +3-8 pp, not +20 pp.
   A final ~0.90 on source-holdout would be a strong, honest result.

---

## Artifacts

Models:
- `models/classical_hog_svm.joblib`
- `models/efficientnet_b0_linear_probe.joblib`

Reports (raw):
- `reports/classical_baseline_val.txt`
- `reports/classical_binary_val.txt`
- `reports/efficientnet_linear_probe_val.txt`
- `reports/source_holdout_val.txt`
- `reports/source_holdout_classical.txt`

Scripts:
- `scripts/classical_baseline.py`
- `scripts/classical_binary.py`
- `scripts/efficientnet_linear_probe.py`
- `scripts/group_holdout_eval.py`
- `scripts/group_holdout_classical.py`
