# M1 — Baseline & evaluation protocol (closed)

**Date:** 2026-11-13
**Tag:** `m1-baselines-complete`

## Deliverables

### Data QA (M0)
- RIAWELC "DB - Copy" ingested; test-leak removed (2443 dups in training).
- Final: 21 964 images, 227x227, splits 13 420 / 6 101 / 2 443.
- `reports/label_qa.md` — leakage + source confounding analysis.
- `reports/taxonomy.md` — Italian → standard class mapping (pending).

### Evaluation protocol
- Primary: **source-holdout** (5 sources excluded: RRT-12R, 15R, 20R, 88R, 99R).
- Secondary: per-image val (RIAWELC standard, inflated by ~12 pp).
- Bootstrap CI (1000 iters) for all headline numbers.
- Test set frozen until M6.

### Baselines
| Method                    | Per-image | Source-holdout | Inflation |
|---------------------------|-----------|----------------|-----------|
| Random 4-class            | ~0.25     | ~0.25          | -         |
| Classical HOG+SVM         | 0.5422    | 0.4181         | -0.1241   |
| Classical HOG+SVM binary  | 0.8526    | n/a            | -         |
| EfficientNet-B0 frozen LP | 0.9856    | **0.8646**     | -0.1210   |

## Gate M1: PASSED
- DL advantage on honest protocol: **+44.6 pp** over classical.
- Source leakage measured, equal across methods (~12 pp), not a confound.
- Weak classes identified: D4 (F1 0.764), ND recall 0.75 (FP to D2/D4).
- Decision: proceed to M2 fine-tune with source-holdout as selection metric.

## Next (M2)
1. `src/eval.py` — canonical evaluation module (M2.1)
2. Fine-tune EfficientNet-B0 (last block + head) with class weights + augmentations (M2.2)
3. Binary pre-filter ND/Defect (M2.3)
4. Grad-CAM on misclassified (M2.4)
5. Zero-shot / few-shot on CXR-AD (M2.5)
