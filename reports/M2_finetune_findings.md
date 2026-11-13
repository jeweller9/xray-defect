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

## Confirmation pending: A' (frozen, no aug, BN fixed)
- Expected holdout: 0.84-0.88 (close to LR)
- If confirmed: all three runs A/B/C were distorted by the BN bug; re-run B' to
  answer whether unfreeze genuinely helps.

## Plan
1. **A'** - frozen, no aug, BN fixed. Expect 0.84-0.88.
2. **B'** - unfreeze 2, no aug, BN fixed. Honest answer on unfreeze.
3. If best(A', B') <= 0.8646: **frozen LP stays as final model**. Report fine-tune
   as negative result.
4. Move to M2.3 (binary pre-filter ND/Defect) which targets LP's weakest class.
