# RIAWELC — QA findings

## Data leakage (critical, resolved)
- All 2443 test images were byte-identical (md5) to images in `training/`.
- val ∩ test = 0, val ∩ train = 0 — до очистки.
- Action: 2443 test-duplicates moved out of `training/` to quarantine
  (`~/Downloads/riawelc_quarantine/`) before adding data to project.
  Test set kept intact as hold-out.
- Post-cleanup hash check: test∩train = 0, test∩val = 0, train∩val = 0.

## Internal duplicates
- training: 0 internal duplicates
- validation: 0 internal duplicates

## Split sizes
Before cleanup (raw RIAWELC):
- training: 15 863
- validation: 6 101
- testing: 2 443
- total: 24 407

After cleanup (project):
- training: 13 420
- validation: 6 101 (unchanged)
- testing: 2 443 (unchanged, frozen until M6)
- total: 21 964

## Class mapping (pending)
- Italian class names `NoDifetto / Difetto1 / Difetto2 / Difetto4`
  → standard RIAWELC `ND / PO / LP / CR` — mapping to be confirmed from
  repository README / Totino et al. (2022) before any training.


## Source confounding — measured

Filenames contain a source prefix (`RRT-XXX` / `bam5`). Sources are **mostly shared**
across classes — model cannot solve the task purely by source fingerprint.
But several sources are heavily class-skewed:

| Source   | Total | Dominant class | Share |
|----------|-------|----------------|-------|
| RRT-15R  | 463   | NoDifetto      | 100%  |
| RRT-20R  | 672   | Difetto4       | 98%   |
| RRT-24R  | 173   | Difetto4       | 95%   |
| RRT-99R  | 1043  | Difetto1       | 90%   |
| RRT-13R  | 1140  | Difetto1       | 87%   |
| RRT-88R  | 658   | Difetto1       | 71%   |
| RRT-28R  | 563   | Difetto4       | 65%   |
| RRT-26R  | 1029  | Difetto4       | 52%   |

Clean (balanced) sources: RRT-12R (~50/50 N/D2), RRT-102R (all 4 classes),
RRT-29R (~even N/D2/D4).

Skewed sources account for ~36% of train images.

## Leakage through sources in val (critical for interpretation)

RIAWELC's pre-made splits are **per-image**, not per-source. The same source
(e.g. RRT-13R) appears in both train and val. Consequence:

- Val accuracy is **optimistic** — model can recognize source-specific patterns
  rather than defect morphology.
- This is **not** a data bug to fix; it is how the published benchmark is built.

### Action plan
1. **Primary metric**: original val split (comparable to published RIAWELC results).
2. **Secondary metric (honest generalization)**: GroupKFold by source prefix —
   entire sources held out from train (to be implemented in M2, not now).
3. Report both numbers in the write-up, explicitly noting the gap.
