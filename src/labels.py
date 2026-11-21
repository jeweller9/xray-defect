"""Single source of truth for class labels (A11).

Kept separate from src.eval to avoid pulling sklearn/matplotlib into the
production inference container, which only needs labels.
"""
CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLS = {i: c for i, c in enumerate(CLASSES)}
