"""Within-class shuffle augmentation.

Because the 200 features are (practically) independent given the class (EDA section 5.3), a new, realistic row of
class c can be made by taking each feature's value from a *different* random row of class c. This multiplies the
training data without inventing values. It is only valid when features are independent; on ordinary tabular data it
would destroy the relationships between features.

Each feature may span several columns (here: raw value, count, not-unique value). Those columns are moved together
with one permutation, so a value always keeps its own count.
"""
from __future__ import annotations

import numpy as np


def feature_groups(n_features: int, n_blocks: int) -> list[np.ndarray]:
    """Column indices per feature when the matrix is [block_0 | block_1 | ...], each block n_features wide."""
    return [np.arange(n_blocks) * n_features + k for k in range(n_features)]


def shuffle_augment(X: np.ndarray, y: np.ndarray, groups: list[np.ndarray], pos_copies: int, neg_copies: int,
                    seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return X, y plus `pos_copies` shuffled copies of the positive rows and `neg_copies` of the negative rows."""
    rng = np.random.default_rng(seed)
    X, y = np.asarray(X), np.asarray(y)
    parts_X, parts_y = [X], [y]
    for cls, copies in ((1, pos_copies), (0, neg_copies)):
        block = X[y == cls]
        for _ in range(copies):
            new = np.empty_like(block)
            for cols in groups:
                new[:, cols] = block[rng.permutation(len(block))][:, cols]
            parts_X.append(new)
            parts_y.append(np.full(len(block), cls, dtype=y.dtype))
    return np.vstack(parts_X), np.concatenate(parts_y)
