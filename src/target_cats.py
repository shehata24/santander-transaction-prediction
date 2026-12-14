"""Target-based value categories (the 1st-place "has one" features), computed without leakage.

For every cell (customer i, feature k) the category says what the *other* labelled rows holding the same value
look like:

    0  the value is unique in train + real test (count == 1)
    1  the value repeats, but no labelled reference row holds it (it only appears in test or held-out rows)
    2  every labelled reference row holding it is positive
    3  every labelled reference row holding it is negative
    4  labelled reference rows holding it are both positive and negative

These use the target, so they must never see the row's own label. Leave-one-out encoding (excluding only the row
itself) leaks in a subtle way: for a value held by exactly two rows with labels 1 and 0, the positive row sees
"negative only" and the negative row "positive only", so the feature becomes anti-correlated with the row's own
label on training data but not on validation data. Instead, training rows are encoded with *inner folds* (their
categories come from the other inner folds only), and validation/test rows from all of the fold's training rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

N_CATEGORIES = 5


def value_target_categories(raw_ref: np.ndarray, y_ref: np.ndarray, raw_q: np.ndarray, counts_q: np.ndarray
                            ) -> np.ndarray:
    """Categories (0-4) for query rows, using the labelled reference rows. Query and reference must be disjoint."""
    y_ref = np.asarray(y_ref)
    out = np.empty(raw_q.shape, dtype=np.int8)
    for k in range(raw_q.shape[1]):
        pos = pd.Series(raw_ref[y_ref == 1, k]).value_counts()
        neg = pd.Series(raw_ref[y_ref == 0, k]).value_counts()
        q = pd.Series(raw_q[:, k])
        p = q.map(pos).fillna(0).to_numpy()
        n = q.map(neg).fillna(0).to_numpy()
        cat = np.full(len(q), 4, dtype=np.int8)
        cat[(p > 0) & (n == 0)] = 2
        cat[(p == 0) & (n > 0)] = 3
        cat[(p == 0) & (n == 0)] = 1
        cat[counts_q[:, k] <= 1] = 0
        out[:, k] = cat
    return out


def one_hot_blocks(cats: np.ndarray) -> np.ndarray:
    """(n, F) categories -> (n, 5F) indicator blocks [cat==0 | cat==1 | ... | cat==4] (for the neural network)."""
    return np.hstack([(cats == c).astype(np.float32) for c in range(N_CATEGORIES)])


def with_target_categories(fit_predict, n_features: int, inner_splits: int = 5, seed: int = 0,
                           one_hot: bool = False):
    """Wrap a fit_predict whose inputs start with [raw | counts] blocks: append the category block(s), leak-free."""
    F = n_features

    def encode(cats):
        return one_hot_blocks(cats) if one_hot else cats.astype(np.float32)

    def wrapped(X_tr, y_tr, X_va, y_va, X_te):
        raw_tr, cnt_tr = X_tr[:, :F], X_tr[:, F:2 * F]
        cat_tr = np.empty((len(X_tr), F), dtype=np.int8)
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        for a, b in inner.split(np.zeros(len(y_tr)), y_tr):
            cat_tr[b] = value_target_categories(raw_tr[a], y_tr[a], raw_tr[b], cnt_tr[b])
        cat_va = value_target_categories(raw_tr, y_tr, X_va[:, :F], X_va[:, F:2 * F])
        cat_te = value_target_categories(raw_tr, y_tr, X_te[:, :F], X_te[:, F:2 * F])
        va, te, info = fit_predict(np.hstack([X_tr, encode(cat_tr)]), y_tr,
                                   np.hstack([X_va, encode(cat_va)]), y_va,
                                   np.hstack([X_te, encode(cat_te)]))
        return va, te, {**info, "target_cats": "one-hot" if one_hot else "code"}

    return wrapped
