"""Self-training with pseudo-labels, done inside each CV fold so the validation fold never leaks.

The 1st- and 5th-place solutions added their most confident test predictions back as labeled training rows
(+~0.0005 AUC). Doing it with predictions from a model trained on *all* training rows would leak the validation
fold's labels into its own training data. Here every fold does it on its own:

1. fit on the fold's training rows and predict the pool (the real test rows);
2. label the `n_pos` highest-scored pool rows 1 and the `n_neg` lowest-scored 0;
3. refit on training rows + pseudo-labeled rows and predict validation and test.
"""
from __future__ import annotations

import numpy as np


def select_pseudo_labels(scores: np.ndarray, pool_mask: np.ndarray, n_pos: int, n_neg: int
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the most confident positives and negatives among rows where pool_mask is True."""
    cand = np.flatnonzero(pool_mask)
    order = cand[np.argsort(scores[cand], kind="stable")]
    return order[-n_pos:], order[:n_neg]


def self_training(fit_predict, X_pool: np.ndarray, pool_mask: np.ndarray, n_pos: int, n_neg: int):
    """Wrap a fit_predict function (see src.cv.run_cv) with one round of in-fold pseudo-labeling."""
    def wrapped(X_tr, y_tr, X_va, y_va, X_te):
        _, pool_scores, _ = fit_predict(X_tr, y_tr, X_va, y_va, X_pool)
        pos, neg = select_pseudo_labels(pool_scores, pool_mask, n_pos, n_neg)
        X2 = np.vstack([X_tr, X_pool[pos], X_pool[neg]])
        y2 = np.concatenate([y_tr, np.ones(len(pos), dtype=y_tr.dtype), np.zeros(len(neg), dtype=y_tr.dtype)])
        va, te, info = fit_predict(X2, y2, X_va, y_va, X_te)
        return va, te, {**info, "pseudo_labels": len(pos) + len(neg)}
    return wrapped
