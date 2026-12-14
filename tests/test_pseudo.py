import numpy as np

from src.cv import make_folds, run_cv
from src.pseudo import select_pseudo_labels, self_training


def test_select_only_from_pool_and_extremes():
    scores = np.array([0.9, 0.1, 0.8, 0.95, 0.05, 0.5])
    pool = np.array([True, True, True, False, False, True])   # rows 3 and 4 are not eligible
    pos, neg = select_pseudo_labels(scores, pool, n_pos=2, n_neg=1)
    assert sorted(pos.tolist()) == [0, 2] and neg.tolist() == [1]


def test_self_training_refits_with_pseudo_rows_and_never_touches_validation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] > 0.5).astype(int)
    X_pool = rng.normal(size=(100, 2))
    calls = []

    def fp(X_tr, y_tr, X_va, y_va, X_te):
        calls.append((len(X_tr), len(X_va), len(X_te)))
        return X_va[:, 0], X_te[:, 0], {}

    wrapped = self_training(fp, X_pool, np.ones(100, bool), n_pos=5, n_neg=7)
    res = run_cv("st", wrapped, X, y, X_pool, make_folds(y, 3), verbose=False)
    first, second = calls[0], calls[1]
    assert second[0] == first[0] + 12                  # 12 pseudo rows added to training
    assert first[1] == second[1]                       # validation part unchanged
    assert all(info["pseudo_labels"] == 12 for info in res.fold_info)
