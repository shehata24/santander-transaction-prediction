import numpy as np

from src.cv import make_folds, run_cv
from src.target_cats import one_hot_blocks, value_target_categories, with_target_categories


def test_categories_follow_the_definition():
    raw_ref = np.array([[1.0], [1.0], [2.0], [3.0], [3.0]])
    y_ref = np.array([1, 1, 0, 1, 0])
    raw_q = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    counts_q = np.array([[3], [2], [3], [2], [1]])
    cats = value_target_categories(raw_ref, y_ref, raw_q, counts_q)[:, 0].tolist()
    #           1.0: only pos  2.0: only neg  3.0: mixed  4.0: unseen in ref  5.0: unique overall
    assert cats == [2, 3, 4, 1, 0]


def test_one_hot_blocks_layout():
    cats = np.array([[0, 4], [2, 2]])
    oh = one_hot_blocks(cats)
    assert oh.shape == (2, 10)
    assert oh[0].tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]   # block c holds (cat == c) for both features


def test_training_rows_never_see_their_own_label():
    """Each value appears exactly once in train: a leak-free encoding can never say 'only pos/neg' for train rows."""
    rng = np.random.default_rng(0)
    n, F = 400, 3
    raw = rng.permutation(n * F).reshape(n, F).astype(float)        # every value unique within train
    counts = np.full((n, F), 2.0)                                    # ...but repeats overall (e.g. in test)
    y = (rng.random(n) < 0.3).astype(int)
    seen = []

    def fp(X_tr, y_tr, X_va, y_va, X_te):
        seen.append(X_tr[:, 2 * F:])                                 # the appended category block
        return np.zeros(len(X_va)), np.zeros(len(X_te)), {}

    run_cv("tc", with_target_categories(fp, F), np.hstack([raw, counts]), y, np.hstack([raw[:5], counts[:5]]),
           make_folds(y, 3), verbose=False)
    for block in seen:
        assert set(np.unique(block)) == {1.0}                        # 'repeats, but no labelled reference row'


def test_signal_is_learnable_on_validation_rows():
    """Values shared between rows carry the label: validation categories must reflect training labels."""
    rng = np.random.default_rng(1)
    n = 2000
    y = (rng.random(n) < 0.5).astype(int)
    raw = np.where(y == 1, rng.integers(0, 50, n), rng.integers(50, 100, n)).astype(float)[:, None]
    counts = np.full((n, 1), 5.0)
    captured = {}

    def fp(X_tr, y_tr, X_va, y_va, X_te):
        captured.setdefault("va", []).append((X_va[:, 2], y_va))
        return X_va[:, 2], np.zeros(len(X_te)), {}

    run_cv("tc2", with_target_categories(fp, 1), np.hstack([raw, counts]), y, np.hstack([raw[:5], counts[:5]]),
           make_folds(y, 3), verbose=False)
    for cats, yv in captured["va"]:
        assert np.all(cats[yv == 1] == 2) and np.all(cats[yv == 0] == 3)
