import numpy as np

from src.cv import make_folds, run_cv
from src.long_model import aggregate, fit_orientation, long_lgb_fit_predict, to_long


def test_orientation_flips_negatively_related_features():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.3).astype(int)
    X = np.column_stack([y + rng.normal(size=2000), -y + rng.normal(size=2000)])
    mean, std, sign = fit_orientation(X, y)
    assert sign.tolist() == [1.0, -1.0]
    np.testing.assert_allclose(mean, X.mean(0), rtol=1e-5)


def test_to_long_layout_is_customer_major():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    C = np.array([[5, 6], [7, 8]])
    L = to_long(X, C, mean=np.zeros(2), std=np.ones(2), sign=np.array([1.0, -1.0]))
    assert L.shape == (4, 3)
    assert L[:, 0].tolist() == [1.0, -2.0, 3.0, -4.0]        # sign applied per feature
    assert L[:, 1].tolist() == [5, 6, 7, 8]
    assert L[:, 2].tolist() == [0, 1, 0, 1]                  # feature id


def test_to_long_with_several_extra_blocks():
    X = np.array([[1.0, 2.0]])
    extras = np.array([[5, 6, 50, 60]])                      # two blocks: counts and rounded counts
    L = to_long(X, extras, mean=np.zeros(2), std=np.ones(2), sign=np.ones(2))
    assert L.shape == (2, 4)
    assert L[:, 1].tolist() == [5, 6] and L[:, 2].tolist() == [50, 60] and L[:, 3].tolist() == [0, 1]


def test_aggregate_sums_logits_per_customer():
    p = np.array([0.5, 0.5, 0.8, 0.2])
    s = aggregate(p, n_features=2)
    np.testing.assert_allclose(s, [0.0, 0.0], atol=1e-9)    # logit(.8) + logit(.2) = 0


def test_long_model_learns_additive_signal():
    rng = np.random.default_rng(1)
    n, F = 3000, 5
    y = (rng.random(n) < 0.2).astype(int)
    X = rng.normal(size=(n, F)) + 0.6 * y[:, None] * np.array([1, -1, 1, 0, 0])
    counts = np.ones((n, F))
    Xw = np.hstack([X, counts])
    params = {"objective": "binary", "learning_rate": 0.1, "num_leaves": 8, "min_data_in_leaf": 20,
              "verbose": -1, "num_threads": 2, "seed": 0}
    res = run_cv("long", long_lgb_fit_predict(F, params, num_boost_round=300, patience=30), Xw, y, Xw[:10],
                 make_folds(y, 3), verbose=False)
    # Bayes-optimal AUC here: 3 features shifted by 0.6 SD -> Phi(0.6 * sqrt(3) / sqrt(2)) ~ 0.77
    assert res.oof_auc > 0.74
    assert all(info["flipped"] >= 1 for info in res.fold_info)   # feature 1 is negatively related


def test_long_xgb_learns_additive_signal():
    from src.long_model import long_xgb_fit_predict
    rng = np.random.default_rng(1)
    n, F = 3000, 5
    y = (rng.random(n) < 0.2).astype(int)
    X = rng.normal(size=(n, F)) + 0.6 * y[:, None] * np.array([1, -1, 1, 0, 0])
    Xw = np.hstack([X, np.ones((n, F))])
    params = {"eta": 0.1, "max_depth": 3, "min_child_weight": 5, "nthread": 2, "seed": 0}
    res = run_cv("long_xgb", long_xgb_fit_predict(F, params, num_boost_round=300, patience=30), Xw, y, Xw[:10],
                 make_folds(y, 3), verbose=False)
    assert res.oof_auc > 0.74                                    # Bayes-optimal ~0.77, as above
