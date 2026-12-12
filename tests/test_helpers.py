import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.cv import make_folds, run_cv, sklearn_fit_predict
from src.data import feature_columns, real_test_mask
from src.submit import write_submission


def test_feature_columns_keeps_only_vars_in_order():
    df = pd.DataFrame(columns=["ID_code", "target", "var_0", "var_1", "var_10"])
    assert feature_columns(df) == ["var_0", "var_1", "var_10"]


def test_real_test_mask_flags_rows_with_a_unique_value():
    test = pd.DataFrame({
        "var_0": [1.0, 1.0, 2.0, 3.0],   # 2.0 and 3.0 are unique -> rows 2, 3 real
        "var_1": [5.0, 6.0, 5.0, 5.0],   # 6.0 is unique -> row 1 real
    })
    # row 0: 1.0 repeats (row 1), 5.0 repeats -> synthetic
    assert real_test_mask(test).tolist() == [False, True, True, True]


def test_folds_are_stratified_and_cover_every_row_once():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.1).astype(int)
    folds = make_folds(y, n_splits=5)
    va_all = np.concatenate([va for _, va in folds])
    assert sorted(va_all.tolist()) == list(range(1000))
    for tr, va in folds:
        assert set(tr).isdisjoint(va)
        assert abs(y[va].mean() - y.mean()) < 0.01


def test_folds_are_reproducible():
    y = np.array([0, 1] * 50)
    a, b = make_folds(y), make_folds(y)
    assert all((x[1] == z[1]).all() for x, z in zip(a, b))


def test_run_cv_oof_predictions_come_from_held_out_models():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 3))
    y = (X[:, 0] + rng.normal(scale=0.5, size=600) > 1).astype(int)
    X_test = rng.normal(size=(50, 3))
    seen = []

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        seen.append(len(X_va))
        return X_va[:, 0], X_te[:, 0], {"n": len(X_tr)}

    res = run_cv("first_column", fit_predict, X, y, X_test, make_folds(y), verbose=False)
    assert sum(seen) == len(y)
    np.testing.assert_allclose(res.oof, X[:, 0])               # each row predicted exactly once
    np.testing.assert_allclose(res.test_pred, X_test[:, 0])    # mean of 5 identical predictions
    assert res.oof_auc == pytest.approx(roc_auc_score(y, X[:, 0]))
    assert len(res.fold_auc) == 5 and res.summary()["model"] == "first_column"


def test_sklearn_wrapper_learns_signal():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(800, 2))
    y = (X[:, 0] > 0.8).astype(int)
    res = run_cv("lr", sklearn_fit_predict(LogisticRegression()), X, y, X[:10], make_folds(y), verbose=False)
    assert res.oof_auc > 0.95


def test_write_submission_round_trips(tmp_path):
    path = write_submission(["test_0", "test_1"], [0.1, 0.9], tmp_path / "sub.csv")
    df = pd.read_csv(path)
    assert df.columns.tolist() == ["ID_code", "target"]
    assert df["target"].tolist() == [0.1, 0.9]


def test_write_submission_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        write_submission(["a"], [0.1, 0.2], tmp_path / "x.csv")
    with pytest.raises(ValueError):
        write_submission(["a"], [np.nan], tmp_path / "y.csv")
