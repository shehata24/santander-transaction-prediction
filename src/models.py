"""Model wrappers that plug into src.cv.run_cv."""
from __future__ import annotations

import lightgbm as lgb

LGB_BASE_PARAMS = {
    "objective": "binary", "metric": "auc", "learning_rate": 0.05,
    "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1,
    "min_data_in_leaf": 80, "lambda_l2": 1.0,
    "num_threads": 12, "seed": 42, "verbose": -1,
}


def lgb_fit_predict(params: dict, num_boost_round: int = 20_000, patience: int = 300,
                    importances: list | None = None):
    """LightGBM with early stopping on the fold's validation part.

    If `importances` is a list, each fold's gain importance (one value per column) is appended to it.
    """
    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        dtr = lgb.Dataset(X_tr, y_tr)
        dva = lgb.Dataset(X_va, y_va, reference=dtr)
        booster = lgb.train(params, dtr, num_boost_round, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(patience, verbose=False)])
        it = booster.best_iteration
        if importances is not None:
            importances.append(booster.feature_importance("gain", iteration=it))
        return booster.predict(X_va, num_iteration=it), booster.predict(X_te, num_iteration=it), {"trees": it}
    return fit_predict
