""""Long" (unpivoted) LightGBM, the core model of the 2nd- and 4th-place Santander solutions.

The wide table (customers x 200 features) is unpivoted into one row per (customer, feature):

    value    the feature's value, standardized per feature and sign-flipped so that larger always means
             "more likely positive" (flip decided by the feature's AUC on the training rows)
    count    how often that value occurs in its column (train + real test)
    feature  the feature's index, as a categorical column

One LightGBM learns P(target | value, count, feature) from all 200 x n rows. Because every row holds a single
feature, the trees cannot learn spurious interactions *between* features: the model is forced into the
per-feature structure the EDA found. The per-customer score combines the 200 per-feature predictions as a
product of odds, i.e. the sum of their logits (the Naive Bayes combination rule for conditionally independent
features).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def fit_orientation(X_raw: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-feature mean, std and sign (+1 or -1) from training rows; sign = -1 if the feature's AUC < 0.5."""
    mean = X_raw.mean(axis=0)
    std = X_raw.std(axis=0) + EPS
    sign = np.array([1.0 if roc_auc_score(y, X_raw[:, k]) >= 0.5 else -1.0 for k in range(X_raw.shape[1])])
    return mean.astype(np.float32), std.astype(np.float32), sign.astype(np.float32)


def to_long(X_raw: np.ndarray, extras: np.ndarray, mean, std, sign) -> np.ndarray:
    """Wide -> long. X_raw is (n, F); extras is (n, k*F): k per-feature blocks such as counts.

    Returns an (n*F, 2 + k) matrix [value, extra_1 .. extra_k, feature]; row i*F + f is customer i, feature f.
    """
    n, F = X_raw.shape
    value = ((X_raw - mean) / std * sign).astype(np.float32)
    feature = np.broadcast_to(np.arange(F, dtype=np.float32), (n, F))
    k = extras.shape[1] // F
    blocks = [extras[:, j * F:(j + 1) * F].astype(np.float32).reshape(-1) for j in range(k)]
    return np.column_stack([value.reshape(-1), *blocks, feature.reshape(-1)])


def per_feature_logits(long_pred: np.ndarray, n_features: int) -> np.ndarray:
    """(n*F,) per-row probabilities -> (n, F) per-feature log-odds."""
    p = np.clip(long_pred.reshape(-1, n_features), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def aggregate(long_pred: np.ndarray, n_features: int) -> np.ndarray:
    """Per-customer score: sum over features of logit(p) (= log of the product of odds)."""
    return per_feature_logits(long_pred, n_features).sum(axis=1)


def long_lgb_fit_predict(n_features: int, params: dict, num_boost_round: int = 20_000, patience: int = 200,
                         eval_every: int = 1):
    """fit_predict for src.cv.run_cv. Inputs are wide [raw | extra blocks] matrices (n, (1 + k) F), e.g. [raw | counts].

    Early stopping uses the *aggregated* per-customer validation AUC, the quantity that matters, not the
    per-row AUC (which is only ~0.53 because a single feature says little).
    """
    F = n_features

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        raw_tr = X_tr[:, :F]
        mean, std, sign = fit_orientation(raw_tr, y_tr)
        L_tr = to_long(raw_tr, X_tr[:, F:], mean, std, sign)
        L_va = to_long(X_va[:, :F], X_va[:, F:], mean, std, sign)
        cat = [L_tr.shape[1] - 1]                                   # the feature-id column is last
        y_long_tr = np.repeat(np.asarray(y_tr, dtype=np.float32), F)
        y_long_va = np.repeat(np.asarray(y_va, dtype=np.float32), F)

        dtr = lgb.Dataset(L_tr, y_long_tr, categorical_feature=cat, free_raw_data=True)
        dva = lgb.Dataset(L_va, y_long_va, categorical_feature=cat, reference=dtr)

        def agg_auc(preds, data):
            return "agg_auc", roc_auc_score(y_va, aggregate(preds, F)), True

        booster = lgb.train({**params, "metric": "None"}, dtr, num_boost_round, valid_sets=[dva],
                            feval=agg_auc,
                            callbacks=[lgb.early_stopping(patience, verbose=False)])
        it = booster.best_iteration
        va_score = aggregate(booster.predict(L_va, num_iteration=it), F)
        te_score = np.zeros(len(X_te))
        for i in range(0, len(X_te), 20_000):                    # predict test in chunks to bound memory
            part = X_te[i:i + 20_000]
            te_score[i:i + 20_000] = aggregate(
                booster.predict(to_long(part[:, :F], part[:, F:], mean, std, sign), num_iteration=it), F)
        return va_score, te_score, {"trees": it, "flipped": int((sign < 0).sum())}

    return fit_predict


def long_xgb_fit_predict(n_features: int, params: dict, num_boost_round: int = 20_000, patience: int = 200,
                         device: str = "cpu", per_feature: list | None = None):
    """Same model with XGBoost, which runs on a GPU (`device="cuda"`); the pip LightGBM build is CPU-only.

    The feature id is a native categorical column. Early stopping again uses the aggregated validation AUC.
    If `per_feature` is a list, each fold appends {"va": (n_va, F), "te": (n_te, F)} float16 per-feature
    log-odds, so the 200 terms can later be combined with learned weights instead of a plain sum.
    """
    import xgboost as xgb

    F = n_features

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        raw_tr = X_tr[:, :F]
        mean, std, sign = fit_orientation(raw_tr, y_tr)
        L_tr = to_long(raw_tr, X_tr[:, F:], mean, std, sign)
        L_va = to_long(X_va[:, :F], X_va[:, F:], mean, std, sign)
        types = ["q"] * (L_tr.shape[1] - 1) + ["c"]                # the feature-id column is last
        dtr = xgb.QuantileDMatrix(L_tr, np.repeat(np.asarray(y_tr, np.float32), F), feature_types=types,
                                  enable_categorical=True)
        dva = xgb.QuantileDMatrix(L_va, np.repeat(np.asarray(y_va, np.float32), F), feature_types=types,
                                  enable_categorical=True, ref=dtr)
        del L_tr

        def agg_auc(predt, dmat):
            p = predt if (predt.min() >= 0 and predt.max() <= 1) else 1 / (1 + np.exp(-predt))
            return "agg_auc", roc_auc_score(y_va, aggregate(p, F))

        booster = xgb.train({**params, "objective": "binary:logistic", "tree_method": "hist", "device": device,
                             "disable_default_eval_metric": 1},
                            dtr, num_boost_round, evals=[(dva, "valid")], custom_metric=agg_auc, maximize=True,
                            early_stopping_rounds=patience, verbose_eval=False)
        rng = (0, booster.best_iteration + 1)

        def predict(L):
            return booster.predict(xgb.DMatrix(L, feature_types=types, enable_categorical=True), iteration_range=rng)

        va_terms = per_feature_logits(predict(L_va), F)
        te_terms = np.zeros((len(X_te), F), dtype=np.float32)
        for i in range(0, len(X_te), 20_000):
            part = X_te[i:i + 20_000]
            te_terms[i:i + 20_000] = per_feature_logits(
                predict(to_long(part[:, :F], part[:, F:], mean, std, sign)), F)
        if per_feature is not None:
            per_feature.append({"va": va_terms.astype(np.float16), "te": te_terms.astype(np.float16)})
        return (va_terms.sum(axis=1), te_terms.sum(axis=1),
                {"trees": booster.best_iteration + 1, "flipped": int((sign < 0).sum())})

    return fit_predict
