"""Stratified K-fold cross-validation with out-of-fold (OOF) and averaged test predictions.

Every model in the project goes through `run_cv` with the same folds, so their scores are
directly comparable and their OOF predictions can be blended later.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

N_SPLITS = 5
SEED = 42

# fit_predict(X_train, y_train, X_valid, y_valid, X_test) -> (valid_pred, test_pred, info)
FitPredict = Callable[..., tuple[np.ndarray, np.ndarray, dict]]


def make_folds(y, n_splits: int = N_SPLITS, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffled, stratified folds: each keeps the overall positive rate. Fixed seed = same folds for every model."""
    y = np.asarray(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


@dataclass
class CVResult:
    name: str
    oof: np.ndarray
    test_pred: np.ndarray
    fold_auc: list[float]
    seconds: float
    fold_info: list[dict] = field(default_factory=list)
    y: np.ndarray | None = field(default=None, repr=False)

    @property
    def oof_auc(self) -> float:
        return roc_auc_score(self.y, self.oof)

    def summary(self) -> dict:
        return {
            "model": self.name,
            "OOF AUC": self.oof_auc,
            "fold AUC mean": float(np.mean(self.fold_auc)),
            "fold AUC std": float(np.std(self.fold_auc)),
            "seconds": self.seconds,
        }

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / f"{self.name}_oof.npy", self.oof)
        np.save(out / f"{self.name}_test.npy", self.test_pred)


def run_cv(name: str, fit_predict: FitPredict, X, y, X_test, folds, verbose: bool = True) -> CVResult:
    """Train one model per fold; collect OOF predictions and the fold-averaged test prediction.

    Anything the model learns from data (scalers, encoders, early stopping) must happen inside
    `fit_predict`, on that fold's training part only, so validation rows never leak into training.
    """
    X, X_test, y = np.asarray(X), np.asarray(X_test), np.asarray(y)
    oof = np.zeros(len(y), dtype=float)
    test_pred = np.zeros(len(X_test), dtype=float)
    fold_auc, fold_info = [], []
    start = time.perf_counter()
    for k, (tr, va) in enumerate(folds):
        va_pred, te_pred, info = fit_predict(X[tr], y[tr], X[va], y[va], X_test)
        oof[va] = va_pred
        test_pred += te_pred / len(folds)
        auc = roc_auc_score(y[va], va_pred)
        fold_auc.append(auc)
        fold_info.append(info)
        if verbose:
            extra = "".join(f"  {k_}={v}" for k_, v in info.items())
            print(f"[{name}] fold {k + 1}/{len(folds)}  AUC={auc:.5f}{extra}")
    result = CVResult(name, oof, test_pred, fold_auc, time.perf_counter() - start, fold_info, y)
    if verbose:
        print(f"[{name}] OOF AUC={result.oof_auc:.5f}  "
              f"(folds {np.mean(fold_auc):.5f} ± {np.std(fold_auc):.5f}, {result.seconds:.0f}s)")
    return result


def sklearn_fit_predict(estimator) -> FitPredict:
    """Wrap a scikit-learn classifier (or Pipeline) as a fit_predict function; a fresh clone per fold."""
    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        model = clone(estimator).fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1], {}
    return fit_predict
