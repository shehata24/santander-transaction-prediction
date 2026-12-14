"""Value-count ("magic") features.

The EDA (section 8) found that how often a value occurs in its column carries signal: rows holding a value that is
unique in its column are more often positive, and the raw value is more predictive among repeated values. These
helpers turn that into features. No target is used, so nothing here can leak labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COUNT_SOURCES = ("train", "train+test", "train+real_test")


def reference_frame(train: pd.DataFrame, test: pd.DataFrame, features: list[str],
                    source: str = "train+real_test", real_mask: np.ndarray | None = None) -> pd.DataFrame:
    """Rows whose values define the counts.

    - "train": training rows only
    - "train+test": training rows plus every test row (the 100k synthetic rows distort the counts)
    - "train+real_test": training rows plus only the real test rows (the correct choice, per EDA section 8.1)
    """
    if source == "train":
        return train[features]
    if source == "train+test":
        return pd.concat([train[features], test[features]], ignore_index=True)
    if source == "train+real_test":
        if real_mask is None:
            raise ValueError("source='train+real_test' needs real_mask")
        return pd.concat([train[features], test.loc[real_mask, features]], ignore_index=True)
    raise ValueError(f"unknown source {source!r}; expected one of {COUNT_SOURCES}")


def count_encode(train: pd.DataFrame, test: pd.DataFrame, features: list[str],
                 source: str = "train+real_test", real_mask: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """For every cell, how many times its value occurs in that column of the reference rows.

    Returns (train_counts, test_counts) as float32 arrays shaped like the feature matrices.
    A value missing from the reference (possible only with source="train") gets count 0.
    """
    ref = reference_frame(train, test, features, source, real_mask)
    tr = np.empty((len(train), len(features)), dtype=np.float32)
    te = np.empty((len(test), len(features)), dtype=np.float32)
    for j, f in enumerate(features):
        vc = ref[f].value_counts()
        tr[:, j] = train[f].map(vc).fillna(0).to_numpy()
        te[:, j] = test[f].map(vc).fillna(0).to_numpy()
    return tr, te


def uniqueness_flags(counts: np.ndarray) -> np.ndarray:
    """1.0 where the cell's value is unique in its column (count <= 1), else 0.0.

    A NaN-free way to give models that cannot handle missing values (logistic regression, Naive Bayes) the same
    "is this value unique?" information that `not_unique` gives LightGBM.
    """
    return (np.asarray(counts) <= 1).astype(np.float32)


def not_unique(raw: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The raw value where it repeats, NaN where it is unique (count <= 1).

    The 1st-place solution replaced unique values with the column mean; NaN does the same job for LightGBM (it
    learns a separate branch for missing values) without inventing a value that occurs elsewhere in the data.
    """
    out = np.asarray(raw, dtype=np.float32).copy()
    out[np.asarray(counts) <= 1] = np.nan
    return out
