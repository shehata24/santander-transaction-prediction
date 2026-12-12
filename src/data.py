"""Data loading and dataset-specific helpers for the Santander competition."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("SANTANDER_DATA", PROJECT_ROOT / "data"))
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


def load(data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read train.csv and test.csv from `data_dir` (default: $SANTANDER_DATA or ./data)."""
    d = Path(data_dir) if data_dir is not None else DATA_DIR
    return pd.read_csv(d / "train.csv"), pd.read_csv(d / "test.csv")


def feature_columns(df: pd.DataFrame) -> list[str]:
    """The 200 anonymized features, var_0 ... var_199, in file order."""
    return [c for c in df.columns if c.startswith("var_")]


def real_test_mask(test: pd.DataFrame, features: list[str] | None = None) -> np.ndarray:
    """True for test rows that hold at least one value unique in its column.

    The EDA (notebooks/01_eda.ipynb, section 8.1) showed this splits test into 100,000
    real rows and 100,000 synthetic rows whose values are all copied from elsewhere.
    """
    features = features or feature_columns(test)
    values = test[features].to_numpy()
    has_unique = np.zeros(len(test), dtype=bool)
    for j in range(values.shape[1]):
        _, inverse, counts = np.unique(values[:, j], return_inverse=True, return_counts=True)
        has_unique |= counts[inverse] == 1
    return has_unique
