"""Write Kaggle submission files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def write_submission(ids, predictions, path: str | Path) -> Path:
    """Save an `ID_code,target` CSV in the format Kaggle expects (one row per test customer)."""
    ids, predictions = np.asarray(ids), np.asarray(predictions, dtype=float)
    if len(ids) != len(predictions):
        raise ValueError(f"{len(ids)} ids but {len(predictions)} predictions")
    if not np.isfinite(predictions).all():
        raise ValueError("predictions contain NaN or inf")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ID_code": ids, "target": predictions}).to_csv(path, index=False)
    return path
