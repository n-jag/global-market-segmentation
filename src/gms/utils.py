"""Small helpers: result caching so slow experiments (tuning) are computed once."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import joblib
import pandas as pd

from .config import TABLE_DIR

CACHE_DIR = TABLE_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def cached(name: str, fn: Callable, force: bool = False):
    """Run ``fn()`` once and store the result under reports/tables/_cache; reuse it afterwards.

    Set ``force=True`` (or delete the cache folder) to recompute from scratch.
    """
    path = CACHE_DIR / f"{name}.joblib"
    if path.exists() and not force:
        return joblib.load(path)
    out = fn()
    joblib.dump(out, path)
    return out


def save_table(df: pd.DataFrame, name: str, index: bool = False, float_format: str = "%.4f") -> Path:
    path = TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=index, float_format=float_format)
    return path
