"""Guard-rails: identifiers must never be model inputs, and CV folds must be customer-disjoint."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gms.features import ORDER_CODES_FEATURE, ORDER_NUMERIC_FEATURES, ORDER_TEXT_FEATURE
from gms.modeling import grouped_cv, grouped_holdout, make_pipeline

FORBIDDEN = {"TransactionNo", "CustomerNo", "Country", "IsROW", "Date"}


def test_identifiers_not_model_inputs():
    used = set(ORDER_NUMERIC_FEATURES) | {ORDER_TEXT_FEATURE, ORDER_CODES_FEATURE}
    assert not (used & FORBIDDEN)
    for name in ["Logistic Regression", "XGBoost", "LightGBM"]:
        prep = make_pipeline(name).named_steps["prep"]
        cols = {c for _, _, cols in prep.transformers for c in (cols if isinstance(cols, list) else [cols])}
        assert not (cols & FORBIDDEN), name


def _toy(n_cust=200, seed=0):
    rng = np.random.default_rng(seed)
    cust = np.repeat(np.arange(n_cust), rng.integers(1, 6, n_cust))
    y = (rng.random(n_cust) < 0.1).astype(int)[cust]
    return y, cust


def test_cv_folds_are_customer_disjoint():
    y, g = _toy()
    for tr, te in grouped_cv(5).split(np.zeros(len(y)), y, g):
        assert not (set(g[tr]) & set(g[te]))


def test_holdout_is_customer_disjoint_and_stratified():
    y, g = _toy()
    tr, te = grouped_holdout(y, g)
    assert not (set(g[tr]) & set(g[te]))
    assert abs(y[te].mean() - y.mean()) < 0.06
