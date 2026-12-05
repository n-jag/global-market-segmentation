"""Model zoo, leakage-safe pipelines and grouped cross-validation.

Design rules that fix the problems of the original dissertation code
--------------------------------------------------------------------
1. Splits are **grouped by customer** (``StratifiedGroupKFold``): no customer - and therefore
   no order of that customer - is ever in both the training and the test side.
2. Every data-dependent step (scaling, TF-IDF, SVD, PCA, SMOTE) lives **inside** a Pipeline
   and is fitted on the training fold only.
3. SMOTE is applied via ``imblearn.pipeline.Pipeline`` so it never touches validation folds.
4. Model selection uses threshold-free metrics that are meaningful under class imbalance
   (PR-AUC / ROC-AUC / balanced accuracy / MCC) rather than plain accuracy.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .config import RANDOM_STATE
from .features import ORDER_CODES_FEATURE, ORDER_NUMERIC_FEATURES, ORDER_TEXT_FEATURE

warnings.filterwarnings("ignore", category=UserWarning)

N_JOBS = 2


class BalancedGradientBoosting(GradientBoostingClassifier):
    """sklearn's GradientBoostingClassifier has no ``class_weight``; this adds balanced sample weights."""

    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight)


# --------------------------------------------------------------------------- preprocessing
def make_preprocessor(text_mode: str = "sparse", scale: bool = False, svd_components: int = 30,
                      pca_variance: float | None = None) -> ColumnTransformer:
    """Numeric basket features + an optional representation of *which products* are in the basket.

    text_mode
        ``"none"``   numeric features only
        ``"svd"``    TF-IDF of product names -> TruncatedSVD (dense, compact; for models without sparse support)
        ``"sparse"`` TF-IDF of product codes + names (high-dimensional, sparse; keeps item-level signal)
    ``scale=True`` applies log1p + standardisation (needed by linear models / PCA);
    tree ensembles are invariant to monotone transforms so they skip it.
    ``pca_variance`` adds a PCA step *after scaling* (only used in the PCA ablation).
    All of this is fitted on the training fold only because it lives inside a Pipeline.
    """
    if scale:
        steps = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                 ("scale", StandardScaler())]
        if pca_variance:
            steps.append(("pca", PCA(n_components=pca_variance, random_state=RANDOM_STATE)))
        num_pipe: object = Pipeline(steps)
    else:
        num_pipe = "passthrough"
    transformers = [("num", num_pipe, ORDER_NUMERIC_FEATURES)]
    if text_mode == "svd":
        transformers.append(("text", Pipeline([
            ("tfidf", TfidfVectorizer(min_df=5, max_features=3000, sublinear_tf=True)),
            ("svd", TruncatedSVD(n_components=svd_components, random_state=RANDOM_STATE)),
        ]), ORDER_TEXT_FEATURE))
    elif text_mode == "sparse":
        transformers.append(("codes", TfidfVectorizer(min_df=15, max_features=1200, token_pattern=r"\S+",
                                                      lowercase=False, sublinear_tf=True), ORDER_CODES_FEATURE))
        transformers.append(("words", TfidfVectorizer(min_df=15, max_features=500, sublinear_tf=True,
                                                      token_pattern=r"[a-z]{3,}"), ORDER_TEXT_FEATURE))
    elif text_mode != "none":
        raise ValueError(text_mode)
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


# --------------------------------------------------------------------------- model zoo
def make_classifier(name: str, pos_weight: float = 1.0, imbalance: str = "class_weight"):
    """Return an *unfitted* classifier. ``imbalance`` in {'none','class_weight','smote'}."""
    cw = "balanced" if imbalance == "class_weight" else None
    spw = pos_weight if imbalance == "class_weight" else 1.0
    rs = RANDOM_STATE
    if name == "Dummy (prior)":
        return DummyClassifier(strategy="prior")
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight=cw, C=1.0, random_state=rs)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=N_JOBS,
                                      class_weight="balanced_subsample" if cw else None, random_state=rs)
    if name == "Extra Trees":
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=N_JOBS,
                                    class_weight="balanced_subsample" if cw else None, random_state=rs)
    if name == "Gradient Boosting":
        cls = BalancedGradientBoosting if cw else GradientBoostingClassifier
        return cls(n_estimators=200, learning_rate=0.1, max_depth=3, subsample=0.8, random_state=rs)
    if name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight=cw, random_state=rs)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=spw, tree_method="hist",
                             eval_metric="logloss", n_jobs=N_JOBS, random_state=rs, verbosity=0)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, class_weight=cw, n_jobs=N_JOBS,
                              random_state=rs, verbose=-1)
    raise ValueError(f"unknown model {name!r}")


MODEL_NAMES = ["Dummy (prior)", "Logistic Regression", "Random Forest", "Extra Trees",
               "Gradient Boosting", "HistGradientBoosting", "XGBoost", "LightGBM"]
LINEAR_MODELS = {"Logistic Regression"}


SPARSE_UNSUPPORTED = {"HistGradientBoosting", "Gradient Boosting"}  # dense-only (or too slow on 1.7k sparse cols) -> SVD text features


def make_pipeline(name: str, imbalance: str = "class_weight", pos_weight: float = 1.0,
                  text_mode: str | None = None, pca_variance: float | None = None):
    """Full leakage-safe pipeline: preprocessing -> (optional SMOTE) -> classifier."""
    if text_mode is None:
        text_mode = "svd" if name in SPARSE_UNSUPPORTED else "sparse"
    if name == "Dummy (prior)":
        text_mode = "none"
    if pca_variance is not None:
        text_mode = "none"  # PCA ablation is on the dense numeric block only
    scale = name in LINEAR_MODELS or pca_variance is not None
    prep = make_preprocessor(text_mode=text_mode, scale=scale, pca_variance=pca_variance)
    clf = make_classifier(name, pos_weight=pos_weight, imbalance=imbalance)
    if imbalance == "smote":
        return ImbPipeline([("prep", prep), ("smote", SMOTE(random_state=RANDOM_STATE)), ("clf", clf)])
    return Pipeline([("prep", prep), ("clf", clf)])


def positive_weight(y) -> float:
    y = np.asarray(y)
    return float((y == 0).sum() / max((y == 1).sum(), 1))


# --------------------------------------------------------------------------- CV utilities
def grouped_cv(n_splits: int = 5, seed: int = RANDOM_STATE) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def grouped_holdout(y, groups, test_fold: int = 0, n_splits: int = 5, seed: int = RANDOM_STATE):
    """A single stratified, customer-disjoint hold-out split (~1/n_splits of customers)."""
    cv = grouped_cv(n_splits, seed)
    dummy_X = np.zeros(len(y))
    for i, (tr, te) in enumerate(cv.split(dummy_X, y, groups)):
        if i == test_fold:
            return tr, te
    raise RuntimeError


SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "balanced_acc": "balanced_accuracy",
    "f1_row": "f1",
    "precision_row": "precision",
    "recall_row": "recall",
    "accuracy": "accuracy",
}


def cv_scores(estimator, X: pd.DataFrame, y, groups, n_splits: int = 5) -> dict:
    """Grouped 5-fold CV -> mean/sd for each metric (+ fit time)."""
    res = cross_validate(estimator, X, y, groups=groups, cv=grouped_cv(n_splits), scoring=SCORING,
                         n_jobs=1, error_score="raise")
    out = {}
    for k in SCORING:
        v = res[f"test_{k}"]
        out[f"{k}_mean"], out[f"{k}_sd"] = float(np.mean(v)), float(np.std(v))
    out["fit_time_s"] = float(np.mean(res["fit_time"]))
    return out


def threshold_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """All headline metrics at a given probability threshold."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_acc": balanced_accuracy_score(y_true, pred),
        "precision_row": precision_score(y_true, pred, zero_division=0),
        "recall_row": recall_score(y_true, pred, zero_division=0),
        "f1_row": f1_score(y_true, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Threshold maximising F1 for the positive (ROW) class, chosen on *training* predictions only."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


# --------------------------------------------------------------------------- tuning spaces
def search_space(name: str) -> dict:
    """RandomizedSearchCV distributions (keys are pipeline-prefixed with ``clf__``)."""
    from scipy.stats import loguniform, randint, uniform

    if name == "Random Forest":
        return {"clf__n_estimators": randint(200, 600), "clf__max_depth": [None, 8, 12, 20],
                "clf__min_samples_leaf": randint(1, 8), "clf__max_features": ["sqrt", "log2", 0.3, 0.5]}
    if name == "Gradient Boosting":
        return {"clf__n_estimators": randint(100, 300), "clf__learning_rate": loguniform(0.03, 0.2),
                "clf__max_depth": randint(2, 5), "clf__subsample": uniform(0.6, 0.4),
                "clf__min_samples_leaf": randint(1, 20)}
    if name == "HistGradientBoosting":
        return {"clf__max_iter": randint(150, 500), "clf__learning_rate": loguniform(0.02, 0.2),
                "clf__max_leaf_nodes": randint(8, 64), "clf__min_samples_leaf": randint(10, 60),
                "clf__l2_regularization": loguniform(1e-3, 10)}
    if name == "XGBoost":
        return {"clf__n_estimators": randint(150, 600), "clf__learning_rate": loguniform(0.02, 0.2),
                "clf__max_depth": randint(3, 9), "clf__subsample": uniform(0.6, 0.4),
                "clf__colsample_bytree": uniform(0.5, 0.5), "clf__min_child_weight": randint(1, 10),
                "clf__reg_lambda": loguniform(0.1, 20), "clf__gamma": uniform(0, 2)}
    if name == "LightGBM":
        return {"clf__n_estimators": randint(150, 600), "clf__learning_rate": loguniform(0.02, 0.2),
                "clf__num_leaves": randint(8, 64), "clf__min_child_samples": randint(10, 60),
                "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
                "clf__reg_lambda": loguniform(0.1, 20)}
    raise ValueError(name)


def make_voting(estimators: dict[str, Pipeline]) -> VotingClassifier:
    """Soft-voting ensemble of already-built pipelines."""
    return VotingClassifier(list(estimators.items()), voting="soft", n_jobs=1)


# --------------------------------------------------------------------------- out-of-fold predictions
def oof_proba(estimator, X: pd.DataFrame, y, groups, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold P(ROW) using customer-grouped stratified folds (each row predicted by a model that never saw its customer)."""
    from sklearn.model_selection import cross_val_predict

    return cross_val_predict(estimator, X, y, groups=groups, cv=grouped_cv(n_splits), method="predict_proba", n_jobs=1)[:, 1]


def tune(name: str, X: pd.DataFrame, y, groups, n_iter: int = 10, n_splits: int = 3, imbalance: str = "class_weight"):
    """RandomizedSearchCV with customer-grouped folds, scored on PR-AUC. Returns the fitted search object."""
    from sklearn.model_selection import RandomizedSearchCV

    pipe = make_pipeline(name, imbalance=imbalance, pos_weight=positive_weight(y))
    search = RandomizedSearchCV(pipe, search_space(name), n_iter=n_iter, cv=grouped_cv(n_splits), scoring="average_precision",
                                n_jobs=1, random_state=RANDOM_STATE, refit=True, error_score="raise")
    search.fit(X, y, groups=groups)
    return search
