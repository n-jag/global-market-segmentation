"""Evaluation helpers: customer-cluster bootstrap CIs and consistent plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .config import FIG_DIR


def cluster_bootstrap_ci(y_true, proba, groups, metric_fns: dict, n_boot: int = 1000,
                         seed: int = 42, alpha: float = 0.05) -> pd.DataFrame:
    """Percentile CIs from a bootstrap that resamples *customers* (not rows).

    Orders from one customer are correlated, so resampling rows would give intervals that are
    too narrow. We resample customers with replacement and keep all of their orders together.
    """
    rng = np.random.default_rng(seed)
    y_true, proba, groups = map(np.asarray, (y_true, proba, groups))
    idx_by_group = pd.Series(np.arange(len(y_true))).groupby(groups).apply(np.array)
    keys = idx_by_group.index.to_numpy()
    point = {k: f(y_true, proba) for k, f in metric_fns.items()}
    draws = {k: [] for k in metric_fns}
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([idx_by_group.iloc[p] for p in pick])
        if y_true[idx].min() == y_true[idx].max():
            continue
        for k, f in metric_fns.items():
            draws[k].append(f(y_true[idx], proba[idx]))
    rows = []
    for k in metric_fns:
        lo, hi = np.percentile(draws[k], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        rows.append({"metric": k, "estimate": point[k], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def default_metric_fns(threshold: float = 0.5) -> dict:
    from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

    return {
        "roc_auc": roc_auc_score,
        "pr_auc": average_precision_score,
        "f1_row": lambda y, p: f1_score(y, (p >= threshold).astype(int), zero_division=0),
        "balanced_acc": lambda y, p: balanced_accuracy_score(y, (p >= threshold).astype(int)),
        "mcc": lambda y, p: matthews_corrcoef(y, (p >= threshold).astype(int)),
    }


def save_fig(fig, name: str, folder: Path = FIG_DIR) -> Path:
    path = Path(folder) / f"{name}.png"
    fig.savefig(path)
    return path


def plot_confusion(y_true, proba, threshold: float, title: str, ax=None):
    pred = (np.asarray(proba) >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4))
    ConfusionMatrixDisplay(cm, display_labels=["UK", "ROW"]).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    ax.grid(False)
    return ax


def plot_roc_pr(results: dict[str, tuple], y_true, figsize=(11, 4.2)):
    """``results``: name -> probability vector (same y_true)."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for name, p in results.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_true, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_true, p)
        axes[1].plot(rc, pr, label=f"{name} (AP {average_precision_score(y_true, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    base = float(np.mean(y_true))
    axes[1].axhline(base, color="k", ls="--", lw=1, label=f"no skill ({base:.3f})")
    axes[1].set(xlabel="Recall (ROW)", ylabel="Precision (ROW)", title="Precision-recall curve")
    for a in axes:
        a.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def plot_calibration(results: dict[str, np.ndarray], y_true, n_bins: int = 8):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, p in results.items():
        frac, mean_pred = calibration_curve(y_true, p, n_bins=n_bins, strategy="quantile")
        ax.plot(mean_pred, frac, "o-", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed fraction ROW", title="Calibration")
    ax.legend(fontsize=8)
    return fig


def paired_bootstrap_diff(y_true, p_a, p_b, groups, metric=average_precision_score, n_boot: int = 1000,
                          seed: int = 42) -> dict:
    """Paired customer-cluster bootstrap of ``metric(A) - metric(B)`` on the same resampled customers."""
    rng = np.random.default_rng(seed)
    y_true, p_a, p_b, groups = map(np.asarray, (y_true, p_a, p_b, groups))
    idx_by_group = pd.Series(np.arange(len(y_true))).groupby(groups).apply(np.array)
    n = len(idx_by_group)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(n, size=n, replace=True)
        idx = np.concatenate([idx_by_group.iloc[p] for p in pick])
        if y_true[idx].min() == y_true[idx].max():
            continue
        diffs.append(metric(y_true[idx], p_a[idx]) - metric(y_true[idx], p_b[idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(metric(y_true, p_a) - metric(y_true, p_b)), "ci_low": float(lo), "ci_high": float(hi),
            "p_A_better": float((diffs > 0).mean())}


def grouped_permutation_importance(clf, Xt: np.ndarray, y, column_groups: dict, n_repeats: int = 10,
                                   seed: int = 42, metric=average_precision_score) -> pd.DataFrame:
    """Permutation importance computed on an already-transformed (dense) design matrix.

    ``column_groups`` maps a display name -> integer column indices that are shuffled *together*
    (one numeric feature, or the whole block of TF-IDF product columns). The importance is the drop in
    ``metric`` (PR-AUC by default) after shuffling those rows; bigger = the model relies on it more.
    Transforming once and permuting columns is far faster than re-running the whole pipeline.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    base = metric(y, clf.predict_proba(Xt)[:, 1])
    rows = []
    for name, cols in column_groups.items():
        cols = np.asarray(cols)
        drops = []
        for _ in range(n_repeats):
            Xp = Xt.copy()
            Xp[:, cols] = Xt[rng.permutation(len(Xt))][:, cols]
            drops.append(base - metric(y, clf.predict_proba(Xp)[:, 1]))
        rows.append({"feature": name, "importance_mean": float(np.mean(drops)), "importance_sd": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)
