"""Unsupervised market segmentation helpers (country-level and customer-level RFM)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE


def log_scale(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, StandardScaler]:
    """log1p then z-score: RFM-type variables are heavily right-skewed."""
    X = np.log1p(df[cols].clip(lower=0).to_numpy(dtype=float))
    sc = StandardScaler()
    return sc.fit_transform(X), sc


def evaluate_k(X: np.ndarray, k_range=range(2, 9), n_init: int = 20) -> pd.DataFrame:
    """Internal validity indices for KMeans over a range of k."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=RANDOM_STATE).fit(X)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X, km.labels_),
            "davies_bouldin": davies_bouldin_score(X, km.labels_),
        })
    return pd.DataFrame(rows)


def stability_ari(X: np.ndarray, k: int, n_boot: int = 30, frac: float = 0.8) -> tuple[float, float]:
    """Bootstrap stability: ARI between the full-data clustering and clusterings of 80% subsamples."""
    rng = np.random.default_rng(RANDOM_STATE)
    ref = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    scores = []
    for b in range(n_boot):
        idx = rng.choice(len(X), size=int(frac * len(X)), replace=False)
        km = KMeans(n_clusters=k, n_init=10, random_state=b).fit(X[idx])
        scores.append(adjusted_rand_score(ref.labels_[idx], km.labels_))
    return float(np.mean(scores)), float(np.std(scores))


def compare_algorithms(X: np.ndarray, k: int) -> pd.DataFrame:
    """KMeans vs Ward hierarchical vs Gaussian mixture at the same k."""
    out = []
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X).labels_
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=RANDOM_STATE).fit_predict(X)
    for name, lab in [("KMeans", km), ("Ward hierarchical", ward), ("Gaussian mixture", gmm)]:
        out.append({"algorithm": name, "silhouette": silhouette_score(X, lab),
                    "davies_bouldin": davies_bouldin_score(X, lab),
                    "ARI vs KMeans": adjusted_rand_score(km, lab)})
    return pd.DataFrame(out)
