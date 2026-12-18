"""Behavioural segmentation with K-Means on scaled RFM-style features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config

SEG_FEATURES = ["recency_days", "txn_per_week", "avg_basket", "promo_share", "online_share", "avg_categories"]
LOG_FEATURES = ["recency_days", "txn_per_week", "avg_basket"]


def add_derived(feat: pd.DataFrame) -> pd.DataFrame:
    f = feat.copy()
    active_weeks = np.clip(f.tenure_days, 7, 365) / 7    # members who joined recently have fewer weeks
    f["txn_per_week"] = f.frequency_365 / active_weeks
    f["trend_txns"] = (f.txns_last_90 + 1) / (f.txns_prev_90 + 1)
    f["trend_spend"] = (f.spend_last_90 + 100) / (f.spend_prev_90 + 100)
    f["recency_vs_gap"] = f.recency_days / f.avg_gap_days.clip(lower=1).fillna(f.recency_days.clip(lower=1))
    f["avg_gap_days"] = f.avg_gap_days.fillna(f.recency_days)
    f["max_gap_days"] = f.max_gap_days.fillna(f.recency_days)
    return f


def _matrix(f: pd.DataFrame) -> np.ndarray:
    x = f[SEG_FEATURES].copy()
    for c in LOG_FEATURES:
        x[c] = np.log1p(x[c])
    return x.to_numpy()


def choose_k(f: pd.DataFrame, ks=range(2, 9), seed=config.SEED) -> pd.DataFrame:
    X = StandardScaler().fit_transform(_matrix(f))
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(X), min(4000, len(X)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X[sample], km.labels_[sample], random_state=seed)})
    return pd.DataFrame(rows)


def name_segments(profile: pd.DataFrame) -> dict[int, str]:
    """Give each cluster a business name from its centroid (ranks across clusters)."""
    names = {}
    p = profile.copy()
    for cl, r in p.iterrows():
        if r.recency_days >= p.recency_days.max() * 0.999:
            names[cl] = "Lapsing"
        elif r.avg_basket >= p.avg_basket.max() * 0.999:
            names[cl] = "Big-basket stock-up"
        elif r.txn_per_week >= p.txn_per_week.max() * 0.999:
            names[cl] = "Frequent top-up"
        elif r.promo_share >= p.promo_share.max() * 0.999:
            names[cl] = "Promotion-driven"
        elif r.online_share >= p.online_share.max() * 0.999:
            names[cl] = "Online-first"
        else:
            names[cl] = "Mid-value regular"
    # flag an online-heavy cluster that was named for another trait
    top_online = p.online_share.idxmax()
    if names[top_online] != "Online-first" and p.online_share.max() > 2 * p.online_share.median():
        names[top_online] += ", online-heavy"
    # make names unique if two clusters received the same label
    seen = {}
    for cl, nm in names.items():
        seen[nm] = seen.get(nm, 0) + 1
        if seen[nm] > 1:
            names[cl] = f"{nm} {seen[nm]}"
    return names


def segment(f: pd.DataFrame, k: int, seed=config.SEED):
    scaler = StandardScaler()
    X = scaler.fit_transform(_matrix(f))
    km = KMeans(k, n_init=20, random_state=seed).fit(X)
    out = f[["customer_id"]].copy()
    out["cluster"] = km.labels_
    cols = SEG_FEATURES + ["monetary_365", "frequency_365", "churned_next_90d"]
    profile = f.assign(cluster=km.labels_).groupby("cluster")[cols].mean()
    profile["customers"] = out.cluster.value_counts().sort_index()
    profile["share_of_customers"] = profile.customers / profile.customers.sum()
    spend = f.assign(cluster=km.labels_).groupby("cluster").monetary_365.sum()
    profile["share_of_spend"] = spend / spend.sum()
    names = name_segments(profile)
    profile.insert(0, "segment", profile.index.map(names))
    out["segment"] = out.cluster.map(names)
    centroids_z = pd.DataFrame(km.cluster_centers_, columns=SEG_FEATURES, index=profile.segment)
    return out, profile.rename(columns={"churned_next_90d": "churn_rate_next_90d"}).reset_index(), centroids_z
