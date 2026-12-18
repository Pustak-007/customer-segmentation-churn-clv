"""PNG charts for the README, Excel and deck."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

P = config.PALETTE
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": config.TEXT_2, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titlecolor": config.TEXT,
    "xtick.color": config.TEXT_2, "ytick.color": config.TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def _save(fig, name):
    config.CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = config.CHART_DIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return str(path)


def rfm_segments(summary: pd.DataFrame):
    s = summary.sort_values("share_of_spend")
    y = np.arange(len(s))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    ax.barh(y - 0.2, s.share_of_customers * 100, height=0.38, color=config.GREY, label="Share of customers")
    ax.barh(y + 0.2, s.share_of_spend * 100, height=0.38, color=P[0], label="Share of spend")
    ax.set_yticks(y, s.rfm_segment)
    ax.set_xlabel("% of total")
    ax.legend(loc="lower right")
    ax.set_title("RFM segments: size vs value")
    ax = axes[1]
    ax.barh(y, s.churn_rate_next_90d * 100, color=P[1])
    for i, v in enumerate(s.churn_rate_next_90d * 100):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8.5, color=config.TEXT)
    ax.set_xlabel("% with no purchase in the next 90 days")
    ax.set_title("Churn in the following quarter")
    ax.set_xlim(0, max(s.churn_rate_next_90d * 100) * 1.2)
    for a in axes:
        a.grid(axis="y", visible=False)
    return _save(fig, "rfm_segments.png")


def kmeans_selection(sel: pd.DataFrame, k: int):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(sel.k, sel.inertia, marker="o", color=P[0])
    axes[0].set_title("Elbow: within-cluster sum of squares")
    axes[0].set_xlabel("k")
    axes[1].plot(sel.k, sel.silhouette, marker="o", color=P[0])
    axes[1].scatter([k], [sel.set_index("k").loc[k, "silhouette"]], s=90, facecolor="none", edgecolor=P[1], lw=2)
    axes[1].annotate(f"chosen k = {k}", (k, sel.set_index("k").loc[k, "silhouette"]), xytext=(8, -14),
                     textcoords="offset points", color=config.TEXT)
    axes[1].set_title("Silhouette score (higher is better)")
    axes[1].set_xlabel("k")
    return _save(fig, "kmeans_selection.png")


def segment_profiles(profile: pd.DataFrame, centroids_z: pd.DataFrame):
    cols = list(centroids_z.columns)
    labels = {"recency_days": "Recency\n(days)", "txn_per_week": "Trips\nper week", "avg_basket": "Avg basket\n(HKD)",
              "promo_share": "Promo discount\nshare", "online_share": "Online\nshare", "avg_categories": "Categories\nper trip"}
    fig, ax = plt.subplots(figsize=(11, 4.2))
    z = centroids_z.to_numpy()
    lim = np.abs(z).max()
    ax.imshow(z, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    prof = profile.set_index("segment")
    for i, seg in enumerate(centroids_z.index):
        for j, c in enumerate(cols):
            v = prof.loc[seg, c]
            txt = f"{v:.0%}" if c in ("promo_share", "online_share") else (f"{v:.1f}" if v < 20 else f"{v:,.0f}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    color="white" if abs(z[i, j]) > lim * 0.6 else config.TEXT)
    ax.set_xticks(range(len(cols)), [labels[c] for c in cols])
    ylab = [f"{s}  ({prof.loc[s, 'share_of_customers']:.0%} of customers, {prof.loc[s, 'share_of_spend']:.0%} of spend)"
            for s in centroids_z.index]
    ax.set_yticks(range(len(ylab)), ylab)
    ax.grid(False)
    ax.set_title("K-Means segment profiles\n(cell = segment average; red = above average, blue = below)")
    return _save(fig, "segment_profiles.png")


def roc_curves(roc: dict, test_metrics: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 5))
    auc = test_metrics.set_index("model").test_auc
    for i, (name, (fpr, tpr)) in enumerate(roc.items()):
        ax.plot(fpr, tpr, color=[config.GREY, P[1], P[0]][i], lw=2, label=f"{name}: AUC {auc[name]:.3f}")
    ax.plot([0, 1], [0, 1], color="#cccccc", ls="--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC, out-of-time test (next quarter)")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, "roc_curves.png")


def feature_importance(imp: pd.DataFrame, top: int = 12):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(d.feature, d.auc_drop_mean, xerr=d.auc_drop_std, color=P[0], ecolor=config.GREY)
    ax.set_xlabel("Drop in test AUC when the feature is shuffled")
    ax.set_title("What predicts churn (permutation importance)")
    ax.grid(axis="y", visible=False)
    return _save(fig, "feature_importance.png")


def lift_gain(deciles: pd.DataFrame, calibration: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    ax.bar(deciles.decile.astype(int), deciles.churn_rate * 100, color=P[0])
    base = deciles.churners.sum() / deciles.customers.sum() * 100
    ax.axhline(base, color=P[1], ls="--", lw=1)
    ax.text(10.4, base, f"average {base:.1f}%", color=config.TEXT_2, fontsize=8, va="bottom", ha="right")
    ax.set_xlabel("Risk decile (1 = highest predicted risk)")
    ax.set_ylabel("Actual churn rate (%)")
    ax.set_title("Churn rate by risk decile")
    ax.set_xticks(range(1, 11))
    ax = axes[1]
    x = np.r_[0, deciles.decile.astype(int) * 10]
    ax.plot(x, np.r_[0, deciles.cum_share_of_churners * 100], marker="o", color=P[0], label="Model")
    ax.plot([0, 100], [0, 100], color=config.GREY, ls="--", label="Random")
    ax.set_xlabel("% of customers contacted (highest risk first)")
    ax.set_ylabel("% of churners reached")
    ax.set_title("Cumulative gains")
    ax.legend(loc="lower right")
    ax = axes[2]
    ax.plot(calibration.mean_predicted * 100, calibration.observed_churn_rate * 100, marker="o", color=P[0])
    m = max(calibration.mean_predicted.max(), calibration.observed_churn_rate.max()) * 100
    ax.plot([0, m], [0, m], color=config.GREY, ls="--")
    ax.set_xlabel("Predicted churn probability (%)")
    ax.set_ylabel("Observed churn rate (%)")
    ax.set_title("Calibration (10 quantile bins)")
    return _save(fig, "lift_gain_calibration.png")


ACTION_COLORS = {"No offer (likely to stay)": "#d5d9de", "Digital nudge (no voucher)": P[2],
                 "HKD 20 voucher": P[0], "HKD 50 personal offer": P[1]}


def clv_risk(c: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    for action, col in ACTION_COLORS.items():
        d = c[c.action == action]
        ax.scatter(d.p_churn, d.clv_if_retained, s=9 if action.startswith("No") else 14, color=col, alpha=0.75,
                   label=f"{action} ({len(d):,})", edgecolor="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for xv in (config.MEDIUM_RISK, config.HIGH_RISK):
        ax.axvline(xv, color=config.TEXT_2, lw=0.8, ls="--")
    for yv in c.clv_if_retained.quantile([0.7, 0.9]):
        ax.axhline(yv, color=config.TEXT_2, lw=0.8, ls="--")
    ax.set_xlabel("Predicted probability of churning next quarter (log scale)")
    ax.set_ylabel("CLV if retained, 2 years, HKD margin (log scale)")
    ax.set_title("Targeting: customer value x churn risk")
    ax.legend(loc="lower left", fontsize=8.5, markerscale=2)
    return _save(fig, "clv_risk_targeting.png")


def roi_chart(roi: pd.DataFrame, save_rate: float = config.PLANNING_SAVE_RATE):
    d = roi[roi.save_rate == save_rate].sort_values("realised_net")
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    colors = [P[1] if "recommended" in s else (P[0] if "benchmark" in s else config.GREY) for s in d.strategy]
    ax.barh(d.strategy, d.realised_net / 1e3, color=colors)
    for i, (net, r, cost) in enumerate(zip(d.realised_net / 1e3, d.realised_roi, d.campaign_cost / 1e3)):
        ax.text(net + 1, i, f"net HKD {net:,.0f}k | cost {cost:,.1f}k | ROI {r:.1f}x", va="center", fontsize=8.5,
                color=config.TEXT)
    ax.set_xlabel("Net margin saved after campaign cost (HKD thousands, backtest on actual churn)")
    ax.set_title(f"Retention strategy comparison at a {save_rate:.0%} save rate")
    ax.set_xlim(min(0, d.realised_net.min() / 1e3 * 1.1), d.realised_net.max() / 1e3 * 1.75)
    ax.grid(axis="y", visible=False)
    return _save(fig, "retention_roi.png")
