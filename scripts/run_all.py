"""End-to-end pipeline: simulate -> SQLite -> SQL features and RFM -> K-Means -> churn model -> CLV -> targeting.

Usage:  python scripts/run_all.py     (about 1 to 2 minutes)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from churn_clv import charts, config, db  # noqa: E402
from churn_clv import churn_model as cm  # noqa: E402
from churn_clv import clv_targeting as ct  # noqa: E402
from churn_clv import segmentation as sg  # noqa: E402
from churn_clv.report import build_deck, build_excel  # noqa: E402
from churn_clv.simulate import simulate  # noqa: E402


def main():
    t0 = time.time()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    data = simulate()
    print(f"simulated {len(data.customers):,} customers, {len(data.transactions):,} transactions, "
          f"{len(data.service_issues):,} service issues")
    db.save(data)

    # ---- features (SQL) for two snapshots ----
    feat_train = sg.add_derived(db.features(config.TRAIN_CUTOFF))
    feat_score = sg.add_derived(db.features(config.SCORE_CUTOFF))

    # ---- RFM (SQL) and K-Means on the broad customer base ----
    rfm_scores, rfm_summary = db.rfm(feat_score)
    issue_effect = db.service_issue_effect()
    print(issue_effect.to_string(index=False))
    k_sel = sg.choose_k(feat_score)
    k = int(k_sel[k_sel.k.between(3, 7)].sort_values("silhouette", ascending=False).k.iloc[0])
    seg, profile, centroids_z = sg.segment(feat_score, k)
    print(rfm_summary.round(3).to_string(index=False))
    print(profile.round(3).to_string(index=False))

    # ---- churn model on customers who are still active ----
    active_train = feat_train[feat_train.recency_days <= config.RETENTION_RECENCY_DAYS].reset_index(drop=True)
    active_score = feat_score[feat_score.recency_days <= config.RETENTION_RECENCY_DAYS].reset_index(drop=True)
    churn = cm.train_and_evaluate(active_train, active_score)
    print(churn.cv_table.round(4).to_string(index=False))
    print(churn.test_metrics.round(4).to_string(index=False))

    # ---- CLV, targeting and ROI ----
    base_churn = active_train.churned_next_90d.mean()
    p = cm.score(churn.model, active_score)
    clv = ct.apply_rules(ct.add_tiers(ct.clv(active_score, p, base_churn)))
    clv_val = ct.clv_validation(clv)
    matrix = ct.matrix(clv)
    roi = ct.roi_scenarios(clv)
    print(matrix.round(3).to_string(index=False))
    print(roi[["save_rate", "strategy", "customers_targeted", "campaign_cost", "realised_net", "realised_roi"]]
          .round(2).to_string(index=False))

    champ = rfm_summary.set_index("rfm_segment").loc["Champions"]
    chosen = churn.cv_table[churn.cv_table.chosen].model.iloc[0]
    tm = churn.test_metrics.set_index("model").loc[chosen]
    kpis = {"top20_clv_share": clv_val["top_20pct_clv_share_of_next_q_margin"],
            "champ_cust": champ.share_of_customers, "champ_spend": champ.share_of_spend}
    summary = pd.DataFrame([
        ("Customers simulated", config.N_CUSTOMERS),
        ("Transactions", len(data.transactions)),
        ("Customers in segmentation snapshot (bought in last 180 days)", len(feat_score)),
        ("Active customers scored (bought in last 45 days)", len(active_score)),
        ("Churn rate, training snapshot", active_train.churned_next_90d.mean()),
        ("Churn rate, test snapshot", active_score.churned_next_90d.mean()),
        ("K-Means clusters (k)", k),
        ("Chosen churn model", chosen),
        ("Out-of-time test AUC", tm.test_auc),
        ("Out-of-time PR-AUC", tm.test_pr_auc),
        ("Top-decile lift", tm.top_decile_lift),
        ("Share of churners in riskiest 20%", tm.churners_caught_top_20pct),
        ("CLV check: Spearman(predicted, actual next-quarter margin)", clv_val["spearman_pred_vs_actual_next_q_margin"]),
        ("CLV check: predicted / actual next-quarter margin", clv_val["total_pred_next_q_margin"]
         / clv_val["total_actual_next_q_margin"]),
        ("Top 20% by CLV: share of next-quarter margin", clv_val["top_20pct_clv_share_of_next_q_margin"]),
        ("Customers targeted by rules", int(clv.contacted.sum())),
        ("Value at risk among targeted (HKD)", clv.loc[clv.contacted, "value_at_risk"].sum()),
    ], columns=["metric", "value"])
    print(summary.to_string(index=False))

    r = dict(summary=summary, rfm_summary=rfm_summary, issue_effect=issue_effect, k_sel=k_sel, k=k, profile=profile, churn=churn,
             clv=clv, matrix=matrix, roi=roi, kpis=kpis)
    paths = [charts.rfm_segments(rfm_summary), charts.kmeans_selection(k_sel, k),
             charts.segment_profiles(profile, centroids_z), charts.roc_curves(churn.roc, churn.test_metrics),
             charts.feature_importance(churn.importance), charts.lift_gain(churn.deciles, churn.calibration),
             charts.clv_risk(clv), charts.roi_chart(roi)]
    print("charts:", *paths, sep="\n    ")
    print("excel:", build_excel(r))
    print("deck:", build_deck(r))
    summary.to_csv(config.OUT_DIR / "summary_metrics.csv", index=False)
    roi.to_csv(config.OUT_DIR / "retention_roi_scenarios.csv", index=False)
    matrix.to_csv(config.OUT_DIR / "targeting_matrix.csv", index=False)
    rfm_summary.to_csv(config.OUT_DIR / "rfm_segment_summary.csv", index=False)
    profile.to_csv(config.OUT_DIR / "kmeans_segment_profiles.csv", index=False)
    issue_effect.to_csv(config.OUT_DIR / "service_issue_churn.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
