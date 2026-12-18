"""Churn model: gradient boosting vs a logistic regression baseline, with out-of-time validation.

Training data: features at TRAIN_CUTOFF, label = no purchase in the following 90 days.
Test data:     features at SCORE_CUTOFF (one quarter later), so the test mimics deployment:
               a model trained on last quarter's outcomes scores this quarter's customers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

AGE_ORDER = {"18-24": 0, "25-34": 1, "35-44": 2, "45-54": 3, "55-64": 4, "65+": 5}
NUMERIC = ["recency_days", "tenure_days", "frequency_365", "txn_per_week", "monetary_365", "avg_basket",
           "avg_items", "promo_share", "online_share", "avg_categories", "txns_last_90", "txns_prev_90",
           "trend_txns", "trend_spend", "avg_gap_days", "max_gap_days", "recency_vs_gap",
           "issues_90d", "issues_365d", "app_user", "age"]
REGION_COLS = ["region_Kowloon", "region_New Territories"]
FEATURES = NUMERIC + REGION_COLS
TARGET = "churned_next_90d"


def model_matrix(f: pd.DataFrame) -> pd.DataFrame:
    X = f.copy()
    X["age"] = X.age_band.map(AGE_ORDER)
    for c in REGION_COLS:
        X[c] = (X.region == c.split("_", 1)[1]).astype(int)
    return X[FEATURES]


@dataclass
class ChurnResults:
    model: object
    cv_table: pd.DataFrame
    test_metrics: pd.DataFrame
    importance: pd.DataFrame
    roc: dict
    calibration: pd.DataFrame
    deciles: pd.DataFrame
    best_params: dict


def decile_table(y, p) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": p})
    d["decile"] = pd.qcut(d.p.rank(method="first", ascending=False), 10, labels=range(1, 11))
    g = d.groupby("decile", observed=True).agg(customers=("y", "size"), churners=("y", "sum"), avg_score=("p", "mean"))
    g["churn_rate"] = g.churners / g.customers
    g["lift"] = g.churn_rate / d.y.mean()
    g["cum_share_of_churners"] = g.churners.cumsum() / g.churners.sum()
    return g.reset_index()


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame, seed: int = config.SEED) -> ChurnResults:
    Xtr, ytr = model_matrix(train), train[TARGET].to_numpy()
    Xte, yte = model_matrix(test), test[TARGET].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                    random_state=seed)
    hgb = GridSearchCV(
        HistGradientBoostingClassifier(random_state=seed, early_stopping=False),
        {"learning_rate": [0.03, 0.08], "max_depth": [3, 6], "max_iter": [250], "l2_regularization": [0.0, 1.0],
         "min_samples_leaf": [40]},
        scoring="roc_auc", cv=cv, n_jobs=1)

    rows, fitted = [], {}
    for name, est in [("Logistic regression (baseline)", lr), ("Gradient boosting (sklearn GBM)", gb)]:
        s = cross_val_score(est, Xtr, ytr, cv=cv, scoring="roc_auc")
        rows.append({"model": name, "cv_auc_mean": s.mean(), "cv_auc_std": s.std()})
        fitted[name] = est.fit(Xtr, ytr)
    hgb.fit(Xtr, ytr)
    best = hgb.best_index_
    rows.append({"model": "Histogram gradient boosting (tuned)",
                 "cv_auc_mean": hgb.cv_results_["mean_test_score"][best],
                 "cv_auc_std": hgb.cv_results_["std_test_score"][best]})
    fitted["Histogram gradient boosting (tuned)"] = hgb.best_estimator_
    cv_table = pd.DataFrame(rows)

    test_rows, roc = [], {}
    for name, est in fitted.items():
        p = est.predict_proba(Xte)[:, 1]
        dec = decile_table(yte, p)
        test_rows.append({"model": name, "test_auc": roc_auc_score(yte, p),
                          "test_pr_auc": average_precision_score(yte, p), "brier": brier_score_loss(yte, p),
                          "top_decile_lift": dec.lift.iloc[0],
                          "churners_caught_top_20pct": dec.cum_share_of_churners.iloc[1]})
        fpr, tpr, _ = roc_curve(yte, p)
        roc[name] = (fpr, tpr)
    test_metrics = pd.DataFrame(test_rows)

    # Selection uses cross-validation only (never the test set). Prefer the best gradient-boosted model
    # unless the logistic baseline beats it by more than one CV standard deviation.
    gb_rows = cv_table[cv_table.model.str.contains("boosting")].sort_values("cv_auc_mean", ascending=False)
    lr_row = cv_table.iloc[0]
    chosen = gb_rows.model.iloc[0]
    if lr_row.cv_auc_mean - gb_rows.cv_auc_mean.iloc[0] > gb_rows.cv_auc_std.iloc[0]:
        chosen = lr_row.model
    model = fitted[chosen]
    cv_table["chosen"] = cv_table.model == chosen
    p = model.predict_proba(Xte)[:, 1]
    pi = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=seed)
    importance = (pd.DataFrame({"feature": FEATURES, "auc_drop_mean": pi.importances_mean,
                                "auc_drop_std": pi.importances_std})
                  .sort_values("auc_drop_mean", ascending=False).reset_index(drop=True))
    frac_pos, mean_pred = calibration_curve(yte, p, n_bins=10, strategy="quantile")
    calibration = pd.DataFrame({"mean_predicted": mean_pred, "observed_churn_rate": frac_pos})
    return ChurnResults(model, cv_table, test_metrics, importance, roc, calibration,
                        decile_table(yte, p), hgb.best_params_ if "Histogram" in chosen else gb.get_params())


def score(model, f: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(model_matrix(f))[:, 1]
