"""Customer lifetime value, targeting rules and retention ROI scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config

CLV_TIERS = ["Low", "Medium", "High"]
RISK_TIERS = ["Low", "Medium", "High"]
VOUCHER = {"High": 50.0, "Medium": 20.0, "Low": 0.0}     # HKD voucher by CLV tier


def clv(f: pd.DataFrame, p_churn: np.ndarray, base_churn: float) -> pd.DataFrame:
    """Simple margin-based CLV over 8 quarters (two years).

    quarterly margin  m = average quarterly spend over the last year x gross margin
    CLV if retained     = sum_{t=1..8} m x r_base^t / (1 + d)^t   (r_base = 1 - average 90-day churn rate)
    expected CLV        = same formula with the customer's own retention r_i = 1 - p_i
    value at risk       = p_i x CLV if retained (what we lose if this customer churns)
    """
    out = f[["customer_id"]].copy()
    active_quarters = np.clip(np.minimum(f.tenure_days, 365) / 91.25, 1, 4)
    m = (f.monetary_365 / active_quarters * config.GROSS_MARGIN).to_numpy()
    d = config.QUARTERLY_DISCOUNT_RATE
    t = np.arange(1, config.CLV_HORIZON_QUARTERS + 1)

    def annuity(r):
        return ((np.asarray(r)[..., None] / (1 + d)) ** t).sum(axis=-1)

    out["quarterly_margin"] = m.round(2)
    out["p_churn"] = p_churn
    out["clv_if_retained"] = (m * annuity(1 - base_churn)).round(2)
    out["clv_expected"] = (m * annuity(1 - p_churn)).round(2)
    out["value_at_risk"] = (out.clv_if_retained * out.p_churn).round(2)
    t1 = np.arange(1, config.SAVE_VALUE_QUARTERS + 1)
    out["value_of_save"] = (m * ((1 - base_churn) / (1 + d)) ** t1[:, None]).sum(axis=0).round(2)
    out["pred_next_q_margin"] = m * (1 - p_churn)
    out["actual_next_q_margin"] = (f.future_spend_90 * config.GROSS_MARGIN).to_numpy()
    out["churned_next_90d"] = f.churned_next_90d.to_numpy()
    return out


def clv_validation(c: pd.DataFrame) -> dict:
    rho = spearmanr(c.pred_next_q_margin, c.actual_next_q_margin).statistic
    dec = c.assign(decile=pd.qcut(c.clv_expected.rank(method="first", ascending=False), 10, labels=range(1, 11)))
    g = dec.groupby("decile", observed=True).agg(pred=("pred_next_q_margin", "sum"),
                                                 actual=("actual_next_q_margin", "sum"))
    top20 = g.actual.iloc[:2].sum() / g.actual.sum()
    return {"spearman_pred_vs_actual_next_q_margin": rho,
            "total_pred_next_q_margin": c.pred_next_q_margin.sum(),
            "total_actual_next_q_margin": c.actual_next_q_margin.sum(),
            "top_20pct_clv_share_of_next_q_margin": top20}


def add_tiers(c: pd.DataFrame) -> pd.DataFrame:
    c = c.copy()
    q70, q90 = c.clv_if_retained.quantile([0.7, 0.9])
    c["clv_tier"] = np.where(c.clv_if_retained >= q90, "High", np.where(c.clv_if_retained >= q70, "Medium", "Low"))
    c["risk_tier"] = np.where(c.p_churn >= config.HIGH_RISK, "High",
                              np.where(c.p_churn >= config.MEDIUM_RISK, "Medium", "Low"))
    return c


NUDGE_EFFECT = 0.25    # a no-voucher digital nudge is assumed to save a quarter as many churners as a voucher


def targeting_rule(clv_tier: str, risk_tier: str) -> str:
    if risk_tier == "Low":
        return "No offer (likely to stay)"
    if clv_tier == "High":
        return "HKD 50 personal offer"
    if risk_tier == "High" or clv_tier == "Medium":
        return "HKD 20 voucher"
    return "Digital nudge (no voucher)"


def apply_rules(c: pd.DataFrame) -> pd.DataFrame:
    c = c.copy()
    c["action"] = [targeting_rule(a, b) for a, b in zip(c.clv_tier, c.risk_tier)]
    c["voucher"] = c.action.map({"HKD 50 personal offer": 50.0, "HKD 20 voucher": 20.0}).fillna(0.0)
    c["contacted"] = c.action != "No offer (likely to stay)"
    c["effect"] = np.where(c.action.str.startswith("Digital"), NUDGE_EFFECT, 1.0) * c.contacted
    return c


def matrix(c: pd.DataFrame) -> pd.DataFrame:
    g = c.groupby(["clv_tier", "risk_tier"]).agg(customers=("customer_id", "size"), avg_clv=("clv_if_retained", "mean"),
                                                avg_p_churn=("p_churn", "mean"), value_at_risk=("value_at_risk", "sum"),
                                                actual_churn_rate=("churned_next_90d", "mean")).reset_index()
    g["action"] = [targeting_rule(a, b) for a, b in zip(g.clv_tier, g.risk_tier)]
    order = {"High": 0, "Medium": 1, "Low": 2}
    return g.sort_values(["clv_tier", "risk_tier"], key=lambda s: s.map(order)).reset_index(drop=True)


def _evaluate(sel: np.ndarray, voucher: np.ndarray, c: pd.DataFrame, save_rate: float, effect=None) -> dict:
    effect = sel if effect is None else effect
    cost = (config.CONTACT_COST + config.REDEMPTION_RATE * voucher) * sel
    exp_benefit = c.p_churn * save_rate * c.value_of_save * effect
    real_benefit = c.churned_next_90d * save_rate * c.value_of_save * effect
    n = int(sel.sum())
    return {"customers_targeted": n, "campaign_cost": cost.sum(),
            "expected_margin_saved": exp_benefit.sum(), "expected_net": exp_benefit.sum() - cost.sum(),
            "expected_roi": exp_benefit.sum() / cost.sum() - 1 if cost.sum() else np.nan,
            "realised_margin_saved": real_benefit.sum(), "realised_net": real_benefit.sum() - cost.sum(),
            "realised_roi": real_benefit.sum() / cost.sum() - 1 if cost.sum() else np.nan,
            "churners_reached": int((c.churned_next_90d * sel).sum())}


def roi_scenarios(c: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Compare targeting strategies for several assumed save rates.

    expected_* uses predicted churn probabilities (what you would know before the campaign).
    realised_* uses the actual churn outcome in the simulation (a backtest).
    """
    rng = np.random.default_rng(seed)
    n = len(c)
    top20 = int(0.2 * n)
    rule_sel = c.contacted.to_numpy()
    n_rule = int(rule_sel.sum())
    # offer a HKD 20 voucher wherever the expected saved margin beats its expected cost
    unit_cost = config.CONTACT_COST + config.REDEMPTION_RATE * 20.0
    ev_sel = (c.p_churn * config.PLANNING_SAVE_RATE * c.value_of_save > unit_cost).to_numpy()
    strategies = {
        "Blanket: everyone, HKD 20": (np.ones(n, bool), np.full(n, 20.0)),
        "Random customers, HKD 20 (same count as rules)": (
            np.isin(np.arange(n), rng.choice(n, n_rule, replace=False)), np.full(n, 20.0)),
        "Top 20% churn risk, HKD 20": (c.p_churn.rank(ascending=False).to_numpy() <= top20, np.full(n, 20.0)),
        "Top 20% CLV, HKD 20": (c.clv_if_retained.rank(ascending=False).to_numpy() <= top20, np.full(n, 20.0)),
        "CLV x risk rules (recommended)": (rule_sel, c.voucher.to_numpy(), c.effect.to_numpy()),
        "Expected-value targeting, HKD 20 (benchmark)": (ev_sel, np.full(n, 20.0)),
    }
    rows = []
    for s in config.SAVE_RATES:
        for name, spec in strategies.items():
            sel, v = spec[0].astype(float), spec[1]
            eff = spec[2] if len(spec) > 2 else None
            rows.append({"save_rate": s, "strategy": name, **_evaluate(sel, v, c, s, eff)})
    return pd.DataFrame(rows)
