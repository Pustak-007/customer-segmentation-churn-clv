import numpy as np
import pandas as pd
import pytest

from churn_clv import clv_targeting as ct
from churn_clv import config
from churn_clv.churn_model import decile_table, model_matrix
from churn_clv.segmentation import add_derived, segment


def test_model_matrix_has_no_label_columns(feats):
    X = model_matrix(add_derived(feats))
    assert "churned_next_90d" not in X and "future_spend_90" not in X
    assert np.isfinite(X.to_numpy(dtype=float)).all()


def test_kmeans_segments_cover_everyone(feats):
    seg, profile, _ = segment(add_derived(feats), 4)
    assert len(seg) == len(feats) and profile.customers.sum() == len(feats)
    assert profile.segment.is_unique


def test_decile_table_lift():
    y = np.r_[np.ones(10), np.zeros(90)]
    p = np.r_[np.full(10, 0.9), np.full(90, 0.1)]
    d = decile_table(y, p)
    assert d.churn_rate.iloc[0] == 1.0 and d.lift.iloc[0] == pytest.approx(10.0)


def test_clv_formula_closed_form():
    f = pd.DataFrame({"customer_id": ["a"], "tenure_days": [800], "monetary_365": [4000.0],
                      "future_spend_90": [900.0], "churned_next_90d": [0]})
    c = ct.clv(f, np.array([0.2]), base_churn=0.1)
    m = 4000 / 4 * config.GROSS_MARGIN
    d = config.QUARTERLY_DISCOUNT_RATE
    expected = sum(m * (0.8 / (1 + d)) ** t for t in range(1, config.CLV_HORIZON_QUARTERS + 1))
    assert c.clv_expected.iloc[0] == pytest.approx(expected, abs=0.01)
    assert c.value_at_risk.iloc[0] == pytest.approx(0.2 * c.clv_if_retained.iloc[0], abs=0.01)


def test_targeting_rules():
    assert ct.targeting_rule("High", "Low").startswith("No offer")
    assert ct.targeting_rule("High", "High") == "HKD 50 personal offer"
    assert ct.targeting_rule("Low", "High") == "HKD 20 voucher"
    assert ct.targeting_rule("Low", "Medium").startswith("Digital nudge")


def test_blanket_campaign_cost():
    n = 50
    c = pd.DataFrame({"customer_id": range(n), "p_churn": 0.1, "clv_if_retained": 1000.0, "value_of_save": 500.0,
                      "churned_next_90d": 0, "contacted": True, "voucher": 20.0, "effect": 1.0})
    r = ct.roi_scenarios(c)
    blanket = r[(r.strategy.str.startswith("Blanket")) & (r.save_rate == 0.1)].iloc[0]
    assert blanket.campaign_cost == pytest.approx(n * (config.CONTACT_COST + config.REDEMPTION_RATE * 20))
    assert blanket.expected_margin_saved == pytest.approx(n * 0.1 * 0.1 * 500)
