"""Simulate a supermarket loyalty programme: customers, transactions and service issues.

Each customer has a hidden shopping persona that sets their trip rate, basket size, promotion
sensitivity and online share. Customers churn (stop shopping) according to a weekly hazard that is
higher for promotion-driven and occasional shoppers, for new members, and for a few weeks after a
service issue (for example a failed online delivery). In the weeks before churning, trip frequency
fades, which is the signal a churn model should pick up. Everything is driven by one seed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

PERSONAS = {
    #                share, trips/wk, basket HKD, promo share, online share, weekly churn hazard
    "Family weekly shop": (0.25, 1.3, 430, 0.20, 0.15, 0.007),
    "Convenience top-up": (0.25, 2.0, 90, 0.10, 0.05, 0.009),
    "Premium fresh":      (0.12, 1.0, 540, 0.08, 0.35, 0.005),
    "Promotion seeker":   (0.20, 0.9, 260, 0.45, 0.10, 0.018),
    "Occasional":         (0.18, 0.3, 190, 0.15, 0.10, 0.020),
}
REGIONS = ["Hong Kong Island", "Kowloon", "New Territories"]
AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]


@dataclass
class LoyaltyData:
    customers: pd.DataFrame
    transactions: pd.DataFrame
    service_issues: pd.DataFrame
    truth: pd.DataFrame        # hidden persona and churn week, for validation only


def simulate(seed: int = config.SEED, n: int = config.N_CUSTOMERS, n_weeks: int = config.N_WEEKS) -> LoyaltyData:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(config.START)
    names = list(PERSONAS)
    shares = np.array([PERSONAS[p][0] for p in names])
    persona = rng.choice(len(names), n, p=shares / shares.sum())
    par = np.array([PERSONAS[p][1:] for p in names])[persona]          # (n, 5)
    trip_rate = par[:, 0] * rng.lognormal(0, 0.35, n)
    basket_mu = par[:, 1] * rng.lognormal(0, 0.25, n)
    promo_pref = np.clip(rng.beta(4, 4, n) * 2 * par[:, 2], 0.0, 0.9)
    online_pref = np.clip(rng.beta(2, 5, n) * par[:, 3] / (2 / 7), 0.0, 0.95)
    base_hazard = par[:, 4] * rng.lognormal(0, 0.3, n)

    # signup: most members joined before 2024, some during the period
    joined_before = rng.random(n) < 0.72
    signup_week = np.where(joined_before, -rng.integers(1, 260, n), rng.integers(0, 70, n))
    signup_date = start + pd.to_timedelta(signup_week * 7 + rng.integers(0, 7, n), unit="D")

    # service issues (more likely for online shoppers); each raises churn risk for 12 weeks
    issue_rate = 0.004 + 0.02 * online_pref
    issues = rng.random((n, n_weeks)) < issue_rate[:, None]
    issues &= (np.arange(n_weeks)[None, :] >= signup_week[:, None])

    # churn: weekly hazard loop
    weeks = np.arange(n_weeks)
    churn_week = np.full(n, 10_000)
    recent_issue = np.zeros(n)
    for w in weeks:
        recent_issue = np.where(issues[:, w], 12, np.maximum(recent_issue - 1, 0))
        active = (w >= signup_week) & (churn_week == 10_000)
        tenure = w - signup_week
        # service issues hurt online-heavy shoppers most (they depend on delivery)
        h = base_hazard * np.where(tenure < 26, 1.8, 1.0) * np.where(recent_issue > 0, 1.5 + 6 * online_pref, 1.0)
        churn_now = active & (rng.random(n) < h)
        churn_week[churn_now] = w

    # weekly trips: rate x seasonality x pre-churn fade, zero before signup and after churn
    week_starts = start + pd.to_timedelta(weeks * 7, unit="D")
    season = 1 + 0.25 * np.isin(week_starts.isocalendar().week.to_numpy(), [4, 5, 6, 51, 52]) \
        - 0.05 * np.isin(week_starts.month.to_numpy(), [7, 8])
    to_churn = churn_week[:, None] - weeks[None, :]
    fade = np.where((to_churn > 0) & (to_churn <= 10), 0.3 + 0.07 * (to_churn - 1), 1.0)
    alive = (weeks[None, :] >= signup_week[:, None]) & (weeks[None, :] < churn_week[:, None])
    lam = trip_rate[:, None] * season[None, :] * fade * alive
    trips = rng.poisson(lam)

    # expand to transactions
    cust_idx, week_idx = np.nonzero(trips)
    reps = trips[cust_idx, week_idx]
    cust_idx, week_idx = np.repeat(cust_idx, reps), np.repeat(week_idx, reps)
    m = len(cust_idx)
    day = rng.integers(0, 7, m)
    txn_date = start + pd.to_timedelta(week_idx * 7 + day, unit="D")
    online = rng.random(m) < online_pref[cust_idx]
    basket = basket_mu[cust_idx] * rng.lognormal(-0.08, 0.4, m) * np.where(online, 1.6, 1.0)
    items = np.maximum(1, rng.poisson(basket / 38))
    promo_disc = basket * np.clip(promo_pref[cust_idx] + rng.normal(0, 0.05, m), 0, 0.9) * 0.25
    n_cats = np.minimum(10, np.maximum(1, rng.poisson(1 + items / 5)))

    cid = np.char.add("C", np.char.zfill((cust_idx + 1).astype(str), 5))
    transactions = pd.DataFrame({
        "customer_id": cid,
        "txn_date": txn_date,
        "channel": np.where(online, "online", "store"),
        "basket_value": basket.round(2),
        "items": items,
        "promo_discount": promo_disc.round(2),
        "n_categories": n_cats,
    }).sort_values(["txn_date", "customer_id"]).reset_index(drop=True)
    transactions.insert(0, "txn_id", np.arange(1, len(transactions) + 1))

    all_ids = np.char.add("C", np.char.zfill((np.arange(n) + 1).astype(str), 5))
    customers = pd.DataFrame({
        "customer_id": all_ids,
        "signup_date": signup_date,
        "age_band": rng.choice(AGE_BANDS, n, p=[0.08, 0.2, 0.24, 0.2, 0.16, 0.12]),
        "region": rng.choice(REGIONS, n, p=[0.22, 0.33, 0.45]),
        "app_user": (rng.random(n) < 0.35 + 0.5 * online_pref).astype(int),
    })
    ii, ww = np.nonzero(issues & alive)
    service_issues = pd.DataFrame({
        "customer_id": all_ids[ii],
        "issue_date": start + pd.to_timedelta(ww * 7 + rng.integers(0, 7, len(ii)), unit="D"),
        "issue_type": rng.choice(["late delivery", "missing items", "substitution", "billing", "store complaint"],
                                 len(ii), p=[0.3, 0.25, 0.2, 0.1, 0.15]),
    }).sort_values("issue_date").reset_index(drop=True)
    truth = pd.DataFrame({
        "customer_id": all_ids,
        "persona": np.array(names)[persona],
        "churn_week": np.where(churn_week == 10_000, np.nan, churn_week),
        "churn_date": pd.Series(start + pd.to_timedelta(np.where(churn_week == 10_000, 0, churn_week) * 7, unit="D"))
        .where(churn_week != 10_000),
    })
    return LoyaltyData(customers, transactions, service_issues, truth)
