# Customer Segmentation, Churn & Lifetime Value

**Who are our customers, who is about to leave, what are they worth, and who should get a retention offer?
RFM analysis in SQL, K-Means segmentation, a gradient-boosted churn model with out-of-time validation,
a CLV estimate, and targeting rules with ROI scenarios, on 936k simulated loyalty-card transactions.**

`Python` `SQL (SQLite window functions)` `scikit-learn` `Excel (openpyxl)` `PowerPoint (python-pptx)`

> **About the data:** all data is **simulated** by `src/churn_clv/simulate.py` (seed 7): 15,000 members of a
> supermarket loyalty programme, 2024-01-01 to 2025-09-28. Customers have hidden shopping personas and churn
> according to a hazard that rises for promotion-driven and occasional shoppers, new members, and after service
> issues. It does not describe any real retailer or person.

## Business questions

1. Which customer groups drive value, and how do they shop?
2. Which currently active customers are likely to stop shopping next quarter?
3. What is each customer worth, and how much value is at risk?
4. Who should get a retention offer, what offer, and does it pay back?

## Outputs

| Output | File |
|---|---|
| Recommendations deck for commercial teams (7 slides) | [`outputs/deck/retention_recommendations.pptx`](outputs/deck/retention_recommendations.pptx) |
| Excel workbook (assumptions, RFM, K-Means, model metrics, deciles, targeting matrix, ROI scenarios, target list) | [`outputs/excel/customer_churn_clv.xlsx`](outputs/excel/customer_churn_clv.xlsx) |
| SQL: features, RFM scoring, segment summary, service-issue analysis | [`sql/`](sql/) |
| Charts and CSV result tables | [`outputs/`](outputs/) |

## Approach

### 1. Data (simulated)

| Table | Rows | Columns |
|---|---|---|
| customers | 15,000 | customer_id, signup_date, age_band, region, app_user |
| transactions | 935,718 | txn_id, customer_id, txn_date, channel (store/online), basket_value, items, promo_discount, n_categories |
| service_issues | about 5k | customer_id, issue_date, issue_type |

The hidden personas and true churn dates are saved separately (`data/raw/ground_truth.csv`) and never used by the
models. Samples of each table are in [`data/sample/`](data/sample/).

### 2. Features in SQL, at two snapshots

[`sql/01_customer_features.sql`](sql/01_customer_features.sql) builds one row per customer **as of a cutoff date**
using only data up to that date: recency, frequency and spend (last 365 days), average basket, promotion share,
online share, visits and spend in the last 90 days vs the 90 days before, average and longest gap between visits
(`LAG` window function), and service issues. The **label** is whether the customer makes no purchase in the
90 days after the cutoff.

Two snapshots: **2025-03-30** (training) and **2025-06-29** (test and scoring). Training on one quarter and testing
on the next is an **out-of-time** test, which is how the model would actually be used.

### 3. Segmentation

- **RFM** ([`sql/02_rfm_scores.sql`](sql/02_rfm_scores.sql)): quintile scores with `NTILE(5)` for recency,
  frequency and monetary value, mapped to named segments (Champions, Loyal, At risk, Cannot lose them, Hibernating...).
- **K-Means** on six scaled behaviour features (log recency, log trips per week, log basket, promotion share,
  online share, categories per trip). k chosen by silhouette score (k = 5) with an elbow plot as a cross-check.
  Clusters are named from their centroids.

### 4. Churn model

Population: customers who are **still active** (bought in the last 45 days). Customers already lapsed for months
are a win-back problem, not a retention problem, and including them makes the model look better than it is
(an early version that included them scored AUC 0.97, almost entirely from recency).

- Models: logistic regression (baseline), scikit-learn `GradientBoostingClassifier`, and a tuned
  `HistGradientBoostingClassifier` (grid search on learning rate, depth and L2).
- 5-fold stratified cross-validation on the training snapshot for selection; the test snapshot is only used for
  reporting.
- Diagnostics: ROC-AUC, PR-AUC, Brier score, lift by risk decile, cumulative gains, calibration, permutation importance.

### 5. Customer lifetime value

```
quarterly margin m   = average quarterly spend over the last year x 25% gross margin
CLV if retained      = sum over 8 quarters of m x r_base^t / (1.02)^t     (r_base = 1 - average churn rate)
expected CLV         = same, with the customer's own retention 1 - p(churn)
value at risk        = p(churn) x CLV if retained
```

### 6. Targeting rules and ROI

| | Low risk (p < 10%) | Medium risk (10 to 30%) | High risk (p >= 30%) |
|---|---|---|---|
| **High CLV** (top 10%) | no offer | HKD 50 personal offer | HKD 50 personal offer |
| **Medium CLV** (next 20%) | no offer | HKD 20 voucher | HKD 20 voucher |
| **Low CLV** (bottom 70%) | no offer | digital nudge, no voucher | HKD 20 voucher |

ROI assumptions (all in `config.py`): HKD 2 contact cost, 40% voucher redemption, a saved customer is credited with
**one year** of margin (conservative), a digital nudge is a quarter as effective as a voucher, and **save rates of
5%, 10% and 20%** of would-be churners. Strategies are compared on expected value (using predicted risk) and on a
**backtest** against what actually happened in the simulation.

## Results

### Segments

![RFM segments](outputs/charts/rfm_segments.png)

RFM **Champions are 13% of customers but 28% of spend** and almost never churn (1%). **At risk** (58% churn next
quarter) and **Cannot lose them** (50%) are where retention money matters: the second group spends HKD 39k a year
per customer.

![Segment profiles](outputs/charts/segment_profiles.png)

| K-Means segment | Customers | Spend | Churn next 90 days |
|---|---|---|---|
| Mid-value regular | 33% | 56% | 9% |
| Frequent top-up | 25% | 13% | 10% |
| Lapsing | 21% | 6% | 65% |
| Promotion-driven | 11% | 7% | 36% |
| Big-basket stock-up, online-heavy | 10% | 18% | 23% |

### Churn model (out-of-time test on 6,573 active customers, 7.7% churn rate)

| Model | CV AUC (train snapshot) | Test AUC | Test PR-AUC | Top-decile lift |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.888 | 0.890 | 0.604 | 6.4x |
| Gradient boosting (sklearn GBM) | 0.884 | 0.881 | 0.603 | 6.2x |
| **Histogram gradient boosting (tuned, chosen)** | 0.886 | 0.882 | 0.592 | 6.0x |

The riskiest 20% of customers contain **77% of next-quarter churners**, and predicted probabilities are well
calibrated. **Honest note:** the logistic baseline is as good as gradient boosting here. The chosen model follows
a rule set before looking at the test data (prefer boosting unless the baseline is better by more than one CV
standard deviation), and the main signal is simple: recency and the trend in visits.

![ROC](outputs/charts/roc_curves.png) ![Importance](outputs/charts/feature_importance.png)

![Lift, gains, calibration](outputs/charts/lift_gain_calibration.png)

A service issue in the last 90 days roughly **doubles churn** (7.6% to 14.6% for mainly in-store shoppers, 5.2%
to 13.1% for online-heavy shoppers; [`sql/04_service_issue_churn.sql`](sql/04_service_issue_churn.sql)). It ranks low
in permutation importance only because just 7% of customers had an issue.

### CLV

Predicted next-quarter margin ranks customers well against what they actually spent (Spearman 0.82). In total it
over-predicts by 13%, mostly because the forecast quarter (July to September) is seasonally soft and the simple
formula has no seasonality. The top 20% of customers by CLV produced **46% of next-quarter margin**.

### Targeting and ROI

![Targeting](outputs/charts/clv_risk_targeting.png)

The rules contact **1,108 customers (17% of active customers)** who hold HKD 1.74m of value at risk and include
365 of the 508 customers who actually churned.

Backtest at a 10% save rate (net = margin saved minus campaign cost):

| Strategy | Customers | Cost (HKD) | Net (HKD) | ROI |
|---|---|---|---|---|
| Blanket: everyone, HKD 20 | 6,573 | 65,730 | 98,550 | 1.5x |
| Random customers, HKD 20 | 1,108 | 11,080 | 14,599 | 1.3x |
| Top 20% CLV, HKD 20 | 1,314 | 13,140 | 35,983 | 2.7x |
| Top 20% churn risk, HKD 20 | 1,314 | 13,140 | 105,244 | 8.0x |
| **CLV x risk rules (recommended)** | 1,108 | 6,808 | 89,491 | **13.1x** |
| Expected-value targeting (benchmark) | 2,632 | 26,320 | 114,744 | 4.4x |

![ROI](outputs/charts/retention_roi.png)

The rules give the best return per dollar and stay positive at a 5% save rate (6.1x). Expected-value targeting
(offer wherever predicted risk x save rate x value beats the offer cost) gives the most net value but costs almost
4x more. Targeting by value alone (top CLV) wastes money on loyal customers who were not leaving.

**The save rate is an assumption**, so the recommendation is to launch with a randomised 20% holdout group and
measure it.

## How to run

```bash
git clone https://github.com/Pustak-007/customer-segmentation-churn-clv.git
cd customer-segmentation-churn-clv
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_all.py      # about 1 minute: data, SQL, segmentation, model, CLV, ROI, Excel, charts, deck
pytest -q                      # 10 tests
```

## Project structure

```
customer-segmentation-churn-clv/
├── src/churn_clv/
│   ├── config.py          snapshots, populations, business assumptions
│   ├── simulate.py        loyalty programme simulation (customers, transactions, service issues)
│   ├── db.py              SQLite load and SQL runners
│   ├── segmentation.py    derived features, k selection, K-Means and segment naming
│   ├── churn_model.py     LR vs GBM vs tuned HistGBM, CV, out-of-time test, diagnostics
│   ├── clv_targeting.py   CLV, value at risk, targeting rules, ROI scenarios and backtest
│   ├── charts.py          PNG charts
│   └── report.py          Excel workbook and recommendations deck
├── sql/                   features, RFM scores, RFM summary, service-issue effect
├── scripts/run_all.py
├── tests/                 pytest: simulation, SQL vs pandas, leakage, CLV formula, rules, ROI maths
├── data/sample/           2,000-row samples (full data regenerated by the script)
├── outputs/               charts, Excel, deck, CSV tables
└── requirements.txt
```

## Limitations

- **Simulated data.** Real loyalty data adds noise this simulation lacks (shared cards, store closures,
  competitor openings, missing scans).
- **Churn definition.** "No purchase in 90 days" is a proxy; grocery shoppers rarely announce they have left.
- **The save rate is assumed.** A churn model finds who is at risk, not who will respond to an offer. Once a test
  has run, an uplift model would target better.
- **Simple CLV.** Constant retention, no spend growth, no seasonality. A BG/NBD plus Gamma-Gamma model would be the
  next step.
- **Model choice.** Gradient boosting does not beat logistic regression here; in production the simpler model would
  be a reasonable choice for transparency.

## License

MIT
