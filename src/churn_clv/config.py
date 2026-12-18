"""Paths, simulation settings and business assumptions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"             # full generated CSVs (gitignored)
SAMPLE_DIR = DATA_DIR / "sample"
DB_PATH = DATA_DIR / "loyalty.db"      # SQLite (gitignored)
SQL_DIR = ROOT / "sql"
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "charts"
EXCEL_DIR = OUT_DIR / "excel"
DECK_DIR = OUT_DIR / "deck"

SEED = 7
N_CUSTOMERS = 15_000
START = "2024-01-01"                   # Monday
N_WEEKS = 91                           # through 2025-09-28

# Two snapshots: train the churn model on the earlier one, test and score on the later one (out-of-time)
TRAIN_CUTOFF = "2025-03-30"
SCORE_CUTOFF = "2025-06-29"
CHURN_WINDOW_DAYS = 90                 # churned = no purchase in the 90 days after the cutoff
ACTIVE_LOOKBACK_DAYS = 180             # segmentation population: a purchase in the 180 days before cutoff
RETENTION_RECENCY_DAYS = 45            # churn/CLV population: still active (a purchase in the last 45 days)

# Business assumptions (all editable; documented in the README)
GROSS_MARGIN = 0.25
QUARTERLY_DISCOUNT_RATE = 0.02         # about 8% a year
CLV_HORIZON_QUARTERS = 8               # two years
CONTACT_COST = 2.0                     # HKD per customer contacted (SMS/app push/email ops)
REDEMPTION_RATE = 0.40
HIGH_RISK = 0.30                       # p(churn) thresholds for risk tiers (base rate is about 8%)
MEDIUM_RISK = 0.10                 # share of targeted customers who redeem the voucher
SAVE_RATES = [0.05, 0.10, 0.20]        # share of would-be churners retained by the offer (to be A/B tested)
PLANNING_SAVE_RATE = 0.10              # middle scenario, used for expected-value targeting
SAVE_VALUE_QUARTERS = 4                # a saved customer is credited with one year of margin (conservative)

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
