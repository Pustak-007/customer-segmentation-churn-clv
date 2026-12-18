"""Write raw tables to CSV and SQLite, and run the SQL feature queries."""
from __future__ import annotations

import sqlite3

import pandas as pd

from . import config
from .simulate import LoyaltyData


def _text_dates(df):
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    return out


def save(data: LoyaltyData, db_path=config.DB_PATH, write_csv: bool = True) -> None:
    tables = {"customers": data.customers, "transactions": data.transactions,
              "service_issues": data.service_issues}
    if write_csv:
        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        config.SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            d = _text_dates(df)
            d.to_csv(config.RAW_DIR / f"{name}.csv", index=False)
            d.head(2000).to_csv(config.SAMPLE_DIR / f"{name}_sample.csv", index=False)
        _text_dates(data.truth).to_csv(config.RAW_DIR / "ground_truth.csv", index=False)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    with sqlite3.connect(db_path) as conn:
        for name, df in tables.items():
            _text_dates(df).to_sql(name, conn, index=False, chunksize=200_000)
        conn.execute("CREATE INDEX ix_txn_cust ON transactions(customer_id, txn_date)")
        conn.execute("CREATE INDEX ix_txn_date ON transactions(txn_date)")
        conn.execute("CREATE INDEX ix_iss ON service_issues(customer_id)")


def features(cutoff: str, db_path=config.DB_PATH) -> pd.DataFrame:
    sql = (config.SQL_DIR / "01_customer_features.sql").read_text()
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params={"cutoff": cutoff})


def rfm(feat_score: pd.DataFrame, db_path=config.DB_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    with sqlite3.connect(db_path) as conn:
        feat_score.to_sql("features_score", conn, index=False, if_exists="replace")
        scores = pd.read_sql_query((config.SQL_DIR / "02_rfm_scores.sql").read_text(), conn)
        scores.to_sql("rfm", conn, index=False, if_exists="replace")
        summary = pd.read_sql_query((config.SQL_DIR / "03_rfm_segment_summary.sql").read_text(), conn)
    return scores, summary


def service_issue_effect(db_path=config.DB_PATH) -> pd.DataFrame:
    """Churn rate with and without a recent service issue (needs features_score, written by rfm())."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query((config.SQL_DIR / "04_service_issue_churn.sql").read_text(), conn,
                                 params={"recency": config.RETENTION_RECENCY_DAYS})
