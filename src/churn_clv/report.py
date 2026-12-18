"""Excel workbook and a short recommendations deck for the commercial team."""
from __future__ import annotations

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from . import config


def build_excel(r: dict, path=None) -> str:
    path = path or config.EXCEL_DIR / "customer_churn_clv.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    assumptions = pd.DataFrame([
        ("Training snapshot (features up to)", config.TRAIN_CUTOFF),
        ("Scoring / test snapshot (features up to)", config.SCORE_CUTOFF),
        ("Churn definition", f"no purchase in the {config.CHURN_WINDOW_DAYS} days after the snapshot"),
        ("Segmentation population", f"purchase in the last {config.ACTIVE_LOOKBACK_DAYS} days"),
        ("Churn / CLV population", f"purchase in the last {config.RETENTION_RECENCY_DAYS} days (still active)"),
        ("Gross margin", config.GROSS_MARGIN),
        ("Quarterly discount rate", config.QUARTERLY_DISCOUNT_RATE),
        ("CLV horizon (quarters)", config.CLV_HORIZON_QUARTERS),
        ("Value of a saved customer", f"{config.SAVE_VALUE_QUARTERS} quarters of margin"),
        ("Contact cost per customer (HKD)", config.CONTACT_COST),
        ("Voucher redemption rate", config.REDEMPTION_RATE),
        ("Save rates tested", ", ".join(f"{s:.0%}" for s in config.SAVE_RATES)),
        ("Digital nudge effectiveness vs voucher", "25%"),
        ("Risk tiers", f"High >= {config.HIGH_RISK:.0%}, Medium >= {config.MEDIUM_RISK:.0%}"),
        ("CLV tiers", "High = top 10%, Medium = next 20%, Low = bottom 70% (CLV if retained)"),
        ("Data", "All data is simulated (src/churn_clv/simulate.py, seed 7)"),
    ], columns=["assumption", "value"])
    target_list = (r["clv"][r["clv"].contacted]
                   .sort_values("value_at_risk", ascending=False)
                   [["customer_id", "p_churn", "clv_if_retained", "clv_expected", "value_at_risk", "clv_tier",
                     "risk_tier", "action", "voucher"]])
    sheets = {
        "Assumptions": assumptions,
        "Summary": r["summary"],
        "RFM Segments": r["rfm_summary"],
        "K-Means Selection": r["k_sel"],
        "K-Means Profiles": r["profile"],
        "Service Issue Effect": r["issue_effect"],
        "Churn Model CV": r["churn"].cv_table,
        "Churn Model Test": r["churn"].test_metrics,
        "Feature Importance": r["churn"].importance,
        "Risk Deciles": r["churn"].deciles,
        "Calibration": r["churn"].calibration,
        "Targeting Matrix": r["matrix"],
        "ROI Scenarios": r["roi"],
        "Target List": target_list,
    }
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name, index=False)
    wb = load_workbook(path)
    for name, d in sheets.items():
        ws = wb[name]
        for j, col in enumerate(d.columns, start=1):
            c = ws.cell(row=1, column=j)
            c.fill, c.font = PatternFill("solid", fgColor="1F3A5F"), Font(bold=True, color="FFFFFF")
            ws.column_dimensions[get_column_letter(j)].width = min(max(12, len(str(col)) + 2), 40)
            low = str(col).lower()
            fmt = None
            if any(w in low for w in ("rate", "share", "p_churn", "roi", "lift")):
                fmt = "0.0%" if "roi" not in low and "lift" not in low else "0.00"
            if any(w in low for w in ("auc", "brier", "silhouette", "drop")):
                fmt = "0.000"
            if any(w in low for w in ("clv", "value", "spend", "margin", "cost", "net", "saved", "monetary")) \
                    and "share" not in low:
                fmt = "#,##0"
            if fmt:
                for rr in range(2, len(d) + 2):
                    ws.cell(row=rr, column=j).number_format = fmt
        ws.freeze_panes = "B2"
    wb["Assumptions"].column_dimensions["A"].width = 42
    wb["Assumptions"].column_dimensions["B"].width = 70
    wb["Summary"].column_dimensions["A"].width = 52
    wb.save(path)
    return str(path)


NAVY = RGBColor(0x1F, 0x3A, 0x5F)
DARK = RGBColor(0x19, 0x19, 0x19)
GREY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xF3, 0xF5, 0xF8)
ACCENT = RGBColor(0xF2, 0xA6, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _tb(s, x, y, w, h, paras, size=14, color=DARK, bold=False, align=PP_ALIGN.LEFT):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, p in enumerate(paras if isinstance(paras, list) else [paras]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        head, sep, rest = p.partition("::")
        run = para.add_run()
        run.text = head + (":" if sep else "")
        run.font.size, run.font.color.rgb, run.font.bold = Pt(size), color, bold or bool(sep)
        if sep:
            r2 = para.add_run()
            r2.text = " " + rest.strip()
            r2.font.size, r2.font.color.rgb = Pt(size), color
        para.space_after = Pt(9)


def _rect(s, x, y, w, h, color):
    r = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid()
    r.fill.fore_color.rgb = color
    r.line.fill.background()


def _table(s, df, x, y, w, h, size=10):
    t = s.shapes.add_table(df.shape[0] + 1, df.shape[1], Inches(x), Inches(y), Inches(w), Inches(h)).table
    for j, c in enumerate(df.columns):
        cell = t.cell(0, j)
        cell.text = str(c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold, run.font.color.rgb = Pt(size), True, WHITE
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(v)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if i % 2 else WHITE
            cell.text_frame.paragraphs[0].runs[0].font.size = Pt(size)


def build_deck(r: dict, path=None) -> str:
    path = path or config.DECK_DIR / "retention_recommendations.pptx"
    path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    n = [0]

    def slide(title, sub=None):
        s = prs.slides.add_slide(blank)
        n[0] += 1
        _rect(s, 0, 0, 13.333, 0.12, NAVY)
        _tb(s, 0.6, 0.35, 12.2, 0.8, title, size=26, color=NAVY, bold=True)
        if sub:
            _tb(s, 0.6, 1.05, 12.2, 0.5, sub, size=14, color=GREY)
        _tb(s, 0.6, 7.0, 9, 0.3, "Simulated loyalty data for portfolio purposes. Customer segmentation, churn and CLV.",
            size=9, color=GREY)
        _tb(s, 12.2, 7.0, 0.6, 0.3, str(n[0]), size=9, color=GREY, align=PP_ALIGN.RIGHT)
        return s

    def img(s, name, x, y, w):
        s.shapes.add_picture(str(config.CHART_DIR / name), Inches(x), Inches(y), width=Inches(w))

    ch, roi, c, k = r["churn"], r["roi"], r["clv"], r["kpis"]
    chosen = ch.cv_table[ch.cv_table.chosen].model.iloc[0]
    tm = ch.test_metrics.set_index("model").loc[chosen]
    plan = roi[roi.save_rate == config.PLANNING_SAVE_RATE].set_index("strategy")
    rec = plan.loc["CLV x risk rules (recommended)"]
    ev = plan.loc["Expected-value targeting, HKD 20 (benchmark)"]
    blanket = plan.loc["Blanket: everyone, HKD 20"]
    low = roi[roi.save_rate == min(config.SAVE_RATES)].set_index("strategy").loc["CLV x risk rules (recommended)"]
    ie = r["issue_effect"].set_index(["shopper_type", "issue_status"]).churn_rate_next_90d
    iss_lo = ie.loc[("mainly in store", "no recent issue")]
    iss_hi = ie.loc[("mainly in store", "service issue in last 90 days")]
    on_lo = ie.loc[("online-heavy (25%+ of trips online)", "no recent issue")]
    on_hi = ie.loc[("online-heavy (25%+ of trips online)", "service issue in last 90 days")]

    s = prs.slides.add_slide(blank)
    n[0] += 1
    _rect(s, 0, 0, 13.333, 7.5, NAVY)
    _tb(s, 0.9, 2.2, 11.5, 1.2, "Who to Keep, and How", size=40, color=WHITE, bold=True)
    _tb(s, 0.9, 3.3, 11.5, 0.9, "Customer segmentation, churn prediction and lifetime value for retention targeting",
        size=20, color=RGBColor(0xDD, 0xE6, 0xF0))
    _tb(s, 0.9, 5.6, 11.5, 0.9, ["Pustak Poudel", f"Simulated supermarket loyalty programme: {config.N_CUSTOMERS:,} "
                                 "members, 2024 to 2025"], size=14, color=RGBColor(0xDD, 0xE6, 0xF0))

    s = slide("Summary")
    _tb(s, 0.6, 1.5, 12.2, 5.4, [
        f"Value is concentrated::the top 20% of active customers by CLV produce {k['top20_clv_share']:.0%} of next-quarter "
        f"margin; RFM Champions are {k['champ_cust']:.0%} of customers but {k['champ_spend']:.0%} of spend.",
        f"Churn is predictable::the model ranks next-quarter churners well (out-of-time AUC {tm.test_auc:.2f}); "
        f"the riskiest 20% of customers contain {tm.churners_caught_top_20pct:.0%} of churners.",
        "Early warning signs::days since last visit, fewer visits in the last 90 days than the 90 before, and a recent "
        f"service issue, which roughly doubles churn ({iss_lo:.0%} to {iss_hi:.0%} for mainly in-store shoppers).",
        f"Targeting rule::offer vouchers only where risk is medium or high, sized by CLV. {int(rec.customers_targeted):,} "
        f"customers, cost HKD {rec.campaign_cost / 1e3:,.1f}k.",
        f"ROI::at a {config.PLANNING_SAVE_RATE:.0%} save rate the rules return {rec.realised_roi:.1f}x their cost "
        f"(net HKD {rec.realised_net / 1e3:,.0f}k) vs {blanket.realised_roi:.1f}x for a blanket offer. Even at a "
        f"{min(config.SAVE_RATES):.0%} save rate they return {low.realised_roi:.1f}x.",
        "Next step::a randomised holdout test to measure the real save rate before scaling.",
    ], size=15)

    s = slide("Who our customers are", "RFM quintile segments (SQL) and behavioural K-Means clusters")
    img(s, "rfm_segments.png", 0.4, 1.5, 6.6)
    img(s, "segment_profiles.png", 7.1, 1.6, 5.9)
    _tb(s, 7.1, 4.2, 5.9, 2.6, [
        f"K-Means on 6 scaled behaviour features; k = {r['k']} chosen by silhouette score.",
        "RFM tells us who is valuable and slipping; K-Means tells us how they shop, which shapes the offer "
        "(for example basket-builder vouchers for big-basket shoppers, delivery credits for online-first).",
    ], size=12, color=DARK)

    s = slide("Predicting churn next quarter",
              f"Trained on the {config.TRAIN_CUTOFF} snapshot, tested on customers one quarter later "
              f"({config.SCORE_CUTOFF}); churn = no purchase in 90 days")
    img(s, "roc_curves.png", 0.4, 1.55, 4.6)
    img(s, "feature_importance.png", 5.1, 1.55, 5.0)
    t = ch.test_metrics[["model", "test_auc", "test_pr_auc", "top_decile_lift"]].copy()
    t.columns = ["Model", "AUC", "PR-AUC", "Top-decile lift"]
    for col in ["AUC", "PR-AUC"]:
        t[col] = t[col].map("{:.3f}".format)
    t["Top-decile lift"] = t["Top-decile lift"].map("{:.1f}x".format)
    _table(s, t, 0.6, 5.35, 9.4, 1.3, size=10)
    _tb(s, 10.3, 1.6, 2.7, 5.2, [
        f"Chosen::{chosen}, by 5-fold CV AUC.",
        "Honest note::the logistic baseline performs about as well, so the gain from boosting is small here; "
        "the signal is mostly recency and visit trend.",
    ], size=11)

    s = slide("Targeting: value x risk", "Each active customer placed by churn risk and CLV if retained")
    img(s, "clv_risk_targeting.png", 0.4, 1.5, 7.2)
    m = r["matrix"]
    mt = m[m.risk_tier != "Low"][["clv_tier", "risk_tier", "customers", "avg_p_churn", "value_at_risk", "action"]].copy()
    mt.columns = ["CLV", "Risk", "Customers", "Avg risk", "Value at risk", "Action"]
    mt["Avg risk"] = mt["Avg risk"].map("{:.0%}".format)
    mt["Value at risk"] = mt["Value at risk"].map(lambda v: f"HKD {v / 1e3:,.0f}k")
    _table(s, mt, 7.8, 1.6, 5.2, 3.2, size=9)
    _tb(s, 7.8, 5.1, 5.2, 1.8, [
        "Low-risk customers get nothing: a voucher would mostly subsidise people who stay anyway.",
        "Value at risk = churn probability x CLV if retained.",
    ], size=11, color=GREY)

    s = slide("Retention ROI scenarios", f"Backtest on actual churn outcomes; value of a save = {config.SAVE_VALUE_QUARTERS} "
              f"quarters of margin; voucher redemption {config.REDEMPTION_RATE:.0%}")
    img(s, "retention_roi.png", 0.4, 1.5, 7.6)
    piv = roi.pivot_table(index="strategy", columns="save_rate", values="realised_net").reindex(plan.index)
    piv = piv.map(lambda v: f"{v / 1e3:,.0f}k")
    piv.columns = [f"Net @ {sr:.0%} save" for sr in piv.columns]
    piv = piv.reset_index().rename(columns={"strategy": "Strategy"})
    _table(s, piv, 8.2, 1.6, 4.8, 3.6, size=9)
    _tb(s, 8.2, 5.4, 4.8, 1.5, [
        f"Rules: best return per dollar. Expected-value targeting: largest net value "
        f"(HKD {ev.realised_net / 1e3:,.0f}k) but {ev.campaign_cost / rec.campaign_cost:.1f}x the cost.",
    ], size=11, color=DARK)

    s = slide("Recommendations")
    _tb(s, 0.6, 1.5, 6.2, 5.3, [
        "Launch the CLV x risk offer::HKD 50 personal offers for high-CLV customers at risk, HKD 20 vouchers for "
        "medium-CLV or high-risk customers, digital nudges for the rest at medium risk.",
        f"Fix service recovery::a service issue in the last 90 days raises churn from {iss_lo:.0%} to {iss_hi:.0%} "
        f"(in store) and from {on_lo:.0%} to {on_hi:.0%} (online-heavy). Trigger an apology credit within 48 hours "
        "of a failed delivery or complaint.",
        "Watch the early warning signs::weekly alert when a regular's days since last visit exceeds twice their usual gap.",
        "Rescore monthly::refresh features in SQL, rescore, and track AUC and calibration.",
    ], size=14)
    _tb(s, 7.1, 1.5, 5.7, 5.3, [
        "Test design::",
        "Randomly hold out 20% of targeted customers as a control group for 90 days. Save rate = churn(control) "
        "minus churn(offer). This replaces the assumed 5 to 20% with a measured number.",
        "Limitations::",
        "Simulated data. Save rates are assumptions. CLV is a simple retention-based formula without spend growth "
        "or seasonality. An uplift model (who responds to the offer) would target better than a churn model "
        "(who is at risk) once test data exists.",
    ], size=12)
    prs.save(path)
    return str(path)
