"""Task 19 / B13: RFM segmentation of recipient accounts (course chapter 5).

PaySim senders (nameOrig) almost never repeat (about 0.3% of rows), so RFM is built on
recipients (nameDest), which repeat often. Everything is computed on the train period
(step <= TRAIN_MAX_STEP) only.

  R  hours since the recipient last received money (reference = first step after train)
  F  number of transactions received
  M  total amount received

Two choices differ from a textbook RFM:
  * Merchant recipients (names starting with "M") only receive PAYMENT, which never has fraud
    in PaySim. They are reported separately and left out of the quintiles, so they do not
    dilute the scores of customer recipients.
  * F and M describe the whole train period, so "received only one transaction" is only known
    afterwards. The segment that looks risky is therefore turned into a rule that can be
    checked at payment time (first time we see this recipient AND amount above the train M
    cutoff) and that rule is measured on the validation period, which RFM never saw.

Run:  python -m src.eda.run_rfm
Out:  reports/rfm_summary.json, reports/figures/rfm_segments.png, docs/rfm_analysis.md
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import TRAIN_MAX_STEP, VAL_MAX_STEP
from src.eda.raw_paysim import DOCS_DIR, FIGURES_DIR, REPORTS_DIR, load_raw, report_metadata

RFM_SUMMARY_PATH = f"{REPORTS_DIR}/rfm_summary.json"
RFM_FIGURE_PATH = f"{FIGURES_DIR}/rfm_segments.png"
RFM_REPORT_PATH = f"{DOCS_DIR}/rfm_analysis.md"
REVIEW_CAPACITY = 0.05  # guardrail from the KPI tree


def compute_rfm_table(train: pd.DataFrame) -> pd.DataFrame:
    """One row per recipient with R, F, M, fraud stats and 1-5 quintile scores (customers only)."""
    need = {"nameDest", "step", "amount", "isFraud"}
    if missing := need - set(train.columns):
        raise ValueError(f"missing columns for RFM: {sorted(missing)}")
    if train.empty:
        raise ValueError("train data is empty")

    ref_step = int(train["step"].max()) + 1
    work = train[["nameDest", "step", "amount", "isFraud"]].copy()
    work["fraud_amount"] = work["amount"] * work["isFraud"]
    rfm = work.groupby("nameDest", sort=False).agg(
        last_step=("step", "max"),
        F=("step", "size"),
        M=("amount", "sum"),
        fraud_count=("isFraud", "sum"),
        fraud_amount=("fraud_amount", "sum"),
    ).reset_index()
    rfm["R"] = ref_step - rfm["last_step"]
    rfm["is_merchant"] = rfm["nameDest"].str.startswith("M").astype(bool)

    cust = ~rfm["is_merchant"]
    for col, asc in (("R", False), ("F", True), ("M", True)):
        # rank(method="first") breaks ties so qcut can make 5 equal-sized groups
        ranks = rfm.loc[cust, col].rank(method="first", ascending=asc)
        rfm.loc[cust, f"{col}_score"] = pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)
    for col in ("R_score", "F_score", "M_score"):
        rfm[col] = rfm[col].astype("Int8")
    rfm["rfm_cell"] = (
        rfm["R_score"].astype(str) + rfm["F_score"].astype(str) + rfm["M_score"].astype(str)
    ).where(cust)

    m = rfm["M_score"].fillna(0).astype(int)
    m_tier = np.select([(m == 5).to_numpy(), m.isin([3, 4]).to_numpy()], ["high", "mid"], "low")
    rfm["segment"] = np.where(
        rfm["is_merchant"],
        "Merchant (M*)",
        np.where(rfm["F"] == 1, "One-shot", "Repeat") + " / " + pd.Series(m_tier, index=rfm.index) + " value",
    )
    return rfm


def _segment_stats(sub: pd.DataFrame, base_rate: float, total_fraud_amt: float, n_tx: int, n_acc: int) -> Dict[str, Any]:
    tx, fr, amt = int(sub["F"].sum()), int(sub["fraud_count"].sum()), float(sub["fraud_amount"].sum())
    rate = fr / tx if tx else 0.0
    return {
        "recipients": int(len(sub)),
        "recipient_share_pct": round(100 * len(sub) / n_acc, 2),
        "transactions": tx,
        "tx_share_pct": round(100 * tx / n_tx, 2),
        "fraud_count": fr,
        "fraud_rate_pct": round(100 * rate, 4),
        "lift_vs_train": round(rate / base_rate, 2),
        "fraud_amount": round(amt, 2),
        "fraud_amount_share_pct": round(100 * amt / total_fraud_amt, 2),
    }


def realtime_rule_check(df: pd.DataFrame, m_cutoff: float, start_step: int, end_step: int) -> Dict[str, Any]:
    """Measure 'new recipient AND amount > cutoff' on steps [start_step, end_step].

    'New' means the recipient has not appeared in any earlier row (from step 1, file order),
    which is known at payment time. Only rows in the evaluation window are scored.
    """
    is_new = ~df["nameDest"].duplicated(keep="first")
    win = (df["step"] >= start_step) & (df["step"] <= end_step)
    ev = df.loc[win].assign(is_new=is_new[win].to_numpy(), big=(df.loc[win, "amount"] > m_cutoff).to_numpy())
    n, n_fraud = len(ev), int(ev["isFraud"].sum())
    base = n_fraud / n
    fraud_amt = float((ev["amount"] * ev["isFraud"]).sum())

    def _rule(mask: pd.Series, name: str) -> Dict[str, Any]:
        k, f = int(mask.sum()), int(ev.loc[mask, "isFraud"].sum())
        return {
            "rule": name,
            "flagged_tx": k,
            "flagged_share_pct": round(100 * k / n, 3),
            "fraud_caught": f,
            "fraud_rate_pct": round(100 * f / k, 4) if k else 0.0,
            "lift_vs_window": round((f / k) / base, 2) if k else 0.0,
            "fraud_count_recall_pct": round(100 * f / n_fraud, 2),
            "fraud_amount_recall_pct": round(100 * float((ev.loc[mask, "amount"] * ev.loc[mask, "isFraud"]).sum()) / fraud_amt, 2),
        }

    return {
        "window": f"steps {start_step}-{end_step}",
        "transactions": n,
        "fraud_count": n_fraud,
        "fraud_rate_pct": round(100 * base, 4),
        "m_cutoff": round(m_cutoff, 2),
        "rules": [
            _rule(ev["is_new"], "new recipient"),
            _rule(ev["big"], f"amount > {m_cutoff:,.0f}"),
            _rule(ev["is_new"] & ev["big"], f"new recipient AND amount > {m_cutoff:,.0f}"),
        ],
    }


def _plot(fm: pd.DataFrame, seg: List[Dict[str, Any]], base_pct: float, n_cust_tx: int, path: str) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1.15]})

    rate = fm.pivot(index="F_score", columns="M_score", values="fraud_rate_pct")
    n = fm.pivot(index="F_score", columns="M_score", values="transactions")
    annot = rate.round(3).astype(str) + "%\nn=" + n.map(lambda v: f"{v/1e3:.0f}k" if v >= 1e3 else str(v))
    sns.heatmap(rate, annot=annot, fmt="", cmap="YlOrRd", ax=axes[0], cbar_kws={"label": "fraud rate (%)"}, annot_kws={"size": 8})
    axes[0].invert_yaxis()
    axes[0].set_title(f"Fraud rate by F and M quintile\ncustomer recipients, train steps 1-{TRAIN_MAX_STEP}, n = {n_cust_tx:,} transactions")
    axes[0].set_xlabel("M score (1 = lowest total received, 5 = highest)")
    axes[0].set_ylabel("F score (1 = fewest transactions, 5 = most)")

    s = pd.DataFrame(seg).sort_values("fraud_rate_pct")
    colors = ["#b23a3a" if v >= 3 else "#d98b2b" if v >= 1.2 else "#4a78a8" for v in s["lift_vs_train"]]
    bars = axes[1].barh(s["segment"], s["fraud_rate_pct"], color=colors)
    axes[1].axvline(base_pct, color="black", ls="--", lw=1, label=f"train average {base_pct:.4f}%")
    xmax = s["fraud_rate_pct"].max()
    for b, lift, tx, share in zip(bars, s["lift_vs_train"], s["transactions"], s["fraud_amount_share_pct"]):
        axes[1].text(b.get_width() + xmax * 0.02, b.get_y() + b.get_height() / 2,
                     f"{lift:.2f}x | n={tx:,} | {share:.1f}% of fraud amount", va="center", fontsize=8)
    axes[1].set_xlim(0, xmax * 1.75)
    axes[1].set_xlabel("fraud rate (%)")
    axes[1].set_title(f"Fraud rate by recipient segment\nall recipients, train steps 1-{TRAIN_MAX_STEP}")
    axes[1].legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def run_rfm() -> Dict[str, Any]:
    df = load_raw(columns=("step", "type", "amount", "nameDest", "isFraud"), max_step=VAL_MAX_STEP)
    train = df.loc[df["step"] <= TRAIN_MAX_STEP]
    n_tx, n_fraud = len(train), int(train["isFraud"].sum())
    base = n_fraud / n_tx
    total_fraud_amt = float((train["amount"] * train["isFraud"]).sum())

    rfm = compute_rfm_table(train)
    cust = rfm.loc[~rfm["is_merchant"]]
    n_acc = len(rfm)
    m_cutoffs = {f"M{q}_max": round(float(cust.loc[cust["M_score"] == q, "M"].max()), 2) for q in range(1, 6)}
    m5_floor = m_cutoffs["M4_max"]

    seg_order = [f"{f} / {m} value" for f in ("One-shot", "Repeat") for m in ("high", "mid", "low")] + ["Merchant (M*)"]
    segments = [{"segment": s, **_segment_stats(rfm[rfm["segment"] == s], base, total_fraud_amt, n_tx, n_acc)} for s in seg_order]

    fm_rows = []
    for fs in range(1, 6):
        for ms in range(1, 6):
            sub = cust[(cust["F_score"] == fs) & (cust["M_score"] == ms)]
            fm_rows.append({"F_score": fs, "M_score": ms, **_segment_stats(sub, base, total_fraud_amt, n_tx, n_acc)})
    fm = pd.DataFrame(fm_rows)

    cells = (cust.groupby("rfm_cell").agg(recipients=("nameDest", "size"), transactions=("F", "sum"),
                                          fraud_count=("fraud_count", "sum"), fraud_amount=("fraud_amount", "sum"))
             .reset_index())
    cells["fraud_rate_pct"] = (100 * cells["fraud_count"] / cells["transactions"]).round(4)
    cells["lift_vs_train"] = (cells["fraud_rate_pct"] / (100 * base)).round(2)
    top_cells = cells[cells["transactions"] >= 500].sort_values("fraud_rate_pct", ascending=False).head(10)

    rule_check = realtime_rule_check(df, m5_floor, TRAIN_MAX_STEP + 1, VAL_MAX_STEP)
    combo = rule_check["rules"][2]

    summary: Dict[str, Any] = {
        **report_metadata(),
        "data": "raw PaySim CSV (independent of the synthetic data version)",
        "entity": "nameDest (recipient)",
        "train_steps": f"1-{TRAIN_MAX_STEP}",
        "train_transactions": n_tx,
        "train_fraud_count": n_fraud,
        "train_fraud_rate_pct": round(100 * base, 4),
        "train_fraud_amount": round(total_fraud_amt, 2),
        "recipients": n_acc,
        "customer_recipients": int(len(cust)),
        "merchant_recipients": int(rfm["is_merchant"].sum()),
        "merchant_fraud_count": int(rfm.loc[rfm["is_merchant"], "fraud_count"].sum()),
        "customer_recipients_with_F_eq_1_pct": round(100 * float((cust["F"] == 1).mean()), 2),
        "nameOrig_note": "Senders are not used: nameOrig repeats in about 0.3% of rows (EDA stage 7).",
        "m_cutoffs_customer": m_cutoffs,
        "segments": segments,
        "fm_quintile_grid": fm_rows,
        "top_rfm_cells_min_500_tx": top_cells.to_dict(orient="records"),
        "realtime_rule_on_validation": rule_check,
        "review_capacity_share": REVIEW_CAPACITY,
        "recommendation": (
            f"Send payments to a recipient seen for the first time with amount above {m5_floor:,.0f} "
            f"(the train M5 cutoff) to review or step-up OTP. On the validation period this rule flags "
            f"{combo['flagged_share_pct']}% of transactions, has a fraud rate {combo['lift_vs_window']}x the average and "
            f"covers {combo['fraud_count_recall_pct']}% of fraud cases and {combo['fraud_amount_recall_pct']}% of fraud amount. "
            "It is a simple rule for analysts and a check on the model's counterparty features "
            "(dest_is_new_counterparty, dest_hist_tx_count), not a replacement for the model."
        ),
    }

    _plot(fm, segments, 100 * base, int(cust["F"].sum()), RFM_FIGURE_PATH)
    Path(RFM_SUMMARY_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(RFM_SUMMARY_PATH).write_text(json.dumps(summary, indent=2, default=float))
    _write_report(summary)
    return summary


def _write_report(s: Dict[str, Any]) -> None:
    seg_rows = "\n".join(
        f"| {r['segment']} | {r['recipients']:,} ({r['recipient_share_pct']}%) | {r['transactions']:,} ({r['tx_share_pct']}%) | "
        f"{r['fraud_count']:,} | {r['fraud_rate_pct']:.4f}% | {r['lift_vs_train']}x | {r['fraud_amount_share_pct']}% |"
        for r in s["segments"]
    )
    cell_rows = "\n".join(
        f"| {r['rfm_cell']} | {r['recipients']:,} | {r['transactions']:,} | {r['fraud_count']:,} | {r['fraud_rate_pct']:.4f}% | {r['lift_vs_train']}x |"
        for r in s["top_rfm_cells_min_500_tx"]
    )
    rc = s["realtime_rule_on_validation"]
    rule_rows = "\n".join(
        f"| {r['rule']} | {r['flagged_tx']:,} ({r['flagged_share_pct']}%) | {r['fraud_caught']:,} | {r['fraud_rate_pct']:.4f}% | "
        f"{r['lift_vs_window']}x | {r['fraud_count_recall_pct']}% | {r['fraud_amount_recall_pct']}% |"
        for r in rc["rules"]
    )
    c = s["m_cutoffs_customer"]
    md = f"""# RFM Analysis of Recipient Accounts (Task 19 / B13)

**Owner:** P2 (Data Analyst) · **Numbers:** `reports/rfm_summary.json`, generated by `python -m src.eda.run_rfm` from the raw PaySim CSV. Do not edit this page by hand; rerun the script.

## 1. Set-up

- **Entity:** recipient account (`nameDest`). {s['nameOrig_note']}
- **Period:** train steps {s['train_steps']} only: {s['train_transactions']:,} transactions, {s['train_fraud_count']:,} fraud ({s['train_fraud_rate_pct']:.4f}%).
- **R** = hours since the recipient last received money, **F** = number of transactions received, **M** = total amount received. Each is scored 1-5 by quintile, 5 being the most recent, most frequent or highest.
- **Merchants are kept apart.** {s['merchant_recipients']:,} of the {s['recipients']:,} recipients are merchants (`M*`). They only receive PAYMENT and have {s['merchant_fraud_count']} fraud, so they are not scored. Quintiles are computed on the {s['customer_recipients']:,} customer recipients.
- **Ties:** {s['customer_recipients_with_F_eq_1_pct']}% of customer recipients received exactly one transaction, so the F quintiles split identical values arbitrarily. The segments below therefore use F = 1 against F ≥ 2 directly, together with M tiers (high = M5, above {c['M4_max']:,.0f}; mid = M3-M4; low = M1-M2).

## 2. Fraud rate by segment (train)

| Segment | Recipients | Transactions | Fraud | Fraud rate | Lift vs train | Share of fraud amount |
|---|---:|---:|---:|---:|---:|---:|
{seg_rows}

![RFM segments](../reports/figures/rfm_segments.png)

## 3. Riskiest exact R-F-M cells (customer recipients, at least 500 transactions)

| R F M | Recipients | Transactions | Fraud | Fraud rate | Lift |
|---|---:|---:|---:|---:|---:|
{cell_rows}

## 4. Turning the segment into a rule usable at payment time

F and M describe the whole train period, so "this recipient only ever received one payment" is only known afterwards. The real-time version is: **this is the first payment we have seen to this recipient, and the amount is above the train M5 cutoff ({rc['m_cutoff']:,.0f}).** It is measured on the validation period ({rc['window']}: {rc['transactions']:,} transactions, {rc['fraud_count']:,} fraud, {rc['fraud_rate_pct']:.4f}%), which the RFM table never saw.

| Rule | Flagged (share) | Fraud caught | Fraud rate | Lift | Share of fraud cases | Share of fraud amount |
|---|---:|---:|---:|---:|---:|---:|
{rule_rows}

The review capacity in the KPI tree is {100 * s['review_capacity_share']:.0f}% of transactions.

## 5. Recommendation

{s['recommendation']}

## 6. Limitations

- PaySim recipients are simulated. In a real shop the recipient would be the merchant or the seller's payout account, so the same segment would need to be rebuilt on the platform's own account IDs.
- RFM uses original PaySim columns in both versions. This report was generated with the {s['data_version']} pipeline context.
- "First time seen" is measured from step 1 of this dataset. A real platform has a longer history, so fewer recipients would look new.
"""
    Path(RFM_REPORT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(RFM_REPORT_PATH).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    out = run_rfm()
    print(out["recommendation"])
