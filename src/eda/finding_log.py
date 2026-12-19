"""Task 7 / B11: EDA questions tied to the KPI tree, and the finding log (raw PaySim columns).

The finding log follows the course format: each row has a fact with its denominator,
a data-quality issue, what it means for the business, an open question, and the next
action. Every number is computed here from the raw CSV or read from reports/eda_tests.json
and reports/rfm_summary.json, so run hypothesis_tests and run_rfm first.

The v2 run adds value concentration and volume from the cleaned validation and test splits.

Run:  python -m src.eda.finding_log
Out:  reports/eda_findings.csv, reports/eda_findings_facts.json, and the
      "EDA questions" and "Finding log" sections of docs/eda_report.md
"""

from __future__ import annotations

import csv
import json
import re
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import (COST_CONFIG, DATA_VERSION, MODELING_SUMMARY_PATH, PROCESSED_DATA_DIR,
                        TEST_IN_REGIME_MAX_STEP, TRAIN_MAX_STEP, VAL_MAX_STEP)
from src.eda.hypothesis_tests import EDA_TESTS_PATH
from src.eda.ops_evidence import collect_eda_evidence
from src.eda.raw_paysim import DOCS_DIR, FIGURES_DIR, REPORTS_DIR, load_raw, report_metadata
from src.eda.run_rfm import RFM_SUMMARY_PATH

FINDINGS_CSV = f"{REPORTS_DIR}/eda_findings.csv"
FACTS_JSON = f"{REPORTS_DIR}/eda_findings_facts.json"
EDA_REPORT_MD = f"{DOCS_DIR}/eda_report.md"
KPI_TREE_JSON = f"{REPORTS_DIR}/kpi_tree.json"

QUESTIONS = [
    ("Q1", "D1 missed fraud loss",
     "Where is fraud concentrated by transaction type and by amount, counted both in cases and in money?"),
    ("Q2", "D1, L1 drift",
     "How do the fraud rate and traffic change over time, and is there a change of regime?"),
    ("Q3", "D3 false-decline friction (and D2 review cost)",
     "Which signals separate fraud without blocking more genuine customers, and does the existing rule already do this?"),
    ("Q4", "Data quality and leakage",
     "Are there data errors, or fields only known after the payment, that would make the model look better than it is?"),
]

COLUMNS = ["finding_id", "question", "kpi_node", "eda_stage", "source",
           "fact", "quality_issue", "business_meaning", "open_question", "next_action"]


def _pct(a: float, b: float, d: int = 4) -> str:
    return f"{100 * a / b:.{d}f}%"


def _rates(df: pd.DataFrame, key: pd.Series) -> Dict[str, Dict[str, Any]]:
    g = df.groupby(key, observed=True)["isFraud"].agg(["size", "sum"])
    base = df["isFraud"].mean()
    return {str(k): {"tx": int(v["size"]), "fraud": int(v["sum"]), "rate_pct": round(100 * v["sum"] / v["size"], 4),
                     "lift": round((v["sum"] / v["size"]) / base, 2)} for k, v in g.iterrows()}


def compute_facts(df: pd.DataFrame) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    n, fraud = len(df), df["isFraud"] == 1
    f["n"], f["n_fraud"] = n, int(fraud.sum())

    # Q1: types and amounts
    by_type = df.groupby("type", observed=True)["isFraud"].agg(["size", "sum"])
    f["by_type"] = {t: {"tx": int(r["size"]), "fraud": int(r["sum"])} for t, r in by_type.iterrows()}
    no_fraud_types = [t for t, r in f["by_type"].items() if r["fraud"] == 0]
    f["no_fraud_types"] = no_fraud_types
    f["no_fraud_type_tx"] = int(sum(f["by_type"][t]["tx"] for t in no_fraud_types))
    f["total_amount"] = float(df["amount"].sum())
    f["fraud_amount"] = float(df.loc[fraud, "amount"].sum())
    p99 = float(df["amount"].quantile(0.99))
    top = df["amount"] > p99
    f["amount_p99"] = p99
    f["top1pct_tx"], f["top1pct_fraud"] = int(top.sum()), int((top & fraud).sum())
    f["top1pct_lift"] = round((f["top1pct_fraud"] / f["top1pct_tx"]) / (f["n_fraud"] / n), 2)
    f["fraud_amount_max"] = float(df.loc[fraud, "amount"].max())
    f["fraud_at_max"] = int((fraud & (df["amount"] == f["fraud_amount_max"])).sum())
    f["legit_amount_max"] = float(df.loc[~fraud, "amount"].max())
    f["legit_above_fraud_max"] = int((~fraud & (df["amount"] > f["fraud_amount_max"])).sum())
    qs = df["amount"].quantile([0.5, 0.9, 0.95, 0.99]).to_numpy()
    band = pd.cut(df["amount"], [-np.inf, *qs, np.inf], labels=["<p50", "p50-p90", "p90-p95", "p95-p99", ">p99"])
    f["amount_bands"] = _rates(df, band)

    # Q2: time
    hour = df["step"] % 24
    night = hour.between(0, 5)
    f["night_tx"], f["night_fraud"] = int(night.sum()), int((night & fraud).sum())
    pre = df["step"] <= 400
    f["max_step"] = int(df["step"].max())
    f["pre_tx_per_hour"] = round(pre.sum() / 400, 0)
    f["post_tx_per_hour"] = round((~pre).sum() / (df["step"].max() - 400), 0)
    f["pre_fraud_per_hour"] = round((pre & fraud).sum() / 400, 2)
    f["post_fraud_per_hour"] = round(((~pre) & fraud).sum() / (df["step"].max() - 400), 2)

    f["night_lift"] = round((f["night_fraud"] / f["night_tx"]) / (f["n_fraud"] / n), 2)
    f["hour_rates"] = _rates(df, hour)

    # Notebook step 4: inside TRANSFER + CASH_OUT
    rails = df["type"].isin(["TRANSFER", "CASH_OUT"])
    r = df.loc[rails]
    f["rails_tx"], f["rails_fraud"] = int(rails.sum()), int(r["isFraud"].sum())
    f["rails_sender_balance_bands"] = _rates(r, pd.cut(r["oldbalanceOrg"], [-1, 0, 1e4, 1e5, 1e6, np.inf],
                                                       labels=["0", "0-10k", "10k-100k", "100k-1M", ">1M"]))
    is_new = (~df["nameDest"].duplicated(keep="first")).loc[r.index]
    f["rails_new_recipient"] = _rates(r, is_new.map({True: "new recipient", False: "seen before"}))

    # Q3: legacy rule isFlaggedFraud, and its cost on the test split as a baseline for the evaluation gate
    flagged = df["isFlaggedFraud"] == 1
    f["flagged_tx"], f["flagged_fraud"] = int(flagged.sum()), int((flagged & fraud).sum())
    f["legacy_rule_cost"] = {}
    for name, lo, hi in (("val", TRAIN_MAX_STEP + 1, VAL_MAX_STEP), ("test", VAL_MAX_STEP + 1, TEST_IN_REGIME_MAX_STEP)):
        w = df["step"].between(lo, hi)
        missed = w & fraud & ~flagged
        false_block = w & ~fraud & flagged
        missed_cost = float((df.loc[missed, "amount"] + COST_CONFIG.chargeback_fee_usd).sum())
        f["legacy_rule_cost"][name] = {
            "steps": f"{lo}-{hi}",
            "policy": "block if isFlaggedFraud = 1, approve everything else, no review",
            "frauds": int((w & fraud).sum()),
            "frauds_blocked": int((w & fraud & flagged).sum()),
            "missed_fraud_cost_usd": round(missed_cost, 2),
            "false_decline_cost_usd": round(float(false_block.sum()) * COST_CONFIG.false_decline_friction_cost_usd, 2),
            "total_cost_usd": round(missed_cost + float(false_block.sum()) * COST_CONFIG.false_decline_friction_cost_usd, 2),
        }

    # Q4: quality and leakage
    f["amount_le_0"], f["amount_le_0_fraud"] = int((df["amount"] <= 0).sum()), int(((df["amount"] <= 0) & fraud).sum())
    drain = (df["amount"] - df["oldbalanceOrg"]).abs() < 1
    f["exact_drain_fraud"], f["exact_drain_legit"] = int((drain & fraud).sum()), int((drain & ~fraud).sum())
    err = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    auc = float(roc_auc_score(df["isFraud"], err.abs()))
    f["error_balance_orig_auc_raw"] = round(auc, 4)
    f["error_balance_orig_auc"] = round(max(auc, 1 - auc), 4)  # direction-free: fraud has the SMALLER error
    f["error_balance_orig_fraud_has_smaller_error"] = auc < 0.5
    mism = (df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]).abs() > 1
    f["orig_balance_mismatch_tx"] = int(mism.sum())
    merch = df["nameDest"].str.startswith("M")
    f["merchant_tx"], f["merchant_fraud"] = int(merch.sum()), int((merch & fraud).sum())
    f["merchant_nonzero_dest_balance"] = int((merch & ((df["oldbalanceDest"] != 0) | (df["newbalanceDest"] != 0))).sum())
    f["nameOrig_repeat_pct"] = round(100 * float(df["nameOrig"].duplicated(keep=False).mean()), 2)
    f["nameDest_repeat_pct"] = round(100 * float(df["nameDest"].duplicated(keep=False).mean()), 2)
    return f


def build_findings(f: Dict[str, Any], tests: Dict[str, Any], rfm: Dict[str, Any], champion_test_cost: float | None) -> List[Dict[str, str]]:
    t = {x["id"]: x for x in tests["tests"]}
    ha, hb, hc = t["H-a"]["result"], t["H-b"]["result"], t["H-c"]["result"]
    bt = f["by_type"]
    rr = rfm["realtime_rule_on_validation"]["rules"][2]
    combo_seg = next(s for s in rfm["segments"] if s["segment"] == "One-shot / high value")
    leg = f["legacy_rule_cost"]["test"]
    model_source = "reports/modeling_summary.json" if f.get("data_version") == "v2" else "reports/kpi_tree.json"
    champ_txt = (f" The benchmark champion costs {champion_test_cost:,.0f} USD on the same split ({model_source})."
                 if champion_test_cost is not None else "")

    rows = [
        dict(question="Q1", kpi_node="D1", eda_stage="2 Imbalance and exposure", source="PaySim raw",
             fact=(f"All {f['n_fraud']:,} frauds are TRANSFER ({bt['TRANSFER']['fraud']:,}/{bt['TRANSFER']['tx']:,} = {_pct(bt['TRANSFER']['fraud'], bt['TRANSFER']['tx'])}) "
                   f"or CASH_OUT ({bt['CASH_OUT']['fraud']:,}/{bt['CASH_OUT']['tx']:,} = {_pct(bt['CASH_OUT']['fraud'], bt['CASH_OUT']['tx'])}). "
                   f"{', '.join(f['no_fraud_types'])} ({f['no_fraud_type_tx']:,}/{f['n']:,} = {_pct(f['no_fraud_type_tx'], f['n'], 2)} of rows) have 0 fraud. "
                   f"H-a: TRANSFER rate is {ha['risk_ratio']}x CASH_OUT (Cramer's V {ha['cramers_v']}, reports/eda_tests.json)."),
             quality_issue="PaySim only simulates fraud on two mobile-money rails; card or checkout fraud on PAYMENT does not exist in this data.",
             business_meaning="Review capacity should go to TRANSFER and CASH_OUT, with TRANSFER weighted more per transaction.",
             open_question="Would a real checkout see fraud on ordinary card payments, which here are always clean?",
             next_action="Report metrics overall and within TRANSFER + CASH_OUT; list the PAYMENT gap under Limitations."),
        dict(question="Q1", kpi_node="D1", eda_stage="3 Univariate and outliers", source="PaySim raw",
             fact=(f"Fraud is {_pct(f['n_fraud'], f['n'])} of transactions but {_pct(f['fraud_amount'], f['total_amount'], 2)} of money "
                   f"({f['fraud_amount']:,.0f}/{f['total_amount']:,.0f}). H-b: median fraud {hb['median_fraud']:,.0f} vs legit {hb['median_legit']:,.0f} "
                   f"(r = {hb['rank_biserial_r']:+}). Top 1% of amounts (> {f['amount_p99']:,.0f}, n = {f['top1pct_tx']:,}) "
                   f"hold {f['top1pct_fraud']:,} frauds, {f['top1pct_lift']}x the average rate."),
             quality_issue="Amount is extremely right-skewed; the review cost (4 USD) and false-decline cost (15 USD) are tiny next to it.",
             business_meaning="Missed fraud dominates the cost, so the queue should be ranked by expected loss (probability x amount).",
             open_question="Do the thresholds still hold if amounts are scaled to typical e-commerce order values?",
             next_action="Keep high-amount outliers (they are signal); pass to P4 for the cost sensitivity with an amount cap (task 13)."),
        dict(question="Q4", kpi_node="Quality, D1", eda_stage="3 Univariate and outliers", source="PaySim raw",
             fact=(f"The largest fraud amount is {f['fraud_amount_max']:,.0f} and {f['fraud_at_max']:,}/{f['n_fraud']:,} frauds "
                   f"({_pct(f['fraud_at_max'], f['n_fraud'], 2)}) sit exactly at it."),
             quality_issue=(f"Simulator cap: fraud never goes above {f['fraud_amount_max']:,.0f}, while {f['legit_above_fraud_max']:,} legit "
                            f"transactions do (largest {f['legit_amount_max']:,.0f})."),
             business_meaning="A model can learn 'amount = 10M means fraud', which would not transfer to real data.",
             open_question="How much of the model's recall on large frauds comes from this cap?",
             next_action="Flag to P3 for the leakage checklist (task 18); mention in Limitations."),
        dict(question="Q2", kpi_node="D1, L1", eda_stage="7 Time", source="PaySim raw",
             fact=(f"Steps 1-400: {f['pre_tx_per_hour']:,.0f} tx and {f['pre_fraud_per_hour']} frauds per hour. "
                   f"Steps 401-{f['max_step']}: {f['post_tx_per_hour']:,.0f} tx and {f['post_fraud_per_hour']} frauds per hour. "
                   f"H-c: fraud rate {hc['groups']['up_to_step_400']['fraud_rate_pct']}% -> {hc['groups']['after_step_400']['fraud_rate_pct']}% "
                   f"({hc['risk_ratio']}x, Cramer's V {hc['cramers_v']})."),
             quality_issue="Legitimate traffic collapses after step 400 while fraud keeps its pace: a simulator change, not a market event.",
             business_meaning="Thresholds tuned on the first period will see a much higher fraud share later; the review queue fills faster.",
             open_question="Does the 5% review cap still hold on steps 401-743?",
             next_action="Keep the time split (train 1-280, val 281-340, test 341-400) and use 401-743 for monitoring (task 14)."),
        dict(question="Q2", kpi_node="D3, L2", eda_stage="7 Time", source="PaySim raw",
             fact=(f"Hours 0-5 (step mod 24) hold {f['night_tx']:,}/{f['n']:,} = {_pct(f['night_tx'], f['n'], 2)} of transactions "
                   f"but {f['night_fraud']:,}/{f['n_fraud']:,} = {_pct(f['night_fraud'], f['n_fraud'], 1)} of fraud."),
             quality_issue="PaySim almost stops legitimate traffic at night while fraud continues: partly a simulator artefact.",
             business_meaning="Night is a strong risk signal here, but blocking on time alone would hit genuine night shoppers.",
             open_question="Would night still be this risky on a platform with real 24-hour traffic?",
             next_action="Use hour of day only as a model feature, never as a stand-alone block rule."),
        dict(question="Q3", kpi_node="D1, D3", eda_stage="5 Leakage and rules", source="PaySim raw",
             fact=(f"The existing rule isFlaggedFraud flags {f['flagged_tx']:,} transactions and catches {f['flagged_fraud']:,}/{f['n_fraud']:,} frauds "
                   f"({_pct(f['flagged_fraud'], f['n_fraud'], 2)}). Used as the only control on the test split (steps {leg['steps']}), it would cost "
                   f"{leg['total_cost_usd']:,.0f} USD ({leg['frauds_blocked']}/{leg['frauds']} frauds blocked).{champ_txt}"),
             quality_issue="The rule is described as flagging transfers above 200,000, yet it fired only on these few rows.",
             business_meaning="The current rule protects close to nothing, so the approve-everything baseline is the realistic comparison.",
             open_question="Are there other existing controls (limits, velocity rules) not visible in PaySim?",
             next_action="Fill in the 'beats the legacy rule' line of the CRISP-DM evaluation gate; drop isFlaggedFraud from features."),
        dict(question="Q4", kpi_node="Quality, D1", eda_stage="5 Leakage and rules", source="PaySim raw",
             fact=(f"amount = oldbalanceOrg (within 1) for {f['exact_drain_fraud']:,}/{f['n_fraud']:,} = {_pct(f['exact_drain_fraud'], f['n_fraud'], 2)} of frauds "
                   f"vs {f['exact_drain_legit']:,}/{f['n'] - f['n_fraud']:,} = {_pct(f['exact_drain_legit'], f['n'] - f['n_fraud'])} of legit."),
             quality_issue="Simulator shortcut: PaySim fraud always empties the account to the cent.",
             business_meaning="A feature built on it gives near-perfect scores that would not exist in real payments.",
             open_question="Does the model rebuild this shortcut from amount and oldbalanceOrg anyway (top SHAP features)?",
             next_action="Keep the 3 shortcut features excluded; P3 tests a no-balance model in the ablation (task 11)."),
        dict(question="Q4", kpi_node="Quality", eda_stage="5 Leakage and rules", source="PaySim raw",
             fact=(f"The post-payment field |newbalanceOrig + amount - oldbalanceOrg| alone reaches ROC-AUC {f['error_balance_orig_auc']} on all {f['n']:,} rows "
                   f"({'fraud rows have the smaller error' if f['error_balance_orig_fraud_has_smaller_error'] else 'fraud rows have the larger error'}). "
                   f"Sender balances do not add up in {f['orig_balance_mismatch_tx']:,}/{f['n']:,} = {_pct(f['orig_balance_mismatch_tx'], f['n'], 2)} of rows."),
             quality_issue="newbalanceOrig and newbalanceDest are only known after the payment settles (leakage), and balances are often inconsistent.",
             business_meaning="A model using them would look strong offline and fail at checkout, where these fields do not exist yet.",
             open_question="Would a real gateway even know the sender's balance before the payment (oldbalanceOrg)?",
             next_action="Exclude newbalance* from features (done in cleaning); mark oldbalance* as 'needs attention' in the leakage checklist."),
        dict(question="Q4", kpi_node="Quality", eda_stage="1 Integrity", source="PaySim raw",
             fact=(f"{f['amount_le_0']} transactions have amount <= 0 and {f['amount_le_0_fraud']}/{f['amount_le_0']} of them are fraud. "
                   f"Merchant recipients (M*): {f['merchant_tx']:,} transactions, {f['merchant_fraud']} fraud, "
                   f"{f['merchant_nonzero_dest_balance']:,} with a non-zero recipient balance."),
             quality_issue="Zero-amount fraud rows are a simulator artefact; merchant balances are never recorded.",
             business_meaning="Dropping 'invalid' zero-amount rows during cleaning would delete real fraud examples.",
             open_question="How would a real system log a 0-value authorisation?",
             next_action="Keep amount <= 0 rows with a flag (cleaning); keep the merchant flag as a feature."),
        dict(question="Q3", kpi_node="D1, D2", eda_stage="7 Entities / RFM", source="PaySim raw",
             fact=(f"Senders (nameOrig) repeat in {f['nameOrig_repeat_pct']}% of rows, recipients (nameDest) in {f['nameDest_repeat_pct']}%. "
                   f"RFM on recipients: one-shot high-value recipients have a fraud rate {combo_seg['lift_vs_train']}x the train average, "
                   f"but 'one-shot' is only known afterwards. "
                   f"The real-time version (new recipient AND amount above the train M5 cutoff) flags {rr['flagged_share_pct']}% of validation transactions "
                   f"and covers {rr['fraud_count_recall_pct']}% of fraud cases and {rr['fraud_amount_recall_pct']}% of fraud amount (reports/rfm_summary.json)."),
             quality_issue="Sender IDs are almost unique, so sender history cannot be built from PaySim.",
             business_meaning="Recipient history is the usable behaviour signal: first payments to a new recipient with a large amount deserve review.",
             open_question="Do the model's counterparty features already capture this, or does the rule add something?",
             next_action="Share with P3 (dest_is_new_counterparty, dest_hist_* features); offer the rule to Fraud Ops as an explainable check."),
    ]
    if "fraud_value_concentration" in f:
        value = f["fraud_value_concentration"]["test"]
        workload = f["hourly_volume"]["test"]
        share = value["value_share"]["top_5_pct"]
        share_text = f"{share:.2%}" if share is not None else "not defined (no fraud value)"
        rows.extend([
            dict(question="Q1", kpi_node="D1", eda_stage="3 Fraud value concentration",
                 source="reports/eda_findings_facts.json",
                 fact=(f"The largest 5% of {value['fraud_cases']:,} confirmed fraud cases hold "
                       f"{share_text} of fraudulent amount in the in-regime test split."),
                 quality_issue="Amounts reflect the simulator. The denominator is confirmed fraud only.",
                 business_meaning="Case count and financial exposure can favor different review priorities.",
                 open_question="Will prioritizing expected losses save more USD for the same analyst hours?",
                 next_action="Compare case recall and value recall at equal review capacity."),
            dict(question="Q2", kpi_node="L1, L2", eda_stage="7 Hourly workload",
                 source="reports/eda_findings_facts.json",
                 fact=(f"Test has {workload['mean_transactions_per_hour']:,.0f} transactions/hour on average, "
                       f"{workload['p95_transactions_per_hour']:,.0f} at p95 and "
                       f"{workload['max_transactions_per_hour']:,} at the peak across {workload['n_hours']} hours."),
                 quality_issue="PaySim gives hourly steps, without within-hour arrival times.",
                 business_meaning="Queue assessment should carry unresolved review candidates across hours.",
                 open_question="How often does an hourly arrival peak exhaust review slots?",
                 next_action="Simulate the queue with a staffing curve and an SLA fallback."),
        ])
    for i, r in enumerate(rows, 1):
        r["finding_id"] = f"F{i:02d}"
    return [{c: r[c] for c in COLUMNS} for r in rows]


def _replace_block(text: str, marker: str, body: str, where: str) -> str:
    start, end = f"<!-- P2:{marker}:START -->", f"<!-- P2:{marker}:END -->"
    block = f"{start}\n{body.strip()}\n{end}"
    if start in text:
        return re.sub(re.escape(start) + r".*?" + re.escape(end), lambda _: block, text, flags=re.S)
    if where == "top":
        first_rule = text.find("\n---\n")
        cut = first_rule + 5 if first_rule != -1 else 0
        return text[:cut] + "\n" + block + "\n\n" + text[cut:]
    return text.rstrip() + "\n\n---\n\n" + block + "\n"


def update_eda_report(rows: List[Dict[str, str]], path: str = EDA_REPORT_MD) -> None:
    p = Path(path)
    text = p.read_text(encoding="utf-8") if p.exists() else "# Exploratory Data Analysis Report\n\n---\n"
    q_rows = "\n".join(f"| **{q}** | {node} | {txt} | " + ", ".join(r["finding_id"] for r in rows if r["question"] == q) + " |"
                       for q, node, txt in QUESTIONS)
    questions = f"""## EDA Questions (Task 7)

The EDA starts from four questions, each tied to a node of the KPI tree (`docs/business/kpi_tree.md`). Every finding in the log at the end of this report answers one of them.

| # | KPI node | Question | Findings |
|---|---|---|---|
{q_rows}

Formal tests for Q1 and Q2 are in `reports/eda_tests.json` (H-a, H-b, H-c). The RFM analysis for Q3 is in `docs/rfm_analysis.md`."""
    fields = ("finding_id", "question", "fact", "quality_issue",
              "business_meaning", "open_question", "next_action")
    log_rows = "\n".join(
        "| " + " | ".join(row[field].replace("|", r"\|") for field in fields) + " |"
        for row in rows
    )
    log = f"""## Finding Log (Task 7)

Generated by `python -m src.eda.finding_log` from the raw PaySim CSV, `reports/eda_tests.json` and `reports/rfm_summary.json`. The same rows are in `reports/eda_findings.csv`. The v2 refresh also reads fraud value and hourly volume from the validation and test cleaned splits.

| ID | Q | Fact (with denominator) | Data-quality issue | Business meaning | Open question | Next action |
|---|---|---|---|---|---|---|
{log_rows}"""
    text = _replace_block(text, "EDA-QUESTIONS", questions, "top")
    text = _replace_block(text, "FINDING-LOG", log, "bottom")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=Path(PROCESSED_DATA_DIR))
    args = parser.parse_args()
    ops_evidence = (
        collect_eda_evidence(args.processed_dir, Path(FIGURES_DIR))
        if DATA_VERSION == "v2" else {}
    )
    for need in (EDA_TESTS_PATH, RFM_SUMMARY_PATH):
        if not Path(need).exists():
            raise SystemExit(f"{need} not found: run src.eda.hypothesis_tests and src.eda.run_rfm first.")
    df = load_raw(columns=("step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                           "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"))
    facts = {**report_metadata(), **compute_facts(df), **ops_evidence}
    del df
    tests = json.loads(Path(EDA_TESTS_PATH).read_text())
    rfm = json.loads(Path(RFM_SUMMARY_PATH).read_text())
    champ = None
    if DATA_VERSION == "v2" and Path(MODELING_SUMMARY_PATH).exists():
        benchmark = json.loads(Path(MODELING_SUMMARY_PATH).read_text(encoding="utf-8"))
        if benchmark.get("data_version") == DATA_VERSION:
            champ = benchmark["champion_contract"]["test_total_cost_usd"]
    elif DATA_VERSION == "v1" and Path(KPI_TREE_JSON).exists():
        champ = json.loads(Path(KPI_TREE_JSON).read_text(encoding="utf-8"))["splits"]["test"]["O_net_fraud_loss_usd"]
    rows = build_findings(facts, tests, rfm, champ)

    Path(FACTS_JSON).write_text(json.dumps(facts, indent=2, default=float))
    with open(FINDINGS_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    update_eda_report(rows)
    print(f"Wrote {len(rows)} findings to {FINDINGS_CSV}, facts to {FACTS_JSON}, and updated {EDA_REPORT_MD}")


if __name__ == "__main__":
    main()
