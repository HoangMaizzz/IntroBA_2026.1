"""Write docs/eda_report.md from reports/eda_summary.json. Every number comes from the summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

SIGNALS = ["is_new_device", "shipping_billing_mismatch", "ip_billing_mismatch", "account_age_bucket",
           "failed_attempts_bucket", "ip_distance_bucket", "prior_tx_1h_bucket", "browser_family", "channel_clean"]
SYNTHETIC = {"account_age_days", "is_new_device", "device_age_hours", "shipping_billing_mismatch", "ip_billing_mismatch",
             "ip_to_billing_distance_km", "failed_payment_attempts_24h", "prior_tx_count_1h", "prior_tx_count_24h",
             "time_since_last_tx_hours"}


def _cell(table: Dict[Any, Any], column: str, row: str) -> float:
    """Read a pivot table that was saved as {column: {row: value}}, whatever the key types."""
    inner = next(v for k, v in table.items() if str(k) == column)
    return next(v for k, v in inner.items() if str(k) == row)


def _money(value: float) -> str:
    return f"{value / 1e9:,.2f} billion" if value >= 1e9 else f"{value:,.0f}"


def write_eda_report(s: Dict[str, Any], report_path: str) -> None:
    s1, s2, s3 = s["stage1_integrity"], s["stage2_imbalance_exposure"], s["stage3_univariate_outliers"]
    s4, attack, s5 = s["stage4_bivariate_interactions"], s["attack_structure"], s["stage5_leakage_audit"]
    s6, s7 = s["stage6_correlations_dl_readiness"], s["stage7_temporal_monitoring"]

    kind = {r["type"]: r for r in s2["by_type"]}
    zero = s1["amount_le_zero_audit"]
    noise = s1["sentinel_and_noise_counts"]
    missing = s1["missing_values"]
    tail = {r["feature"]: r for r in s3["outlier_vs_fraud_pivoted"]}
    lift = {(r["feature"], r["subgroup"]): r for r in s4["bivariate_risk_lift"]}
    single = {r["feature"]: r for r in s4["statistical_predictive_audit"]}
    inside = {r["feature"]: r for r in s4["conditional_high_risk_audit"]}
    risky = s4["conditional_high_risk_summary"]
    synthetic = sorted((r for f, r in single.items() if f in SYNTHETIC), key=lambda r: -r["roc_auc_directional"])
    pair = s4["interaction_lifts"]
    post = {r["feature"]: r for r in s5["post_settlement_audit"]}
    leak = next(r for f, r in post.items() if f.startswith("errorBalanceOrig"))
    early, late = s7["regime_comparison"]["regime_1_high_volume"], s7["regime_comparison"]["regime_2_post_collapse"]
    night = s7["circadian_summary"]
    repeat = s7["repeat_entity_velocity_audit"]
    split = s7["recommended_two_regime_split_option_b"]["splits"]
    naive = s7["naive_volume_split_option_a"]["splits"]
    drift = s7["psi_drift_baseline_option_b"]
    flagged = s5["isFlaggedFraud_confusion_matrix"]
    hour_low, hour_high = attack["fraud_per_clock_hour_min_max"]
    shared = attack["fraud_by_device_users"]

    def rows(items: List[str]) -> str:
        return "\n".join(items)

    describe = rows([f"| `{r['feature']}` | {100 - r['missing_or_sentinel_pct']:.2f}% | {r['median']:,.2f} | {r['mean']:,.2f} | "
                     f"{r['p95']:,.2f} | {r['p99']:,.2f} | {r['max']:,.2f} | {r['skewness']:.1f} |" for r in s3["univariate_summary"]])
    types = rows([f"| {r['type']} | {r['tx_count']:,} | {r['fraud_count']:,} | {r['fraud_rate_pct']:.3f}% | {_money(r['fraud_amount'])} |"
                  for r in s2["by_type"]])
    tails = rows([f"| `{f}` | {r['lt_p95_lift']:.2f}x | {r['p95_p99_lift']:.2f}x | {r['gt_p99_lift']:.2f}x |" for f, r in tail.items()])
    groups = rows([f"| `{r['feature']}` | {r['subgroup']} | {r['share_pct']:.1f}% | {r['fraud_rate_pct']:.3f}% | {r['risk_lift']:.2f}x |"
                   for r in s4["bivariate_risk_lift"] if r["feature"] in SIGNALS])
    alone = rows([f"| `{r['feature']}` | {'synthetic' if r['feature'] in SYNTHETIC else 'PaySim'} | {r['roc_auc_directional']:.3f} | "
                  f"{r['information_value']:.3f} | "
                  + (f"{inside[r['feature']]['cond_roc_auc_directional']:.3f} |" if r["feature"] in inside else "constant |")
                  for r in sorted(single.values(), key=lambda r: -r["roc_auc_directional"])])
    devices = rows([f"| {r['customers_on_device']} | {r['tx']:,} | {r['fraud']:,} | {r['fraud_rate_pct']:.3f}% | {r['lift']:.2f}x |" for r in shared])
    correlated = rows([f"| `{p['f1']}` | `{p['f2']}` | {p['spearman_r']:.2f} |" for p in s6["high_collinearity_pairs_abs_ge_0_80"]]) \
        or "| none | | |"
    splits = rows([f"| {name} | {r['step_range'].replace('..', ' to ')} | {r['tx_count']:,} | {r['fraud_count']:,} | {r['fraud_rate_pct']:.3f}% |"
                   for name, r in zip(("Train", "Validation", "Test", "Out-of-time"), split.values())])
    psi = rows([f"| `{f}` | {r['train_vs_val_psi']:.4f} | {r['train_vs_test_in_regime_psi']:.4f} | {r['train_vs_oot_drift_psi']:.4f} |"
                for f, r in drift.items()])
    embed = rows([f"| `{r['column']}` | {r['cleaned_cardinality']} | {r['recommended_emb_dim']} |"
                  for r in s6["dl_tabular_resnet_spec"]["categorical_embeddings"]])
    both = _cell(pair["new_device_x_shipping_mismatch"], "1", "1")
    device_only = _cell(pair["new_device_x_shipping_mismatch"], "0", "1")
    ship_only = _cell(pair["new_device_x_shipping_mismatch"], "1", "0")
    big = _cell(pair["amount_x_failed_attempts"], "0", ">500k")
    big_failed = _cell(pair["amount_x_failed_attempts"], ">=4", ">500k")
    small_failed = _cell(pair["amount_x_failed_attempts"], ">=4", "<=10k")
    oot_psi = {f: r["train_vs_oot_drift_psi"] for f, r in drift.items()}
    moved = [f"`{f}` ({v:.2f})" for f, v in sorted(oot_psi.items(), key=lambda kv: -kv[1]) if v >= 0.1]
    calm = max((v for f, r in drift.items() if oot_psi[f] < 0.1 for v in r.values()), default=0.0)

    text = f"""# Exploratory data analysis

{s1['n_rows']:,} payments over {s7['max_step']} hours, {s1['n_cols']} columns. {s2['fraud_count']:,} payments are fraud, or {s2['global_fraud_rate_pct']:.3f}%. Eleven columns come from PaySim and {s1['n_cols'] - 11} are [synthetic](synthetic_data_design.md).

---

## Summary

| What we found | What we did about it |
| --- | --- |
| Fraud is 1 payment in {s2['imbalance_ratio'] + 1:,.0f}, but {s2['fraud_volume_share_pct']:.2f}% of the money. | Compare models by average precision, and choose thresholds by cost in USD. |
| All fraud is in TRANSFER and CASH_OUT. | Report results for these two types as well. |
| {attack['share_pct']:.0f}% of frauds come in pairs: a TRANSFER and a CASH_OUT of the same amount in the same hour. | The synthetic columns treat each pair as one attack on one customer. |
| Frauds stay near {early['mean_fraud_per_hour']:.0f} an hour, day and night and all month. Legitimate traffic does not. | Do not block by hour. Split the data by time and keep the last period for monitoring. |
| Balances after the payment almost reveal the label. | Exclude them. They do not exist yet when the payment is approved. |
| No synthetic column is strong alone. The best one has a ROC-AUC of {synthetic[0]['roc_auc_directional']:.2f}. | Use a model that combines signals, not single rules. |

## 1. Data quality

- **Duplicates:** {s1['exact_duplicate_rows']:,} exact duplicates.
- **Missing values:** the IP location is missing in {missing['ip_country']['count']:,} rows ({missing['ip_country']['pct']:.2f}%) and the browser in {missing['browser_family']['count']:,} ({missing['browser_family']['pct']:.2f}%).
- **Error values:** account age is -1 in {noise['account_age_negative']:,} rows and the IP distance is -999 in {noise['ip_distance_negative']:,}.
- **Spelling:** {noise['channel_noncanonical']:,} rows write the channel with other capitals or spaces.
- **Zero amounts:** {zero['total_count']} payments have an amount of 0, and {zero['fraud_count']} of them are fraud. Deleting them as invalid would delete real fraud examples, so we keep them.

![Data quality](../reports/figures/eda_01_data_quality_missing_invalid.png)

## 2. Where the fraud and the money are

| Type | Payments | Frauds | Fraud rate | Fraud amount, USD |
| --- | ---: | ---: | ---: | ---: |
{types}

- The two risky types have almost the same number of frauds, but the rate is {kind['TRANSFER']['fraud_rate_pct'] / kind['CASH_OUT']['fraud_rate_pct']:.1f} times higher for TRANSFER.
- The other three types are {risky['zero_fraud_types_share_pct']:.0f}% of payments and have no fraud. A model that only learns the type already looks good, so section 4 also measures each signal inside the two risky types.
- The median fraud is {s2['fraud_amount_quantiles']['median']:,.0f} USD and the mean is {s2['fraud_amount_quantiles']['mean']:,.0f}. One missed large fraud costs more than thousands of reviews at 4 USD. This is why thresholds are chosen by cost in USD and every review case shows its expected loss.

![Imbalance and exposure](../reports/figures/eda_02_imbalance_and_type_exposure.png)

## 3. Distributions and outliers

| Column | Valid | Median | Mean | 95th percentile | 99th percentile | Maximum | Skewness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{describe}

Most columns have a long right tail. We checked whether the tail is an error or a signal. The table shows the fraud rate divided by the average rate:

| Column | Below 95th percentile | 95th to 99th | Above 99th |
| --- | ---: | ---: | ---: |
{tails}

- **Large amounts are a signal.** The top 1% has {tail['amount']['gt_p99_lift']:.1f} times the average fraud rate. Cleaning keeps every outlier.
- **The sender balance is not monotonic.** The fraud rate is {tail['oldbalanceOrg']['p95_p99_lift']:.1f} times the average between the 95th and 99th percentile and only {tail['oldbalanceOrg']['gt_p99_lift']:.1f} times above it. A linear model cannot follow that shape. Trees and a network can.
- **Linear and neural models need compressed inputs.** They get a log transform and robust scaling.

![Distributions](../reports/figures/eda_03_univariate_distributions_skew.png)

## 4. Signals that separate fraud

### 4.1 One signal at a time

| Column | Group | Share of payments | Fraud rate | Lift |
| --- | --- | ---: | ---: | ---: |
{groups}

A new device has {lift[('is_new_device', '1_new_device')]['risk_lift']:.1f} times the average fraud rate, but {100 - lift[('is_new_device', '1_new_device')]['fraud_rate_pct']:.1f}% of payments from a new device are still legitimate. The same holds for every signal here. Blocking on one of them would mostly hit honest customers.

![Lift of single signals](../reports/figures/eda_04_bivariate_risk_lift.png)

### 4.2 Strength of each column alone

| Column | Origin | ROC-AUC, all payments | Information value | ROC-AUC inside TRANSFER and CASH_OUT |
| --- | --- | ---: | ---: | ---: |
{alone}

The balance and the amount from PaySim are the strongest columns. The synthetic ones are weaker, as planned. Their strength comes from our assumptions, so these lifts test the system. They are not findings about real fraud.

### 4.3 Two signals together

- A new device alone has a lift of {device_only:.1f}, another address alone {ship_only:.1f}, and both together {both:.1f}.
- Payments above 500,000 have a lift of {big:.1f} without failed attempts and {big_failed:.1f} with four or more. Below 10,000, four failed attempts give only {small_failed:.1f}.

Risk grows when signals meet, so we added interaction features such as `new_device_x_shipping_mismatch`.

![Two signals at a time](../reports/figures/eda_05_feature_interactions_heatmap.png)

### 4.4 How attacks look

{attack['frauds_sharing_hour_and_amount']:,} of {attack['frauds']:,} frauds share their hour and amount with a fraud of the other type. The money is moved, then taken out. This is a fact of PaySim. An earlier version of our synthetic data missed it and gave the two halves of one attack to two different customers.

In the synthetic layer, some attackers reuse a device on several accounts:

| Customers on the device in the month | Payments | Frauds | Fraud rate | Lift |
| --- | ---: | ---: | ---: | ---: |
{devices}

Families and offices also share devices, so sharing alone is not proof. The feature `dev_other_customers` counts only customers seen before the payment.

![Attack structure](../reports/figures/eda_09_attack_structure.png)

## 5. Leakage

- **Balances after the payment.** The gap between the old balance, the amount and the new balance ranks fraud with a ROC-AUC of {leak['roc_auc_directional']:.3f} alone. These balances exist only after the payment, so `newbalanceOrig` and `newbalanceDest` are excluded.
- **The old rule.** `isFlaggedFraud` catches {flagged['tp_flagged_and_fraud']} of {s2['fraud_count']:,} frauds. It is excluded too.
- **A PaySim shortcut.** Almost every fraud moves exactly the whole balance. We do not build a feature from that. See the [feature report](feature_engineering_report.md).
- **Synthetic columns.** Generation stops if one of them alone passes a ROC-AUC limit. The highest is `{synthetic[0]['feature']}` at {synthetic[0]['roc_auc_directional']:.3f}.

![Leakage check](../reports/figures/eda_06_leakage_and_signal_audit.png)

## 6. Correlation and encoding

Pairs with a rank correlation of 0.8 or more:

| Column | Column | Spearman |
| --- | --- | ---: |
{correlated}

Tree models are not harmed by such pairs. For the linear model they make single coefficients unreliable, so we do not read them.

The network learns an embedding for each category:

| Category | Values | Embedding size |
| --- | ---: | ---: |
{embed}

![Correlation](../reports/figures/eda_07_correlation_matrix.png)

## 7. Time

![Payments and frauds over time](../reports/figures/eda_08_temporal_dynamics_and_splits.png)

- **Over the month.** Traffic falls from {early['mean_tx_per_hour']:,.0f} to {late['mean_tx_per_hour']:,.0f} payments an hour after step 400. Frauds stay at about {early['mean_fraud_per_hour']:.0f} an hour. The fraud rate therefore rises from {early['fraud_rate_pct']:.3f}% to {late['fraud_rate_pct']:.3f}%, although fraudsters did not change.
- **Over the day.** Each hour of the day has between {hour_low} and {hour_high} frauds in total. Midnight to 6 am has {night['night_00_05_tx_share_pct']:.1f}% of payments and {night['night_00_05_fraud_share_pct']:.0f}% of frauds. The night looks risky because honest customers sleep. PaySim does not model that attackers might prefer some hours.

### Why the split is by time

| Split | Steps | Payments | Frauds | Fraud rate |
| --- | --- | ---: | ---: | ---: |
{splits}

A random split would mix past and future payments of one customer. A plain 70/15/15 split by time would put both traffic levels in the test period, with a fraud rate of {naive['val']['fraud_rate_pct']:.3f}% on validation and {naive['test']['fraud_rate_pct']:.3f}% on test, so thresholds would be tested on another situation than they were chosen for. We end the test at step 400 and keep the rest as an out-of-time stream for monitoring.

### Do the inputs drift?

Population stability index against train. Below 0.1 is stable.

| Column | Validation | Test | Out-of-time |
| --- | ---: | ---: | ---: |
{psi}

Two kinds of column behave differently:

- **What a payment looks like is stable.** Amount, balance, location and account age stay at or below {calm:.3f}.
- **Columns that count or measure the past move by themselves:** {", ".join(moved)}. Customers pay less often when traffic falls, and a device can only be old once the month has gone on. This is not a change in behaviour. The features therefore cap device age at one week, and monitoring corrects payment counts for traffic.

### Who can we follow over time?

| Id | Different values | Payments whose id appears more than once |
| --- | ---: | ---: |
""" + rows([f"| `{k}` | {r['unique_entities']:,} | {r['pct_tx_on_repeat_entity']:.1f}% |" for k, r in repeat.items()]) + f"""

PaySim senders almost never return, so their history is empty. Recipients do return. Customer and device history exist only because we added a customer layer.

## 8. Limits

- PaySim has no fraud in card payments, no fraud above {s2['fraud_amount_quantiles']['max']:,.0f} USD and no attackers who adapt.
- Synthetic columns follow our assumptions, listed with their sources in the [design document](synthetic_data_design.md).
- With millions of rows almost every difference is statistically significant, so we judge by the size of the effect. The [tests](../reports/eda_tests.json) report both.
"""
    Path(report_path).write_text(text, encoding="utf-8")
    print(f"[save] Wrote EDA report to {report_path}")


if __name__ == "__main__":
    from src.config import EDA_REPORT_PATH, EDA_SUMMARY_PATH

    write_eda_report(json.loads(Path(EDA_SUMMARY_PATH).read_text(encoding="utf-8")), EDA_REPORT_PATH)
