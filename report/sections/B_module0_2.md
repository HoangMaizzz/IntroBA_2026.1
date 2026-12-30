# Section B — Business Framing (Module 0) and Exploratory Data Analysis (Module 2)

> **Older draft.** Written for data v2 and not updated for v3. The current report is in [report/final](../final/main.tex). Take numbers from the [modeling report](../../docs/modeling_report.md) and the other files in `docs/` when the final report is written.

*Author: P2 (Data Analyst). Data generation, data quality and cleaning are covered in Section A (P1). Every number below gives its source file in brackets.*

## B.1 The business problem in numbers

The platform has to decide, for every incoming payment, whether to approve it, send it to an analyst, or block it. Each choice has a cost (`src/config.py`):

| Outcome | Cost |
|---|---|
| Fraud approved (missed) | transaction amount + 25 USD chargeback fee |
| Transaction sent to review | 4 USD per review |
| Genuine customer blocked | 15 USD of lost margin and goodwill |

There are also two limits the policy must respect: analysts can review at most **5%** of traffic, and at most **1%** of genuine customers may be auto-blocked.

## B.2 KPI tree

To connect the model to these costs, we built a KPI tree (`docs/business/kpi_tree.md`). The outcome is **net fraud loss per period**, which splits into three drivers:

- **D1, missed fraud loss**
- **D2, review cost**
- **D3, false-decline friction**

Each driver has leading indicators the team can watch day to day: catch rate and drift for D1, review rate for D2, and auto-block FPR for D3. The levers are the two thresholds (τ_review, τ_block), analyst headcount and, later, a step-up OTP.

![KPI tree](../../reports/figures/kpi_tree.png)

The model mainly moves **D1 and D3**: better ranking means fewer frauds approved and fewer genuine customers blocked. The thresholds decide **D2**. With the v2 benchmark champion (20% XGBoost and 80% TabularResNet) on the test period (steps 341–400, 1,001,386 transactions) (`reports/modeling_summary.json`, `benchmark.test_policy`):

| | Approve everything | Champion |
|---|---:|---:|
| D1 missed fraud | 1,160,421,851 | 0 |
| D2 review cost | 0 | 84,720 |
| D3 false declines | 0 | 285 |
| **Net fraud loss (USD)** | **1,160,421,851** | **85,005** |
| Review rate / auto-block FPR | 0% / 0% | 2.12% / 0.0019% |

Two observations shape the rest of the project:

- **On the test period, review costs account for 99.7% of the benchmark policy cost.** The benchmark treats reviewed fraud as caught and does not simulate hourly analyst capacity (`reports/modeling_summary.json`).
- **On the out-of-time stream (steps 401–743), missed fraud accounts for 93.8% of 896,257 USD in policy costs** (`reports/modeling_summary.json`, `benchmark.oot_policy`).

The "1.16 billion saved" is therefore an **estimated cost difference in the PaySim simulation**, not money saved in practice.

## B.3 Method: CRISP-DM and the four types of analytics

The project follows CRISP-DM. `docs/business/crisp_dm.md` maps each phase to the files that implement it and records the points where we went back a step. The two most important ones:

- An **evaluation result sent us back to data preparation.** Fraud in PaySim almost always empties the sender's account to the cent. Three features built on this were removed because they gave near-perfect scores that would not exist in real payments.
- A **finding in data understanding changed the split.** A regime shift after step 400 (B.5) replaced the random split with a time split.

The work also covers all four types of analytics (`docs/business/analytics_types.md`):

| Type | Question | Example from this project |
|---|---|---|
| Descriptive | What happened? | Where fraud sits by type and amount (B.5) |
| Diagnostic | Why? | Why the fraud rate jumps after step 400 |
| Predictive | What will happen? | Calibrated fraud probability per transaction |
| Prescriptive | What should we do? | Approve / review / block thresholds; queue ordered by probability × amount |

## B.4 EDA set-up

The EDA starts from four questions, each tied to a node of the KPI tree (`docs/eda_report.md`, `notebooks/01_eda.ipynb`):

| # | KPI node | Question |
|---|---|---|
| Q1 | D1 | Where is fraud concentrated by type and amount, in cases and in money? |
| Q2 | D1, L1 | How do fraud rate and traffic change over time? |
| Q3 | D3, D2 | Which signals separate fraud without blocking more genuine customers? Does the existing rule already do this? |
| Q4 | Quality | Are there errors, or fields only known after payment, that would flatter the model? |

The original-column results cover **6,362,620 PaySim transactions and 8,213 fraud cases**. The v2 refresh adds evidence from the cleaned validation and test splits (`reports/eda_findings_facts.json`).

## B.5 Main findings

The full log has 12 findings, each with its denominator, quality issue, business meaning, open question and next action (`reports/eda_findings.csv`). The key points:

**Q1, where fraud is.**
- **By type:** all fraud is in TRANSFER (4,097 of 532,909, 0.77%) and CASH_OUT (4,116 of 2,237,500, 0.18%). The other three types, 56.5% of transactions, have none.
- **By money:** fraud is 0.13% of transactions but 1.05% of the money.
- **By amount:** the fraud rate rises steadily with amount, reaching 3.09% in the top 1% of amounts, 24 times the average (`reports/eda_findings_facts.json`).

The largest 5% of confirmed fraud cases account for 33.59% of validation fraud amount and 29.21% of test fraud amount. This motivates evaluating prioritization by both case recall and value recall (`reports/eda_findings_facts.json`).

**Q2, time.**
- **Regime shift:** until step 400 there are about 14,468 transactions and 11.2 frauds per hour. After it, traffic drops to 1,678 per hour while fraud stays at 10.9, so the fraud rate goes from 0.077% to 0.649%.
- **Time of day:** fraud is spread almost evenly across the 24 hours, but genuine traffic nearly stops between 1 am and 8 am. Hours 0–5 hold 1.8% of transactions and 24.3% of fraud.

On the v2 validation split the mean is 16,547 transactions/hour and p95 is 37,143. On test the mean is 16,690 and p95 is 37,843. These are all incoming transactions and motivate checking carryover under hourly analyst capacity (`reports/eda_findings_facts.json`). The longer-term regime shift comes from genuine traffic changing while hourly fraud counts stay similar. This is why the data is split by time and steps 401–743 are kept for monitoring.

**Q3, useful signals and the existing rule.**
- **New recipients:** within TRANSFER and CASH_OUT, a first payment to a new recipient is fraud 1.32% of the time, against 0.13% for recipients seen before.
- **The existing rule:** `isFlaggedFraud` fired on only 16 transactions in 30 days. Used alone on the test period it would block 1 of 676 frauds and cost about 1.16 billion USD, against 85,005 USD for the v2 benchmark champion (`reports/eda_findings_facts.json`, `reports/modeling_summary.json`). The model clearly beats the rule already in place.

**Q4, quality and leakage.**
- **Simulator shortcut:** the amount equals the sender's full balance in 97.8% of frauds against 0.0013% of genuine transactions.
- **Post-payment leakage:** the balance error after payment separates fraud with ROC-AUC 0.91 on its own. It only exists after the payment settles, so the `newbalance*` columns are excluded.
- **Amount cap:** fraud never exceeds 10 million (287 frauds sit exactly there), while 2,443 genuine transactions go higher.

All three are simulator artefacts, passed to the leakage checklist (task 18) and listed under Limitations.

## B.6 Hypothesis tests

Three hypotheses were fixed in advance, with α = 0.05, and tested on the original columns only (`reports/eda_tests.json`):

| Test | H0 | Method | p | Effect size | Conclusion |
|---|---|---|---|---|---|
| H-a | Within TRANSFER + CASH_OUT, fraud rate does not depend on type | χ² test of independence | < 0.001 | Cramér's V = 0.042; risk ratio 4.18× | Reject: TRANSFER is about 4 times riskier |
| H-b | Fraud and genuine amounts have the same distribution | Mann-Whitney U (amount is heavily skewed) | < 0.001 | rank-biserial r = +0.58 (large) | Reject: median fraud 441,423 vs 74,685 |
| H-c | Fraud rate is the same before and after step 400 | χ² test of independence | < 0.001 | Cramér's V = 0.046; risk ratio 8.39× | Reject: the rate rises 8.4 times |

With 6.36 million rows, almost any difference gives p < 0.05, so the p-values alone say little. We judge each result by its effect size and cost.

- Cramér's V is small for H-a and H-c because fraud is rare in every group. The risk ratios of 4× and 8× are what matter for review capacity.
- The synthetic columns are not tested: their differences were put there by the generator, so a test would only confirm our own settings.

## B.7 RFM on recipients

Senders almost never repeat in PaySim (0.29% of rows), so RFM was built on recipients, using the training period only (`docs/rfm_analysis.md`, `reports/rfm_summary.json`). Merchants were left out of the scoring because they only receive PAYMENT, which never has fraud.

![RFM segments](../../reports/figures/rfm_segments.png)

Recipients that received a single, high-value payment stand out: their fraud rate is 776 times the training average. "Single payment" is only known afterwards, though, so we turned it into a rule that can be checked at payment time: **first payment to this recipient, and amount above 2,580,050** (the training M5 cutoff). On the validation period, which the RFM never saw, this rule:

- flags **0.15%** of transactions, well inside the 5% review capacity;
- has a fraud rate **59 times** the average;
- covers **9%** of fraud cases but **42%** of fraud money.

It is a simple, explainable check that analysts can use, and it backs the model's counterparty features. It is not a replacement for the model.

## B.8 Limitations

- **PaySim is not checkout data.** It simulates mobile-money transfers, and card payments (PAYMENT) never contain fraud. Real e-commerce fraud would look different.
- **Several strong signals are simulator artefacts:** the exact account drain, the 10 million cap, the night-time pattern and the regime shift. We used them to design the split and the checks, not as evidence about real fraud.
- **Amounts are far larger than typical orders.** This makes review look cheap next to missed fraud.
- **The v2 benchmark assumes every reviewed fraud is caught.** Use the queue simulation to evaluate time, staffing and OTP assumptions separately.

## Slide bullets (for P5)

- KPI tree: net fraud loss = missed fraud + review cost + false declines. On test, the model cuts it from 1.16 billion (approve all) to about 85k USD in the v2 benchmark, almost all of it review cost (`reports/modeling_summary.json`).
- Fraud lives only in TRANSFER and CASH_OUT and grows with amount. The top 1% of amounts carries 24 times the average fraud rate.
- After step 400 genuine traffic collapses and the fraud rate jumps 8.4 times, so we split by time and monitor on steps 401–743.
- Simple rule from RFM: a first payment to a new recipient above 2.58M flags 0.15% of traffic and covers 42% of fraud money.
