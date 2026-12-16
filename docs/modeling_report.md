# Module 5 — Model Development, Cost-Based Champion Selection & Explainability Report (`v2`)

> **Simulation & Split Governance Notice:**
> - **Chronological Split Discipline:** `Val` (`step 281..340`, 992,823 tx, 626 frauds, **prevalence = 0.0631%**) is used strictly for early stopping, OOF probability calibration, blend weights, and cost-threshold optimization. `Test In-Regime` (`step 341..400`, 1,001,386 tx, 676 frauds, **prevalence = 0.0675%**) is evaluated **strictly once** with locked thresholds.
> - **Prevalence & Dollar Estimate Disclosure:** Raw `AP` depends strongly on dataset fraud prevalence. All dollar figures below (`*`) are **PaySim simulation estimates under stated cost parameters (`$4` review, `$15` false decline, `amount + $25` missed fraud) assuming 100% analyst catch rate**; see `docs/cost_sensitivity.md` / `reports/cost_sensitivity.json` for stress tests down to `80%` catch rate and `$5,000` basket caps.

## 1. Executive Summary
- **Champion Model (`Hybrid Blend (20%XGB+80%DL)`):** Selected strictly by **lowest Validation Expected Total Cost (`$83,328.00`)** among ALL candidates satisfying `review <= 5%` and `Auto-Block FPR <= 1%` (`artifacts/champion.json`).
- **Locked Test In-Regime Performance (`prevalence = 0.0675%`):**
  - **Test AUC-PR:** **0.90470** (**1340.2x** baseline prevalence) | **Recall @ FPR <= 1%:** **99.70%**
  - **Frauds Caught (Counts):** **676/676** combined (`506` Auto-Blocked + `170` Manual Review, **0** missed; **19** false Auto-Blocks = `0.0019%` FPR).
  - **Simulated Net Loss Avoided (`*`):** **$1,160,336,846.25** (`100.0%` of fraud dollars, reducing simulated cost from `$1,160,421,851.25` to `$85,005.00`).
- **Deep Learning Branch (`TabularResNet Focal`, ONNX `1.67 MB`, `0.547 ms/tx`):** Achieves **Test AUC-PR = 0.89285** (`1322.6x` prevalence), ranking ahead of individual GBDTs on raw ranking accuracy.

---

## 2. Classification & Locked-Threshold Benchmark (`Test Prevalence = 0.0675%`)

| Model | Val AUC-PR (`prev=0.0631%`) | Test AUC-PR (`prev=0.0675%`) | Test `AP / Prev` | Recall @ FPR<=1% | Locked Flagged `Prec / Rec / F1` | Brier (Raw -> OOF-Cal) | CPU Latency |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Logistic Regression (Linear) | **0.33251** | **0.37096** | 549.5x | 0.7944 | 0.0113 / 0.9748 / 0.0223 | 0.04142 -> 0.00051 | 0.200 ms |
| Shallow Decision Tree (depth=4) | **0.01593** | **0.01749** | 25.9x | 0.0000 | 0.0112 / 0.9896 / 0.0222 | 0.05040 -> 0.00066 | 1.160 ms |
| Random Forest (Bagging) | **0.73294** | **0.75635** | 1120.4x | 0.9334 | 0.0117 / 0.9970 / 0.0230 | 0.00854 -> 0.00027 | 36.089 ms |
| XGBoost (GBDT CUDA) | **0.87459** | **0.86304** | 1278.5x | 0.9734 | 0.0333 / 0.9956 / 0.0645 | 0.00020 -> 0.00017 | 5.621 ms |
| LightGBM (GBDT) | **0.87101** | **0.86921** | 1287.6x | 0.9852 | 0.0266 / 0.9985 / 0.0519 | 0.00061 -> 0.00018 | 3.762 ms |
| TabularResNet DL (Focal Loss) | **0.90212** | **0.89285** | 1322.6x | 0.9911 | 0.0847 / 0.9911 / 0.1561 | 0.00045 -> 0.00016 | 0.547 ms |
| TabularResNet DL (Weighted BCE) | **0.87895** | **0.86881** | 1287.0x | 0.9689 | 0.0211 / 0.9778 / 0.0413 | 0.00054 -> 0.00018 | 0.550 ms |
| Hybrid Blend (20%XGB+80%DL) | **0.91179** | **0.90470** | 1340.2x | 0.9970 | 0.0311 / 1.0000 / 0.0604 | 0.00015 -> 0.00015 | 6.168 ms |

*(Reference only: unconstrained maximum F1 swept over quantiles on Test is recorded in `reports/modeling_summary.json` -> `best_f1` so it is never confused with locked operational F1.)*

![Module 5 PR Curves and AUC-PR](../reports/figures/m5_01_pr_curves_and_auc_pr.png)
![Module 5 DL Training and Calibration](../reports/figures/m5_02_dl_training_and_calibration.png)

---

## 3. Cost-Based Champion Selection & Operational Guardrails

| Model | (`tau_review` / `tau_block`) | Val Total Cost ($) | Test Total Cost ($) | Review Rate (`Val / Test / OOT`) | Test Block FPR | Guardrail (`Val / OOT`) | Simulated Test Loss Avoided (`*`) |
| --- | --- | ---: | ---: | --- | ---: | :---: | ---: |
| Logistic Regression (Linear) | `0.00069` / `0.0084` | **$5,455,861** | **$4,469,372** | 4.96% / 4.85% / 5.46% | 0.9208% | PASS / FAIL | $1,155,952,480 (99.6%)* |
| Shallow Decision Tree (depth=4) | `0.00455` / `0.0180` | **$1,579,272** | **$526,924** | 4.98% / 5.95% / 6.91% | 0.0000% | PASS / FAIL | $1,159,894,927 (100.0%)* |
| Random Forest (Bagging) | `0.00023` / `0.0052` | **$555,480** | **$333,129** | 4.96% / 5.19% / 5.35% | 0.5228% | PASS / FAIL | $1,160,088,722 (100.0%)* |
| XGBoost (GBDT CUDA) | `0.00038` / `0.7333` | **$107,039** | **$223,369** | 1.95% / 1.97% / 2.21% | 0.0014% | PASS / PASS | $1,160,198,482 (100.0%)* |
| LightGBM (GBDT) | `0.00020` / `0.8500` | **$122,674** | **$177,442** | 2.44% / 2.49% / 2.85% | 0.0009% | PASS / PASS | $1,160,244,409 (100.0%)* |
| TabularResNet DL (Focal Loss) | `0.00050` / `0.6500` | **$660,222** | **$1,564,982** | 0.74% / 0.74% / 0.91% | 0.0025% | PASS / PASS | $1,158,856,869 (99.9%)* |
| TabularResNet DL (Weighted BCE) | `0.00015` / `0.7333` | **$1,528,609** | **$2,801,589** | 3.68% / 3.08% / 2.75% | 0.0016% | PASS / PASS | $1,157,620,263 (99.8%)* |
| Hybrid Blend (20%XGB+80%DL) | `0.00007` / `0.6500` | **$83,328** | **$85,005** | 2.09% / 2.12% / 2.39% | 0.0019% | PASS / PASS | $1,160,336,846 (100.0%)* |

![Module 5 Business Cost and Thresholds](../reports/figures/m5_03_business_cost_and_thresholds.png)

### 3.1 Champion Confusion Matrices at Locked Thresholds (`Test In-Regime`, `n = 1,001,386`)

| Decision Positive Definition | TP | FP | FN | TN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Flagged (`MANUAL_REVIEW` or `AUTO_BLOCK`)** | 676 | 21,029 | 0 | 979,681 | 3.11% | 100.00% | 97.8986% | 0.0604 |
| **`AUTO_BLOCK` Only** | 506 | 19 | 170 | 1,000,691 | 96.38% | 74.85% | 99.99810% | 0.8426 |

---

## 4. Cumulative Gain & Lift at 5% Analyst Queue Capacity (`Test In-Regime`)

| Model | Transactions Flagged (`5%`) | Frauds Captured | Capture Rate | Precision @ 5% | Lift Over Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (Linear) | 50,070 | 652/676 | **96.45%** | 1.302% | **19.29x** |
| Shallow Decision Tree (depth=4) | 50,070 | 629/676 | **93.05%** | 1.256% | **18.61x** |
| Random Forest (Bagging) | 50,070 | 670/676 | **99.11%** | 1.338% | **19.82x** |
| XGBoost (GBDT CUDA) | 50,070 | 675/676 | **99.85%** | 1.348% | **19.97x** |
| LightGBM (GBDT) | 50,070 | 676/676 | **100.00%** | 1.350% | **20.00x** |
| TabularResNet DL (Focal Loss) | 50,070 | 671/676 | **99.26%** | 1.340% | **19.85x** |
| TabularResNet DL (Weighted BCE) | 50,070 | 663/676 | **98.08%** | 1.324% | **19.62x** |
| Hybrid Blend (20%XGB+80%DL) | 50,070 | 676/676 | **100.00%** | 1.350% | **20.00x** |

![Module 5 Gain and Lift Chart](../reports/figures/m5_06_gain_chart.png)

---

## 5. Explainability Comparison: TreeSHAP vs. Integrated Gradients

| Rank | TreeSHAP (`XGB`) — Mean `|SHAP|` | Integrated Gradients (`TabularResNet DL`) — Mean `|IG|` |
| :---: | --- | --- |
| 1 | `oldbalanceOrg` (2.3065) | `oldbalanceOrg` (0.5440) |
| 2 | `is_high_risk_type` (1.7305) | `amount` (0.2485) |
| 3 | `amount` (1.5594) | `type` (0.2422) |
| 4 | `type` (0.9841) | `channel` (0.1695) |
| 5 | `oldbalanceDest` (0.4873) | `is_high_risk_type` (0.0390) |
| 6 | `account_age_days` (0.3278) | `hour_sin` (0.0385) |
| 7 | `hour_sin` (0.3115) | `ip_country` (0.0355) |
| 8 | `tx_hour_of_day` (0.3021) | `is_zero_oldbalance_dest` (0.0289) |
| 9 | `is_new_device` (0.2977) | `shipping_country` (0.0244) |
| 10 | `shipping_country` (0.2158) | `billing_country` (0.0213) |

![Module 5 SHAP vs Integrated Gradients](../reports/figures/m5_04_explainability_shap_vs_ig.png)

---

## 6. Error Analysis & Separate Out-of-Time Regime (`OOT Prevalence = 0.6491%`)

### 6.1 Champion Error Breakdown (`Test In-Regime`)
| Amount Bracket | Total Tx | Frauds | Frauds Caught | Missed Frauds (FN) | False Auto-Blocks (FP) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `<=10k` | 174,484 | 17 | 17 | 0 | 0 |
| `10k-100k` | 371,897 | 106 | 106 | 0 | 5 |
| `100k-500k` | 395,440 | 220 | 220 | 0 | 8 |
| `>500k` | 59,565 | 333 | 333 | 0 | 6 |

### 6.2 Out-of-Time Regime Collapse (`OOT Drift Stream: step 401..743`, 575,590 tx, 3,736 frauds)
> **Strict Methodological Note:** Because `OOT` fraud prevalence (**0.6491%**) is **~9.6x** higher than `Test In-Regime` (**0.0675%**), raw `OOT AUC-PR` cannot be compared directly against `Test AUC-PR`. We evaluate OOT strictly using **`AP / Prevalence`** and **queue guardrail compliance**:

| Model | OOT AUC-PR (`prev=0.6491%`) | OOT `AP / Prev` | Combined Catch | OOT Block FPR | OOT Review Rate | OOT Guardrail OK | Simulated OOT Avoided (`*`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Logistic Regression (Linear) | 0.66333 | 102.2x | 97.11% | 1.1463% | 5.46% | FAIL | $5,757,368,232 (99.7%) |
| Random Forest (Bagging) | 0.86534 | 133.3x | 99.30% | 0.7170% | 5.35% | FAIL | $5,772,186,795 (100.0%) |
| XGBoost (GBDT CUDA) | 0.92508 | 142.5x | 99.25% | 0.0142% | 2.21% | PASS | $5,771,538,443 (100.0%) |
| TabularResNet DL (Focal Loss) | 0.95542 | 147.2x | 98.50% | 0.0051% | 0.91% | PASS | $5,763,866,319 (99.8%) |
| Hybrid Blend (20%XGB+80%DL) | 0.96137 | 148.1x | 99.76% | 0.0049% | 2.39% | PASS | $5,772,169,510 (100.0%) |

![Module 5 Error Analysis and OOT Shift](../reports/figures/m5_05_error_analysis_and_oot_shift.png)
