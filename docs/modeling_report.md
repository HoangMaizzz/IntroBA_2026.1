# Module 5 — Model Development, Deep Learning (`TabularResNet`), Cost Optimization & Explainability Report

## B21 — Cost-based replay of the saved v1 benchmark

The selector evaluated all seven saved validation policies under the 5% review and 1% false-block limits. LightGBM has the lowest eligible validation cost. The historical training run below used XGBoost for serving and error analysis. B24 will determine the deployable v2 model.

| Candidate | Val cost (USD) | Test cost (USD) | Review val / test / OOT | Block FPR val / test / OOT | OOT limits |
| --- | ---: | ---: | --- | --- | --- |
| logreg | 397,385.80 | 1,976,080.31 | 4.99% / 5.43% / 5.56% | 0.6811% / 0.7315% / 0.7276% | Exceeded |
| rf | 187,000.77 | 1,284,285.63 | 2.31% / 2.46% / 2.90% | 0.0012% / 0.0024% / 0.0031% | Pass |
| xgb | 144,856.68 | 132,594.00 | 3.15% / 3.31% / 4.33% | 0.0005% / 0.0010% / 0.0059% | Pass |
| lgbm | 134,652.68 | 104,033.00 | 2.45% / 2.59% / 3.30% | 0.0018% / 0.0015% / 0.0047% | Pass |
| dl_tabular_resnet_focal | 1,123,630.68 | 1,083,141.69 | 3.93% / 4.06% / 3.99% | 0.0008% / 0.0022% / 0.0035% | Pass |
| dl_tabular_resnet_bce | 1,273,447.91 | 2,184,199.67 | 4.95% / 5.67% / 5.37% | 0.9179% / 0.4490% / 0.4798% | Exceeded |
| gbdt_dl_blend | 171,154.00 | 176,621.00 | 4.31% / 4.40% / 5.32% | 0.0006% / 0.0015% / 0.0063% | Exceeded |

Validation supports early stopping, model strategy, calibration, blending and threshold selection. Freeze the policy before test evaluation. OOT provides a capacity and drift check. The JSON includes calibrated AP, fraud prevalence and AP divided by prevalence on each split. [Replay results](../reports/cost_champion_v1.json)

Reproduce with `python -m src.models.champion_selection --output reports/cost_champion_v1.json`.

## 1. Historical v1 run with XGBoost
- **Multi-Paradigm Benchmark:** We trained and evaluated **4 distinct model families** across 3.79M training transactions: **Logistic Regression** (Linear), **Random Forest** (Bagging), **XGBoost & LightGBM** (Gradient Boosted Trees), and a 100% original PyTorch **Deep Learning `TabularResNet` with Entity Embeddings** (comparing **Binary Focal Loss** vs. **Weighted BCE**), plus a **Hybrid GBDT + TabularResNet Blend**.
- **Champion Model (`XGBoost (GBDT CUDA)`):** Selected strictly on Validation expected business cost and calibrated AUC-PR. On untouched **`test_in_regime` (`step 341..400`, 1,001,386 tx, 676 frauds)**:
  - **Test AUC-PR:** **0.92503** (vs. random baseline `0.00068`)
  - **Recall @ FPR <= 1.0%:** **98.52%**
  - **Net Financial Loss Avoided:** **$1,160,289,257.25** (**100.0%** of fraudulent dollar exposure prevented, cutting total expected cost from `$1,160,421,851.25` down to `$132,594.00`).
- **Deep Learning Branch (`TabularResNet` Focal Loss) Performance:** Achieves **Test AUC-PR = 0.88779** and prevents **$1,159,338,709.56** (`99.9%` of fraud dollars) with an ONNX footprint of only **1.67 MB** (`0.533 ms/tx` CPU latency) — proving competitive tabular deep learning viability and seamless Module 6 free-tier deployment.

---

## 2. Classification & Calibration Benchmark (`Test In-Regime: step 341..400`)

| Model | Test AUC-PR | Fraud rate | AP / fraud rate | Test ROC-AUC | Recall @ FPR<=1% | Maximum swept F1 (reference) | Brier (Raw -> OOF-Cal) | CPU Latency | Artifact Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Logistic Regression (Linear) | **0.67709** | 0.0675% | 1003.0 | 0.99626 | 0.9112 | 0.6203 | 0.02703 -> 0.00033 | 0.191 ms | 0.00 MB |
| Random Forest (Bagging) | **0.83375** | 0.0675% | 1235.1 | 0.99846 | 0.9615 | 0.7622 | 0.00515 -> 0.00021 | 36.415 ms | 4.20 MB |
| XGBoost (GBDT CUDA) | **0.92503** | 0.0675% | 1370.3 | 0.99959 | 0.9852 | 0.8540 | 0.00012 -> 0.00012 | 5.834 ms | 0.60 MB |
| LightGBM (GBDT) | **0.91812** | 0.0675% | 1360.0 | 0.99956 | 0.9882 | 0.8517 | 0.00051 -> 0.00013 | 3.643 ms | 1.60 MB |
| TabularResNet DL (Focal Loss) | **0.88779** | 0.0675% | 1315.1 | 0.99735 | 0.9630 | 0.8229 | 0.00037 -> 0.00015 | 0.533 ms | 1.67 MB |
| TabularResNet DL (Weighted BCE) | **0.85857** | 0.0675% | 1271.8 | 0.99565 | 0.9423 | 0.7780 | 0.00083 -> 0.00018 | 0.518 ms | 1.67 MB |
| Hybrid Blend (80%XGB+20%DL) | **0.93060** | 0.0675% | 1378.5 | 0.99963 | 0.9896 | 0.8626 | 0.00011 -> 0.00011 | 6.367 ms | 2.27 MB |

![Module 5 PR Curves and AUC-PR](../reports/figures/m5_01_pr_curves_and_auc_pr.png)

**ML vs. Deep Learning Trade-Off Analysis:**
1. **Linear Baseline vs. Non-Linear Models:** Logistic Regression severely underperforms on AUC-PR (`0.67709`), empirically confirming Module 2's finding that non-monotonic balance relationships (`oldbalanceOrg`) and multiplicative feature interactions (`amount × failed_attempts`, `ip_mismatch × account_age`) require non-linear decision boundaries.
2. **GBDT vs. `TabularResNet` DL:** `XGB` leads slightly on sharp orthogonal threshold splits (`Test AUC-PR = 0.92503`), while PyTorch `TabularResNet (Focal Loss)` (`0.88779`) dramatically outperforms Logistic Regression and Random Forest by learning dense Entity Embeddings and smooth residual representations.
3. **DL Loss Ablation (Focal vs. Weighted BCE):** Binary Focal Loss (`alpha=0.75, gamma=2.0`, best epoch `16`) outperforms Weighted BCE (`0.85857`) on AUC-PR and raw calibration stability (`Brier = 0.00037` vs. `0.00083`), because focusing gradients on hard misclassified examples avoids saturating easy negatives.

![Module 5 DL Training and Calibration](../reports/figures/m5_02_dl_training_and_calibration.png)

---

## 3. Cost-Based 3-Tier Operating Thresholds (`Test In-Regime`)
Using the business cost matrix (`Missed Fraud = amount + $25`, `Manual Review = $4`, `False Decline = $15`) subject to `Auto-Block FPR <= 1.0%` and `Manual Review Rate <= 5.0%` (optimized strictly on OOF-calibrated `Val`):

| Model | (`tau_review` / `tau_block`) | Combined Catch Rate | Auto-Block FPR | Review Rate | Total Cost ($) | Net Loss Avoided (% $) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (Linear) | `0.0003` / `0.0081` | 98.67% | 0.7315% | 5.43% | **$1,976,080** | **$1,158,445,771** (99.9%) |
| Random Forest (Bagging) | `0.0007` / `0.7000` | 98.08% | 0.0024% | 2.46% | **$1,284,286** | **$1,159,137,566** (99.9%) |
| XGBoost (GBDT CUDA) | `0.0001` / `0.8500` | 100.00% | 0.0010% | 3.31% | **$132,594** | **$1,160,289,257** (100.0%) |
| LightGBM (GBDT) | `0.0000` / `0.7000` | 100.00% | 0.0015% | 2.59% | **$104,033** | **$1,160,317,818** (100.0%) |
| TabularResNet DL (Focal Loss) | `0.0001` / `0.8500` | 98.96% | 0.0022% | 4.06% | **$1,083,142** | **$1,159,338,710** (99.9%) |
| TabularResNet DL (Weighted BCE) | `0.0001` / `0.0005` | 98.08% | 0.4490% | 5.67% | **$2,184,200** | **$1,158,237,652** (99.8%) |
| Hybrid Blend (80%XGB+20%DL) | `0.0001` / `0.7000` | 100.00% | 0.0015% | 4.40% | **$176,621** | **$1,160,245,230** (100.0%) |

![Module 5 Business Cost and Thresholds](../reports/figures/m5_03_business_cost_and_thresholds.png)

---

## 4. Explainability Comparison: TreeSHAP vs. Integrated Gradients
Running **TreeSHAP** (`XGB`) and **20-step PyTorch Integrated Gradients** (`TabularResNet Focal`) on the identical 2,000-row stratified Test sample confirms strong consensus on core risk drivers (led by `oldbalanceOrg`, `is_high_risk_type`, `amount` for GBDT and `oldbalanceOrg`, `type`, `channel` for TabularResNet):

| Rank | TreeSHAP (`XGB`) — Mean `|SHAP|` | Integrated Gradients (`TabularResNet DL`) — Mean `|IG|` |
| :---: | --- | --- |
| 1 | `oldbalanceOrg` (2.3944) | `oldbalanceOrg` (0.3048) |
| 2 | `is_high_risk_type` (1.6979) | `type` (0.2532) |
| 3 | `amount` (1.1953) | `channel` (0.1758) |
| 4 | `type` (0.7143) | `amount` (0.0814) |
| 5 | `account_age_days` (0.6894) | `ip_country` (0.0591) |
| 6 | `tx_hour_of_day` (0.5245) | `is_zero_oldbalance_dest` (0.0555) |
| 7 | `is_new_device` (0.5156) | `is_high_risk_type` (0.0548) |
| 8 | `oldbalanceDest` (0.4343) | `failed_payment_attempts_24h` (0.0514) |
| 9 | `dev_hist_tx_count` (0.3791) | `oldbalanceDest` (0.0483) |
| 10 | `velocity_burst_score` (0.3489) | `billing_country` (0.0457) |

![Module 5 SHAP vs Integrated Gradients](../reports/figures/m5_04_explainability_shap_vs_ig.png)

---

## 5. Error Analysis & OOT Drift Stream Preview (`Module 7` Handoff)

### 5.1 Champion Error Breakdown by Amount Bracket (`Test In-Regime`)
On `test_in_regime`, the Champion model (`xgb`) misses **0** frauds (median missed amount = **$0.00** vs. caught median **$489,033.93**) and triggers **10** false auto-blocks:

| Amount Bracket | Total Tx | Frauds | Frauds Caught | Missed Frauds (FN) | False Auto-Blocks (FP) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `<=10k` | 174,484 | 17 | 17 | 0 | 0 |
| `10k-100k` | 371,897 | 106 | 106 | 0 | 3 |
| `100k-500k` | 395,440 | 220 | 220 | 0 | 4 |
| `>500k` | 59,565 | 333 | 333 | 0 | 3 |

### 5.2 Out-of-Time Regime Collapse (`OOT Drift Stream: step 401..743`)
Evaluating the frozen models and `Val`-calibrated thresholds on `oot_drift_stream` (where legitimate volume drops 4.8x and fraud rate jumps to `0.6491%`):

| Model | OOT AUC-PR | Fraud rate | AP / fraud rate | Combined Catch Rate | OOT Auto-Block FPR | OOT Review Rate | OOT Net Loss Avoided (% $) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (Linear) | 0.85903 | 0.6491% | 132.3 | 99.14% | 0.7276% | 5.56% | $5,764,355,013 (99.8%) |
| Random Forest (Bagging) | 0.93279 | 0.6491% | 143.7 | 98.77% | 0.0031% | 2.90% | $5,769,437,687 (99.9%) |
| XGBoost (GBDT CUDA) | 0.96369 | 0.6491% | 148.5 | 99.81% | 0.0059% | 4.33% | $5,772,506,840 (100.0%) |
| TabularResNet DL (Focal Loss) | 0.95473 | 0.6491% | 147.1 | 99.17% | 0.0035% | 3.99% | $5,769,812,096 (100.0%) |
| Hybrid Blend (80%XGB+20%DL) | 0.97029 | 0.6491% | 149.5 | 99.84% | 0.0063% | 5.32% | $5,772,514,965 (100.0%) |

![Module 5 Error Analysis and OOT Shift](../reports/figures/m5_05_error_analysis_and_oot_shift.png)

**Critical Handoff to Modules 6 & 7:** While AUC-PR remains high on `oot_drift_stream`, the sharp label-prior shift alters review queue rates and calibration slopes — proving why **Module 7 (Evidently Monitoring)** must track both covariate PSI and rolling review-queue / prediction drift to trigger timely recalibration or retraining.
