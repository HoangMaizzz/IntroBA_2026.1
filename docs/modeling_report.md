# Module 5 — Model Development, Cost-Based Champion Selection & Explainability Report (`v2`)

> **Simulation & Split Governance Notice:**
> - **Chronological Split Discipline:** `Val` (`step 281..340`, 992,823 tx, 626 frauds, **prevalence = 0.0631%**) is used strictly for early stopping, OOF probability calibration, blend weights, and cost-threshold optimization. `Test In-Regime` (`step 341..400`, 1,001,386 tx, 676 frauds, **prevalence = 0.0675%**) is never used to choose a model or threshold. It has been scored more than once: in the first benchmark and again when the data was rebuilt.
> - **Prevalence & Dollar Estimate Disclosure:** Raw `AP` depends strongly on dataset fraud prevalence. All dollar figures below (`*`) are **PaySim simulation estimates under stated cost parameters (`$4` review, `$15` false decline, `amount + $25` missed fraud) assuming 100% analyst catch rate**; see `reports/cost_sensitivity_serving_v2.json` for stress tests down to `80%` catch rate and `$5,000` basket caps.

## 1. Summary

- **Deployed model:** a blend of 20% XGBoost and 80% TabularResNet. It has the lowest validation cost of the seven saved models within the limits of 5% reviews and 1% false blocks.
- **Test result:** AP **0.8667** at a fraud rate of 0.0675%. It flags 674 of 676 frauds, sends 1.98% of payments to review and wrongly blocks 21 of 1,000,710 legitimate payments.
- **Best next improvement:** a new action policy lowers the simulated operating cost by about 31% on test with the same analysts, if an OTP stops 35% of the frauds an analyst misses. See section 10.
- **Main weakness:** the model leans on amount and balance. When we simulate fraudsters who halve their payments, ranking quality falls sharply. See the [monitoring report](monitoring_report.md).

Sections 2 to 4 replace the first v2 benchmark, whose AP was 0.9047 for the blend. That benchmark used an earlier build of the data. All seven saved models are now scored on the v2 files listed in `reports/data_manifest.json`, so their numbers can be compared. The first benchmark is in Appendix B.

---

## 2. Comparison of models

Thresholds are chosen on validation and then fixed. Test has 676 frauds in 1,001,386 payments. The brackets are 95% bootstrap intervals. Accuracy is not reported because approving everything is already 99.93% accurate.

| Model | Val AP | Test AP | Recall at 1% FPR | Flagged: precision / recall / F1 | Auto-block: precision / recall / F1 |
| --- | ---: | ---: | ---: | --- | --- |
| Logistic Regression | 0.2355 | 0.2883 (0.258 to 0.323) | 0.7041 | 0.0105 / 0.9393 / 0.0208 | 0.0466 / 0.7027 / 0.0874 |
| Decision Tree (depth 4) | 0.0163 | 0.0175 (0.016 to 0.019) | 0.0000 | 0.0148 / 0.8536 / 0.0291 | 0.0000 / 0.0000 / 0.0000 |
| Random Forest | 0.6984 | 0.7109 (0.677 to 0.733) | 0.8964 | 0.0116 / 0.9822 / 0.0229 | 0.0702 / 0.8964 / 0.1302 |
| XGBoost | 0.8225 | 0.8083 (0.780 to 0.827) | 0.9453 | 0.0140 / 1.0000 / 0.0277 | 0.9825 / 0.5828 / 0.7317 |
| LightGBM | 0.8374 | 0.8244 (0.798 to 0.843) | 0.9704 | 0.0251 / 0.9970 / 0.0490 | 0.9813 / 0.5429 / 0.6990 |
| TabularResNet | 0.8704 | 0.8559 (0.831 to 0.873) | 0.9896 | 0.0971 / 0.9852 / 0.1768 | 0.9493 / 0.6642 / 0.7815 |
| **Blend (20% XGBoost + 80% TabularResNet)** | 0.8861 | 0.8667 (0.843 to 0.882) | 0.9941 | 0.0333 / 0.9970 / 0.0645 | 0.9542 / 0.6479 / 0.7718 |

"Flagged" means reviewed or blocked. Its precision is low by design, because a review costs USD 4 and a missed fraud costs the full amount. Source: `reports/benchmark_replay_v2.json`, rebuilt with `python -m src.models.benchmark_replay`.

The replay cannot include the TabularResNet trained with weighted BCE, because its weights were not saved. The gradient-boosted models and the network beat the linear model and the single tree by a wide margin. The blend beats each of its two parts on AP on every split.

![Precision-recall curves from the first benchmark](../reports/figures/m5_01_pr_curves_and_auc_pr.png)
![Network training and calibration](../reports/figures/m5_02_dl_training_and_calibration.png)

---

## 3. Choice by business cost

Cost is the amount plus USD 25 for each missed fraud, USD 4 per review and USD 15 per wrongly blocked customer. This table assumes that analysts catch every fraud they review. Section 10 drops that assumption.

| Model | Review / block threshold | Val cost | Test cost | OOT cost | Missed frauds val / test / OOT | Review rate val / test / OOT | Limits met val / OOT |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Logistic Regression | 0.000651 / 0.0080 | 7,293,215 | 7,449,094 | 26,590,737 | 28 / 41 / 163 | 4.99% / 5.00% / 5.67% | Yes / No |
| Decision Tree (depth 4) | 0.005000 / 0.0200 | 5,974,862 | 6,588,996 | 35,420,975 | 84 / 99 / 524 | 3.81% / 3.89% / 4.37% | Yes / Yes |
| Random Forest | 0.000256 / 0.0025 | 505,250 | 726,144 | 2,110,447 | 10 / 12 / 54 | 4.74% / 4.85% / 5.14% | Yes / No |
| XGBoost | 0.000037 / 0.8500 | 198,947 | 191,005 | 170,002 | 1 / 0 / 7 | 4.84% / 4.77% / 5.25% | Yes / No |
| LightGBM | 0.000174 / 0.8500 | 149,154 | 597,777 | 2,052,130 | 3 / 2 / 27 | 2.68% / 2.64% / 3.06% | Yes / Yes |
| TabularResNet | 0.002657 / 0.7000 | 1,685,707 | 2,506,663 | 13,889,730 | 7 / 10 / 77 | 0.67% / 0.64% / 0.84% | Yes / Yes |
| Blend (20% XGBoost + 80% TabularResNet) | 0.000223 / 0.6500 | 97,600 | 571,167 | 1,529,400 | 1 / 2 / 13 | 2.04% / 1.98% / 2.25% | Yes / Yes |

The blend is cheapest on validation, which is the only split used to choose. XGBoost alone turned out cheaper on test and OOT. The gap comes from a few very large frauds: the blend misses 2 on test and 13 on OOT. XGBoost also reviews more than twice as many payments and breaks the 5% review limit on OOT. We did not switch after seeing the test split, because that would turn test into a second validation set.

![Business cost and thresholds, first benchmark](../reports/figures/m5_03_business_cost_and_thresholds.png)

### Confusion matrix of the deployed model on test

| Counted as positive | TP | FP | FN | TN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reviewed or blocked | 674 | 19,565 | 2 | 981,145 | 3.33% | 99.70% | 98.0449% | 0.0645 |
| Blocked only | 438 | 21 | 238 | 1,000,689 | 95.42% | 64.79% | 99.9979% | 0.7718 |

---

## 4. Gain by share of payments checked

Share of test frauds, and of fraud money, found when payments are checked from the highest score down (`reports/decision_evidence_v2.json`):

| Payments checked | Frauds found | Fraud money found | Lift over random |
| ---: | ---: | ---: | ---: |
| 0.5% | 96.30% | 99.67% | 192.6x |
| 1.0% | 99.41% | 99.89% | 99.4x |
| 2.0% | 99.70% | 99.96% | 49.9x |
| 5.0% | 100.00% | 100.00% | 20.0x |

![Gain chart of the deployed model on test](../reports/figures/m5_09_serving_gain.png)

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

## 6. Out-of-time results

The out-of-time (OOT) stream covers steps 401 to 743: 575,590 payments and 3,736 frauds. Legitimate traffic falls while fraud does not, so the fraud rate rises from 0.0675% to 0.6491%.

- Raw AP rises to 0.9442. This is **not** an improvement. AP rises with the fraud rate.
- Restated at the validation fraud rate, AP is 0.8861 on validation, 0.8634 on test and **0.8261** on OOT. The ranking gets slightly worse over time.
- The review rate stays at 2.25% and the false-block rate at 0.0045%, both within the limits.
- The model misses 13 OOT frauds.

The [monitoring report](monitoring_report.md) follows these numbers window by window and says when to retrain.

![Error analysis and OOT shift from the first benchmark](../reports/figures/m5_05_error_analysis_and_oot_shift.png)

---

## 7. Which feature groups matter

LightGBM is trained on each feature group with the same settings. Each number is the mean and standard deviation over five training draws. A draw holds all 3,175 training frauds and 20 random legitimate payments per fraud. Validation and test keep every row (`reports/ablation_v2.json`).

| Feature group | Features | Val AP | Test AP | Frauds in top 5% | Fraud money in top 1% | Test cost, USD million |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. PaySim columns only | 16 | 0.8525 ± 0.0088 | 0.8455 ± 0.0026 | 100.0% | 99.9% | 0.32 ± 0.24 |
| B. Synthetic columns only | 27 | 0.0191 ± 0.0026 | 0.0481 ± 0.0160 | 52.2% | 76.3% | 126.91 ± 30.22 |
| C. All columns | 43 | 0.8278 ± 0.0071 | 0.8236 ± 0.0034 | 100.0% | 99.8% | 0.18 ± 0.03 |
| D. All columns without balances | 39 | 0.2930 ± 0.0557 | 0.4625 ± 0.0373 | 87.3% | 96.9% | 14.63 ± 0.82 |
| E. PaySim columns without balances | 12 | 0.2307 ± 0.0382 | 0.3873 ± 0.0366 | 85.9% | 96.7% | 16.90 ± 0.57 |

- **PaySim columns carry the signal.** Synthetic columns alone reach only 0.048 AP. Adding them to the PaySim columns lowers test AP from 0.845 to 0.824. This was expected: the v2 generator gives them a weak signal on purpose, so that the model cannot learn our own assumptions.
- **They help when balances are missing.** Without balances, adding them raises test AP from 0.387 to 0.462. This matters because a payment gateway often cannot see the sender's bank balance.
- **Balances are the largest dependency.** Removing them costs 0.36 AP.

An earlier version of this table reported 0.67 for groups A and C. Those runs trained on all rows without weights, and early stopping kept a single tree. Undersampling fixes that. We keep all 42 features in the deployed model, because the analyst console and the API need the context fields and the no-balance result favours them. `is_zero_amount` stays pruned. Feature decisions are in `reports/feature_selection.json` and `docs/feature_leakage_checklist.md`.

![TreeSHAP for group D on the test split](../reports/figures/m5_06_ablation_shap_no_balance.png)

## 8. SHAP for the deployed blend

Section 5 explains XGBoost and the network separately. TreeSHAP reads only the XGBoost branch, which carries 20% of the deployed score, so it could not explain the decision an analyst sees. `src/models/blend_shap.py` now estimates Shapley values for the blended score itself. The API and the analyst console use the same code.

- **Signal groups.** The 42 features form 14 groups. Columns that describe one signal move together, for example the four time-of-day columns.
- **Reference.** Contributions compare a transaction with 32 random legitimate validation transactions (`artifacts/shap_reference.npz`).
- **Scale.** Values are log-odds of the blend before its final monotone calibrator. They add up to the score, with a largest gap of 1e-14.
- **Error.** Values are sampled, so individual cases carry error bars. Small bars that cross zero should not be read as reasons.

Mean absolute contribution on the test split, log-odds (`reports/blend_shap_v2.json`):

| Signal group | Fraud (n = 400) | Legitimate sent to review (n = 400) | Legitimate, random (n = 400) |
| --- | ---: | ---: | ---: |
| Transaction type | 4.43 | 2.35 | 0.66 |
| Sender balance | 5.17 | 1.31 | 0.49 |
| Amount | 6.22 | 1.75 | 0.24 |
| Time of day | 1.26 | 0.20 | 0.06 |
| Recipient profile | 1.00 | 0.31 | 0.20 |
| Device history | 0.70 | 0.33 | 0.10 |

Amount, sender balance and transaction type account for **79%** of the total attribution on fraud and **74%** on legitimate transactions sent to review. The synthetic context signals add little, which agrees with the feature-group test in section 7. Legitimate transactions reach the queue for the same three reasons as fraud, so analysts need other evidence to clear them. Contributions describe the model score. They do not show what causes fraud.

![Blend SHAP by signal group](../reports/figures/m5_10_blend_shap_global.png)
![Blend SHAP for three test cases](../reports/figures/m5_11_blend_shap_cases.png)

Reproduce with `python -m src.models.explain_blend`.

## 9. Cost-sensitive learning by transaction amount

The current XGBoost branch weights every fraud by 5, although missing a USD 1,000,000 fraud costs far more than missing a USD 100 one. `src/models/cost_sensitive.py` tests the amount at two points: as a **training weight**, and in the **decision** by choosing the cheapest expected action per transaction. All XGBoost variants share the same rows, settings and seed. The log, square-root and linear variants keep the average fraud weight at 5. Weighting, calibration and policy were chosen on validation only.

Total cost in USD with tuned thresholds, assuming analysts catch every reviewed fraud (`reports/cost_sensitive_v2.json`):

| Model | Test AP | Val cost | Test cost | OOT cost | Missed frauds test / OOT |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost, no weights | 0.8403 | 171,926 | 427,150 | 1,852,923 | 4 / 37 |
| XGBoost, every fraud x5 (current approach) | 0.8326 | 133,958 | 271,842 | 890,321 | 4 / 16 |
| XGBoost, log(amount) | 0.8413 | 148,435 | 151,880 | 259,760 | 0 / 5 |
| XGBoost, sqrt(amount), **selected on validation** | 0.8393 | 127,970 | 216,334 | 578,201 | 5 / 31 |
| XGBoost, amount | 0.8308 | 204,804 | 223,691 | 257,224 | 3 / 24 |
| XGBoost, full cost ratio (loss / USD 4) | 0.8104 | 201,244 | 200,294 | 455,577 | 0 / 10 |
| **Deployed blend** (unchanged) | 0.8667 | 97,600 | 571,167 | 1,529,400 | 2 / 13 |
| Blend rebuilt with the x5 XGBoost | 0.8696 | 100,705 | 545,759 | 2,709,358 | 2 / 19 |
| Blend rebuilt with the sqrt(amount) XGBoost | 0.8724 | 75,722 | 1,305,879 | 4,427,361 | 4 / 31 |

Cost change against the current approach, with a paired 95% bootstrap interval in USD. Negative means cheaper. The 90% rows retune both policies for analysts who catch 90% of reviewed fraud, as in the capacity analysis.

| Cost-sensitive step | Analyst catch rate | Test | OOT |
| --- | --- | ---: | ---: |
| training, XGBoost alone | 100% | -56k (-297k to +162k) | -312k (-885k to +121k) |
| training, XGBoost alone | 90% | -55k (-291k to +173k) | -745k (-1,359k to -246k) |
| training, inside the blend | 100% | +760k (-14k to +2,065k) | +1,718k (+168k to +3,611k) |
| training, inside the blend | 90% | +653k (-63k to +1,858k) | +1,349k (-119k to +3,074k) |
| decision rule, deployed blend | 100% | -12k (-20k to +4k) | +899k (+449k to +1,459k) |
| decision rule, deployed blend | 90% | +20k (-96k to +143k) | +375k (-189k to +1,001k) |

![Cost change of each cost-sensitive step](../reports/figures/m5_12_cost_sensitive_differences.png)

**Decision: keep the deployed model.** Amount weighting lowers the estimated cost of XGBoost alone, but only the OOT result at a 90% catch rate has an interval below zero. The same weights raise the estimated cost of the blend on both holdouts. The expected-cost rule brings no reliable gain on test and costs more on OOT at a 100% catch rate.

**Why validation misled.** Each policy misses only 0 to 11 frauds on validation or test, and one fraud can be worth more than USD 1 million. Lowest validation cost therefore depends on a few cases. The intervals cover which transactions occur, not the randomness of training, because each variant was trained once with one seed.

**Data note.** Retrained models use the rebuilt v2 context listed in `reports/data_manifest.json`. The deployed branches appear to come from an earlier build: the saved XGBoost reached validation AP 0.8818 in training, against 0.8450 for the same settings here. Compare the retrained rows with each other first.

Reproduce with `python -m src.models.cost_sensitive`. Training takes about 25 minutes on 4 CPU cores and caches scores in `data/cost_sensitive/`.

## 10. Optimised use of analysts and OTP

The deployed queue uses an OTP only when a case has waited too long. We replaced it with a small optimisation that runs each hour: maximise the expected money saved, subject to analyst capacity. With the same 28 analysts it lowers simulated operating cost on test from USD 6.79 million to USD 4.72 million (-31%). The 95% interval of the difference is USD -2.56 to -1.67 million.

The gain needs an OTP that stops some of the frauds analysts miss. We assume 35%. At 0% there is no gain, and at 10% the cost falls by about 8%. Method, results and limits are in [the routing document](optimal_routing.md).

## Appendix A — Legacy v1 results (superseded by the v2 body above)

All numbers in this appendix come from the **v1** synthetic data and the v1 training run. They are kept for traceability only and must not be compared directly with the v2 numbers above.

### A.1 B21 — Cost-based replay of the saved v1 benchmark (v1 results)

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

Reproduce with `python -m src.models.champion_selection --benchmark reports/modeling_summary_v1.json --output reports/cost_champion_v1.json` (the v1 benchmark was saved as `reports/modeling_summary_v1.json` when the v2 run replaced `reports/modeling_summary.json`).

### A.2 Historical v1 run with XGBoost (v1 results)
- **Multi-Paradigm Benchmark:** We trained and evaluated **4 distinct model families** across 3.79M training transactions: **Logistic Regression** (Linear), **Random Forest** (Bagging), **XGBoost & LightGBM** (Gradient Boosted Trees), and a 100% original PyTorch **Deep Learning `TabularResNet` with Entity Embeddings** (comparing **Binary Focal Loss** vs. **Weighted BCE**), plus a **Hybrid GBDT + TabularResNet Blend**.
- **Champion Model (`XGBoost (GBDT CUDA)`):** Selected strictly on Validation expected business cost and calibrated AUC-PR. On untouched **`test_in_regime` (`step 341..400`, 1,001,386 tx, 676 frauds)**:
  - **Test AUC-PR:** **0.92503** (vs. random baseline `0.00068`)
  - **Recall @ FPR <= 1.0%:** **98.52%**
  - **Net Financial Loss Avoided:** **$1,160,289,257.25** (**100.0%** of fraudulent dollar exposure prevented, cutting total expected cost from `$1,160,421,851.25` down to `$132,594.00`).
- **Deep Learning Branch (`TabularResNet` Focal Loss) Performance:** Achieves **Test AUC-PR = 0.88779** and prevents **$1,159,338,709.56** (`99.9%` of fraud dollars) with an ONNX footprint of only **1.67 MB** (`0.533 ms/tx` CPU latency) — proving competitive tabular deep learning viability and seamless Module 6 free-tier deployment.


### A.3 v1 classification benchmark (`Test In-Regime: step 341..400`, v1)

| Model | Test AUC-PR | Fraud rate | AP / fraud rate | Test ROC-AUC | Recall @ FPR<=1% | Maximum swept F1 (reference) | Brier (Raw -> OOF-Cal) | CPU Latency | Artifact Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Logistic Regression (Linear) | **0.67709** | 0.0675% | 1003.0 | 0.99626 | 0.9112 | 0.6203 | 0.02703 -> 0.00033 | 0.191 ms | 0.00 MB |
| Random Forest (Bagging) | **0.83375** | 0.0675% | 1235.1 | 0.99846 | 0.9615 | 0.7622 | 0.00515 -> 0.00021 | 36.415 ms | 4.20 MB |
| XGBoost (GBDT CUDA) | **0.92503** | 0.0675% | 1370.3 | 0.99959 | 0.9852 | 0.8540 | 0.00012 -> 0.00012 | 5.834 ms | 0.60 MB |
| LightGBM (GBDT) | **0.91812** | 0.0675% | 1360.0 | 0.99956 | 0.9882 | 0.8517 | 0.00051 -> 0.00013 | 3.643 ms | 1.60 MB |
| TabularResNet DL (Focal Loss) | **0.88779** | 0.0675% | 1315.1 | 0.99735 | 0.9630 | 0.8229 | 0.00037 -> 0.00015 | 0.533 ms | 1.67 MB |
| TabularResNet DL (Weighted BCE) | **0.85857** | 0.0675% | 1271.8 | 0.99565 | 0.9423 | 0.7780 | 0.00083 -> 0.00018 | 0.518 ms | 1.67 MB |
| Hybrid Blend (80%XGB+20%DL) | **0.93060** | 0.0675% | 1378.5 | 0.99963 | 0.9896 | 0.8626 | 0.00011 -> 0.00011 | 6.367 ms | 2.27 MB |

### A.4 v1 Out-of-Time regime (`OOT Drift Stream: step 401..743`, v1)

| Model | OOT AUC-PR | Fraud rate | AP / fraud rate | Combined Catch Rate | OOT Auto-Block FPR | OOT Review Rate | OOT Net Loss Avoided (% $) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (Linear) | 0.85903 | 0.6491% | 132.3 | 99.14% | 0.7276% | 5.56% | $5,764,355,013 (99.8%) |
| Random Forest (Bagging) | 0.93279 | 0.6491% | 143.7 | 98.77% | 0.0031% | 2.90% | $5,769,437,687 (99.9%) |
| XGBoost (GBDT CUDA) | 0.96369 | 0.6491% | 148.5 | 99.81% | 0.0059% | 4.33% | $5,772,506,840 (100.0%) |
| TabularResNet DL (Focal Loss) | 0.95473 | 0.6491% | 147.1 | 99.17% | 0.0035% | 3.99% | $5,769,812,096 (100.0%) |
| Hybrid Blend (80%XGB+20%DL) | 0.97029 | 0.6491% | 149.5 | 99.84% | 0.0063% | 5.32% | $5,772,514,965 (100.0%) |


## Appendix B — First v2 benchmark (superseded)

This benchmark used an earlier build of the v2 data. Do not compare it with sections 2 to 4.

### B.1 Executive Summary
- **Champion Model (`Hybrid Blend (20%XGB+80%DL)`):** Selected strictly by **lowest Validation Expected Total Cost (`$83,328.00`)** among ALL candidates satisfying `review <= 5%` and `Auto-Block FPR <= 1%` (`artifacts/champion.json`).
- **Locked Test In-Regime Performance (`prevalence = 0.0675%`):**
  - **Test AUC-PR:** **0.90470** (**1340.2x** baseline prevalence) | **Recall @ FPR <= 1%:** **99.70%**
  - **Frauds Caught (Counts):** **676/676** combined (`506` Auto-Blocked + `170` Manual Review, **0** missed; **19** false Auto-Blocks = `0.0019%` FPR).
  - **Simulated Net Loss Avoided (`*`):** **$1,160,336,846.25** (`100.0%` of fraud dollars, reducing simulated cost from `$1,160,421,851.25` to `$85,005.00`).
- **Deep Learning Branch (`TabularResNet Focal`, ONNX `1.67 MB`, `0.547 ms/tx`):** Achieves **Test AUC-PR = 0.89285** (`1322.6x` prevalence), ranking ahead of individual GBDTs on raw ranking accuracy.

### B.2 Classification & Locked-Threshold Benchmark (`Test Prevalence = 0.0675%`)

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

### B.3 Cost-Based Champion Selection & Operational Guardrails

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

#### B.3.1 Champion Confusion Matrices at Locked Thresholds (`Test In-Regime`, `n = 1,001,386`)

| Decision Positive Definition | TP | FP | FN | TN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Flagged (`MANUAL_REVIEW` or `AUTO_BLOCK`)** | 676 | 21,029 | 0 | 979,681 | 3.11% | 100.00% | 97.8986% | 0.0604 |
| **`AUTO_BLOCK` Only** | 506 | 19 | 170 | 1,000,691 | 96.38% | 74.85% | 99.99810% | 0.8426 |

### B.4 Cumulative Gain & Lift at 5% Analyst Queue Capacity (`Test In-Regime`)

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


### B.5 Error Analysis & Separate Out-of-Time Regime (`OOT Prevalence = 0.6491%`)

#### B.5.1 Champion Error Breakdown (`Test In-Regime`)
| Amount Bracket | Total Tx | Frauds | Frauds Caught | Missed Frauds (FN) | False Auto-Blocks (FP) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `<=10k` | 174,484 | 17 | 17 | 0 | 0 |
| `10k-100k` | 371,897 | 106 | 106 | 0 | 5 |
| `100k-500k` | 395,440 | 220 | 220 | 0 | 8 |
| `>500k` | 59,565 | 333 | 333 | 0 | 6 |

#### B.5.2 Out-of-Time Regime Collapse (`OOT Drift Stream: step 401..743`, 575,590 tx, 3,736 frauds)
> **Strict Methodological Note:** Because `OOT` fraud prevalence (**0.6491%**) is **~9.6x** higher than `Test In-Regime` (**0.0675%**), raw `OOT AUC-PR` cannot be compared directly against `Test AUC-PR`. We evaluate OOT strictly using **`AP / Prevalence`** and **queue guardrail compliance**:

| Model | OOT AUC-PR (`prev=0.6491%`) | OOT `AP / Prev` | Combined Catch | OOT Block FPR | OOT Review Rate | OOT Guardrail OK | Simulated OOT Avoided (`*`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Logistic Regression (Linear) | 0.66333 | 102.2x | 97.11% | 1.1463% | 5.46% | FAIL | $5,757,368,232 (99.7%) |
| Random Forest (Bagging) | 0.86534 | 133.3x | 99.30% | 0.7170% | 5.35% | FAIL | $5,772,186,795 (100.0%) |
| XGBoost (GBDT CUDA) | 0.92508 | 142.5x | 99.25% | 0.0142% | 2.21% | PASS | $5,771,538,443 (100.0%) |
| TabularResNet DL (Focal Loss) | 0.95542 | 147.2x | 98.50% | 0.0051% | 0.91% | PASS | $5,763,866,319 (99.8%) |
| Hybrid Blend (20%XGB+80%DL) | 0.96137 | 148.1x | 99.76% | 0.0049% | 2.39% | PASS | $5,772,169,510 (100.0%) |

![Module 5 Error Analysis and OOT Shift](../reports/figures/m5_05_error_analysis_and_oot_shift.png)
