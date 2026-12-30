# Section C — Causal Feature Engineering (Module 3–4) and ML/DL Modeling (Module 5)

> **Older draft.** Written for data v2 and not updated for v3. The current report is in [report/final](../final/main.tex). Take numbers from the [modeling report](../../docs/modeling_report.md) and the other files in `docs/` when the final report is written.

*Author: P3 (ML Modeling). Covers deliverables `B16` (Leakage Checklist & Feature Selection), `B17` (Shallow & Cost Decision Trees), `B19` (Classical ML & PyTorch TabularResNet retraining on data `v2`), and `B20` (TreeSHAP vs. Integrated Gradients explainability). Every number below cites its backing artifact or report file in brackets.*

---

## C.1 Causal Feature Engineering & Leakage Audit (`B16` / Việc 18)

All candidate variables were audited against decision-time availability (`T`) in `docs/feature_leakage_checklist.md` (`artifacts/feature_spec.json`, `data_version = v2`). Three rules govern the feature matrix:

1. **Direct post-transaction leakage excluded:** `newbalanceOrig`, `newbalanceDest`, and `isFlaggedFraud` are unavailable before settlement clears and were permanently dropped (`excluded_leakage_and_id_cols`), along with `customer_id`, `nameOrig`, `nameDest`, and `device_id`.
2. **PaySim simulator shortcuts excluded:** `is_exact_balance_drain_attempt`, `amount_to_oldbalance_org_ratio`, and `is_amount_gt_oldbalance_org` were removed because PaySim sets `amount == oldbalanceOrg` on `99.04%` of frauds vs. `0.0008%` of legitimate rows (`AUC-PR = 0.99999`), which would mask synthetic signal evaluation (`docs/feature_engineering_report.md`).
3. **Past-only entity aggregates (`step <= t - 1`):** Because sender `nameOrig` repeats in only `0.29%` of PaySim transactions (`99.7%` cold-start), causal velocity is anchored on `device_id` (`92.83%` repeat in `v2`) and counterparty `nameDest` (`64.44%` repeat) using `(entity, step)` cumulative sums minus the current step so zero same-step or future information leaks (`src/features/build_features.py`).
4. **High-balance caution note:** `oldbalanceOrg` and `oldbalanceDest` are marked `Caution` in `docs/feature_leakage_checklist.md` because real checkout gateways often lack full pre-transaction ledger balances.

### Zero-Gain Feature Pruning & Dual Preprocessing

Evaluating **43** candidate features with fixed LightGBM on chronological `Train` (`step <= 280`) -> `Val` (`step 281..340`, `prevalence = 0.0631%`) confirmed that `is_zero_amount` contributed zero incremental validation precision (`Val AUC-PR = 0.87251` before and after pruning, `delta = +0.00000`, `reports/feature_imbalance_summary.json`). Pruning `is_zero_amount` yields **42 active model features** (36 numeric/binary + 6 categorical) (`artifacts/feature_spec.json`).

Dual preprocessing transformers fit strictly on `Train`:
- **Tree pipeline (`XGBoost`, `LightGBM`, `Random Forest`, `Shallow DT`):** Native integer/categorical encoding (`categorical_vocabs`).
- **Linear & Deep Learning (`TabularResNet`) pipeline:** `log1p` transform on 15 right-skewed continuous features -> `RobustScaler` (`artifacts/dl_scaler.joblib`) clipped to `[-10, 10]`, `OneHotEncoder` (`artifacts/linear_ohe.joblib`, 97 dense dims), plus learned entity embeddings for `TabularResNet` (`docs/feature_engineering_report.md`).

### Class-Imbalance Strategy Benchmark (`Train -> Val`)

| Imbalance Strategy | Train Rows Used | Fraud Rows Used | Val AUC-PR | Val ROC-AUC | Recall @ FPR<=1% | Brier Score | Mean Pred Prob |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unweighted (Baseline) | 3,792,821 | 3,175 | **0.57827** | 0.86921 | 71.57% | 0.000457 | 0.00150 |
| Class Weights (`scale_pos_weight`) | 3,792,821 | 3,175 | **0.01984** | 0.98160 | 0.00% | 0.033519 | 0.03572 |
| Controlled Undersampling (`1:20`) | 66,675 | 3,175 | **0.85838** | 0.99930 | 97.60% | 0.001249 | 0.00498 |
| **SMOTE Hybrid (`RUS 1:40 -> SMOTE 1:10`)** | 139,700 | 12,700 | **0.87251** | 0.99943 | **98.72%** | 0.000595 | 0.00195 |

*(Source: `reports/feature_imbalance_summary.json`.)* `SMOTE Hybrid` wins validation ranking (`AUC-PR = 0.87251`, `98.72%` recall at `1%` FPR), while raw `Unweighted` matches the true empirical validation prior (`0.000631`) most closely. Consequently, all candidate models pass 5-fold out-of-fold calibration on `Val` before thresholding (`docs/feature_engineering_report.md`).

![Imbalance Strategy Benchmark](../../reports/figures/m4_imbalance_comparison.png)

---

## C.2 Interpretable Shallow Decision Tree & Cost Decision Tree (`B17` / Việc 9)

To establish an auditable baseline (`src/models/train_classical.py`), we trained a depth-4 `DecisionTreeClassifier` (`max_depth=4`, `min_samples_leaf=500`, `class_weight="balanced"`, `10` leaf nodes; `artifacts/dt_shallow.joblib`). On `Val` (`AUC-PR = 0.01629`) and `Test In-Regime` (`AUC-PR = 0.01749`, `1.1603 ms` CPU latency), three readable `IF-THEN` analyst rules emerge (`docs/decision_tree_rules.md`, `reports/decision_tree_rules.txt`):

1. `is_high_risk_type > 0.50 AND oldbalanceOrg > 113,269.55 AND amount > 113,251.03` -> `96.1%` weighted fraud share (`n = 12,027`).
2. `is_high_risk_type > 0.50 AND oldbalanceOrg <= 31,329.31 AND amount <= 31,078.92 AND oldbalanceOrg > 118.50` -> `89.8%` weighted fraud share (`n = 3,599`).
3. `is_high_risk_type > 0.50 AND 31,329.31 < oldbalanceOrg <= 113,269.55 AND amount <= 112,677.62` -> `87.4%` weighted fraud share (`n = 7,152`).

![Shallow Decision Tree](../../reports/figures/m5_00_shallow_tree.png)

Pairing this baseline with an **Analytical Expected-Cost Decision Tree** (`reports/figures/m5_00b_cost_decision_tree.png`) under `\$4` review, `\$15` false-decline block, `amount + \$25` missed fraud, and `100%` analyst catch rate yields two closed-form breakeven thresholds (`docs/decision_tree_rules.md`):
- **Review cheaper than Auto-Approve:** $p > \frac{4}{A + 25}$ (falls from `3.2000%` at `$100` to `0.0009%` at PaySim median fraud `$441,423`).
- **Auto-Block cheaper than Manual Review:** $(1 - p)\cdot 15 < 4 \iff p > \frac{11}{15} \approx 0.7333$.

---

## C.3 Multi-Family Model Benchmark on Data `v2` (`B19`)

Eight candidate models across four families---Linear/Shallow baselines (`logreg`, `dt_shallow`), Bagging/Boosting trees (`rf`, `xgb`, `lgbm`), Cost-Aware Deep Learning (`TabularResNet` with Focal Loss $\gamma=2.0, \alpha=0.75$ and Weighted BCE; `src/models/tabular_resnet.py`, `src/models/train_dl.py`), and a Convex Hybrid Blend (`20% XGBoost + 80% Focal TabularResNet`)---were trained on `Train` (`steps 1..280`), calibrated/tuned on `Val` (`steps 281..340`, `prev = 0.0631%`), and evaluated once on `Test In-Regime` (`steps 341..400`, `prev = 0.0675%`). Because raw `AUC-PR` scales with dataset fraud prevalence, the table also reports prevalence-normalized lift (`Test AP / Prev`) (`docs/modeling_report.md`, `reports/modeling_summary.json`):

| Model | Val AUC-PR (`prev=0.0631%`) | Test AUC-PR (`prev=0.0675%`) | Test `AP / Prev` | Recall @ FPR<=1% | Brier (Raw -> Cal) | CPU Latency |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Logistic Regression | 0.33251 | 0.37096 | 549.5x | 79.44% | `0.04142 -> 0.00051` | 0.200 ms |
| Shallow Decision Tree (`d=4`) | 0.01593 | 0.01749 | 25.9x | 0.00% | `0.05040 -> 0.00066` | 1.160 ms |
| Random Forest | 0.73294 | 0.75635 | 1,120.4x | 93.34% | `0.00854 -> 0.00027` | 36.089 ms |
| XGBoost (GBDT) | 0.87459 | 0.86304 | 1,278.5x | 97.34% | `0.00020 -> 0.00017` | 5.621 ms |
| LightGBM (GBDT) | 0.87101 | 0.86921 | 1,287.6x | 98.52% | `0.00061 -> 0.00018` | 3.762 ms |
| `TabularResNet` (Weighted BCE) | 0.87895 | 0.86881 | 1,287.0x | 96.89% | `0.00054 -> 0.00018` | 0.550 ms |
| `TabularResNet` (Focal Loss) | 0.90212 | 0.89285 | 1,322.6x | 99.11% | `0.00045 -> 0.00016` | **0.547 ms** |
| **Hybrid Blend (`20% XGB + 80% DL Focal`)** | **0.91179** | **0.90470** | **1,340.2x** | **99.70%** | **`0.00015 -> 0.00015`** | 6.168 ms |

Key modeling findings (`reports/modeling_summary.json`, `reports/dl_training_history.json`):
- **Focal Loss lifts deep tabular ranking above single GBDTs:** Replacing Weighted BCE (`Test AP = 0.86881`) with Focal Loss (`Test AP = 0.89285`, `ONNX 1.67 MB`, `0.547 ms/tx`) surpasses both standalone XGBoost (`0.86304`) and LightGBM (`0.86921`).
- **Cross-family blending stabilizes calibration & cost:** Combining `20% XGBoost` with `80% Focal TabularResNet` achieves top Test AP (`0.90470`, `1,340.2x` baseline prevalence), `99.70%` recall within `1%` FPR, and `0.00015` Brier score, reducing test net operational cost to `$85,005` under `$4/$15` unit costs assuming `100%` analyst catch rate (see P4 `Section C` cost evaluation).

![Test PR Curves and AUC-PR](../../reports/figures/m5_01_pr_curves_and_auc_pr.png)
![DL Training Dynamics and Calibration](../../reports/figures/m5_02_dl_training_and_calibration.png)

---

## C.4 Cross-Family Attribution Consensus (`B20` — TreeSHAP vs. Integrated Gradients)

To explain *what drives model scores* without equating attribution to causal proof, we compared TreeSHAP (XGBoost, mean `|SHAP|` log-odds impact) against Integrated Gradients (`TabularResNet Focal`, mean `|IG|` probability impact) (`docs/modeling_report.md`, `reports/figures/m5_04_explainability_shap_vs_ig.png`):

| Rank | TreeSHAP (`XGB`) — Mean `|SHAP|` | Integrated Gradients (`TabularResNet DL`) — Mean `|IG|` |
| :---: | --- | --- |
| 1 | `oldbalanceOrg` (`2.3065`) | `oldbalanceOrg` (`0.5440`) |
| 2 | `is_high_risk_type` (`1.7305`) | `amount` (`0.2485`) |
| 3 | `amount` (`1.5594`) | `type` (`0.2422`) |
| 4 | `type` (`0.9841`) | `channel` (`0.1695`) |
| 5 | `oldbalanceDest` (`0.4873`) | `is_high_risk_type` (`0.0390`) |
| 6 | `account_age_days` (`0.3278`) | `hour_sin` (`0.0385`) |

Both tree and neural models agree strongly on the core PaySim risk signature (`oldbalanceOrg`, `amount`, `type`, `is_high_risk_type`), while the residual network places additional continuous attribution on contextual `channel` embeddings and temporal/session signals (`hour_sin`, `ip_country`), explaining why blending both families improves grey-zone separation.

![TreeSHAP vs Integrated Gradients](../../reports/figures/m5_04_explainability_shap_vs_ig.png)

These two methods explain each branch on its own. Shapley values for the deployed blend, and the amount-based cost-sensitive experiment, are in sections 8 and 9 of the [modeling report](../../docs/modeling_report.md).

---

## C.5 Feature-group ablation

All five models use the same LightGBM settings and the same rebuilt v2 time splits. The numbers below use 3,792,821 train, 992,823 validation, and 1,001,386 in-regime test rows (`reports/ablation_v2.json`). The full feature candidate set includes `is_zero_amount`, as specified for PaySim-only. Its official keep/drop status stays **pruned**. Production feature decisions and pre-authorization availability are recorded in `reports/feature_selection.json`, based on `artifacts/feature_spec.json` and `docs/feature_leakage_checklist.md`.

| Configuration |  Features |  Val AP |  Val fraud rate |  Test AP |  Test fraud rate |  AP / rate |  Case recall @5% |  USD recall @1% |  USD recall @5% |  Test cost (USD) |  Review rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_paysim_only` | 16 | 0.61909 | 0.0631% | 0.67142 | 0.0675% | 994.6× | 76.48% | 96.52% | 96.61% | 41,664,970.88 | 0.06% |
| `B_synthetic_only` | 27 | 0.00806 | 0.0631% | 0.02985 | 0.0675% | 44.2× | 49.26% | 65.01% | 80.52% | 224,982,604.03 | 4.64% |
| `C_full` | 43 | 0.61852 | 0.0631% | 0.66308 | 0.0675% | 982.2× | 76.48% | 96.52% | 96.61% | 41,397,285.03 | 0.09% |
| `D_full_no_balance` | 39 | 0.32134 | 0.0631% | 0.39198 | 0.0675% | 580.7× | 77.81% | 74.58% | 78.23% | 251,984,474.49 | 5.10% |
| `E_paysim_no_balance` | 12 | 0.25696 | 0.0631% | 0.34394 | 0.0675% | 509.5× | 78.70% | 88.04% | 90.78% | 106,297,573.35 | 5.03% |

PaySim-only reached **0.67142 AP**. Adding synthetic features changed full-model AP to **0.66308**, while synthetic-only scored **0.02985**. Removing the four pre-transaction balance fields and flags changed full-model AP to **0.39198**, and PaySim-only AP to **0.34394**. The differences describe this set of counterfactual feature configurations under the team's data generation assumptions, including whether a gateway could observe bank balances (`reports/ablation_v2.json`).

The top-k measures rank the same test transactions by model score, with ties resolved in original file order. Early stopping retained one tree in A and C. Interpret their tied rankings accordingly. Case recall uses positive transaction counts and value recall uses fraudulent amount. Comparing the two no-balance configurations, D has higher AP, while E captures more fraud USD in the top 5%. Both exceed the 5% review cap on test despite validation-only threshold selection (`reports/ablation_v2.json`). The saved production artifacts require a separate provenance and parity check with the rebuilt context.

![TreeSHAP for configuration D](../../reports/figures/m5_06_ablation_shap_no_balance.png)
