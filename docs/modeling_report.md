# Module 5: Modeling report

## 1. Summary

- **Deployed model:** a blend of 80% XGBoost and 20% TabularResNet, a small neural network. It has the lowest validation cost of the seven saved models, within the limits of 5% reviews and 1% false blocks.
- **Test result:** average precision (AP) **0.940** at a fraud rate of 0.0675%. It flags all 676 frauds and blocks 643 of them automatically. It sends 0.97% of payments to review and wrongly blocks 521 of 1,000,710 legitimate payments (0.05%).
- **Main optimisation, the block threshold:** 2%, chosen on validation to stay close to the best cost whether or not analysts are perfect. Compared with 70% on the 17 days after validation, fraud that depends on an analyst falls by 88%, from USD 205 million to USD 24.6 million. The price is 951 more legitimate payments blocked, 0.06% of the total. See sections 3 and 10.
- **What the synthetic history adds:** in a like-for-like test, AP is 0.909 with it and 0.840 without it. This part of the result rests on our own assumptions. See section 7.
- **Extension, an adaptive threshold:** the same rule chooses the threshold again each day. In a replay it cuts that fraud further, to USD 11.2 million, for 806 more legitimate payments blocked. It needs labels within about a day, so the deployed threshold stays fixed. See section 11.
- **Main weakness:** the model leans on amount and balance. When fraudsters halve their payments, automatic blocking falls from 96% to 86%. See the [monitoring report](monitoring_report.md).

**How the data is used**

| Period | Steps | Payments | Frauds | Used for |
| --- | --- | ---: | ---: | --- |
| Train, fitting | 1 to 240 | 3,190,681 | 2,719 | Fitting candidates |
| Train, tuning window | 241 to 280 | 602,140 | 456 | Number of trees, epochs and class weights. The final models are then refitted on steps 1 to 280. |
| Validation | 281 to 340 | 992,823 | 626 | Calibration, blend weight and thresholds |
| Test | 341 to 400 | 1,001,386 | 676 | Final result. Never used to choose anything. |
| Out-of-time (OOT) | 401 to 743 | 575,590 | 3,736 | Drift and monitoring |

All dollar values are simulated on PaySim. Every number in sections 2 to 4 comes from the saved models, scored again on the files in `reports/data_manifest.json`.

## 2. Comparison of models

Thresholds are chosen on validation and then fixed. To compare models fairly, every model here gets the cheapest thresholds for analysts who miss nothing. The deployed block threshold is lower, see section 3. The brackets are 95% bootstrap intervals. Accuracy is not reported because approving everything is already 99.93% accurate.

| Model | Val AP | Test AP | Recall at 1% FPR | Flagged: precision / recall / F1 | Auto-block: precision / recall / F1 |
| --- | ---: | ---: | ---: | --- | --- |
| Logistic Regression | 0.5847 | 0.6265 (0.598 to 0.665) | 0.9172 | 0.0162 / 0.9896 / 0.0319 | 0.9205 / 0.3254 / 0.4809 |
| Decision Tree (depth 4) | 0.0163 | 0.0174 (0.016 to 0.019) | 0.0000 | 0.0148 / 0.8536 / 0.0291 | 0.0000 / 0.0000 / 0.0000 |
| Random Forest | 0.8648 | 0.8452 (0.823 to 0.871) | 0.9882 | 0.0470 / 0.9956 / 0.0898 | 0.9264 / 0.5962 / 0.7255 |
| XGBoost | 0.9459 | 0.9304 (0.917 to 0.946) | 1.0000 | 0.0454 / 1.0000 / 0.0868 | 0.9520 / 0.8210 / 0.8817 |
| LightGBM | 0.9479 | 0.9390 (0.927 to 0.952) | 1.0000 | 0.0379 / 1.0000 / 0.0731 | 0.9571 / 0.8254 / 0.8864 |
| TabularResNet | 0.9114 | 0.8911 (0.871 to 0.910) | 0.9793 | 0.0236 / 0.9941 / 0.0461 | 0.9601 / 0.7115 / 0.8173 |
| **Blend (80% XGBoost + 20% TabularResNet)** | 0.9522 | 0.9396 (0.928 to 0.953) | 1.0000 | 0.0619 / 1.0000 / 0.1166 | 0.9705 / 0.7796 / 0.8646 |

"Flagged" means reviewed or blocked. Its precision is low by design, because a review costs USD 4 and a missed fraud costs the full amount. Source: `reports/benchmark_replay_v3.json`.

- **Boosted trees win.** XGBoost, LightGBM and the blend are close, and their intervals overlap. The linear model and the single tree are far behind.
- **The network adds little.** Its AP alone is 0.891. The blend has a higher AP than calibrated XGBoost (0.940 against 0.930), but XGBoost before calibration already reaches 0.943. Calibration gives many payments the same score, and the network mainly breaks those ties. The practical gain is fewer reviews: 1.04% of payments on test against 1.43%.
- **LightGBM is not deployed.** Its validation cost is higher than that of XGBoost. We also tested it inside the blend, see below.
- **Focal loss beats weighted cross-entropy** for the network: test AP 0.891 against 0.873 in the training run. The second network was not saved, so it is not in the table. Cross-entropy without weights ties with focal loss, see [the imbalance matrix](imbalance_matrix.md).
- **The three baselines use full class weights here.** That is not their best setting. A better one raises them to 0.728, 0.426 and 0.887, still below the boosted trees.

![Precision-recall curves](../reports/figures/m5_01_pr_curves_and_auc_pr.png)
![Network training and calibration](../reports/figures/m5_02_dl_training_and_calibration.png)

### Why not blend XGBoost with LightGBM?

They have the highest AP of the single models, so we tested the pair, and all three models together. Every candidate follows the same steps as the current blend: calibration out of fold, weights with the highest validation AP, and thresholds chosen on validation. We repeated this with five different calibration folds. The table shows the median. Costs are in USD, for analysts who catch 100% or 90% of the frauds they review.

| Candidate | Val AP | Val cost, 100% | Val cost, 90% | Test AP | Test cost, 100% | Test cost, 90% | OOT cost, 90% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.9428 | 92,654 | 252,042 | 0.9304 | 57,548 | 653,969 | 2,349,303 |
| LightGBM | 0.9447 | 154,348 | 316,178 | 0.9391 | 67,526 | 600,229 | 2,419,661 |
| **XGBoost + network (current)** | 0.9472 | 81,777 | 239,717 | 0.9396 | 36,220 | 605,578 | 2,336,596 |
| LightGBM + network | 0.9494 | 100,277 | 251,283 | 0.9445 | 41,396 | 566,041 | 2,382,883 |
| XGBoost + LightGBM | 0.9504 | 106,478 | 258,043 | 0.9442 | 74,658 | 629,916 | 1,935,574 |
| All three | 0.9510 | 90,360 | 237,395 | 0.9458 | 38,455 | 584,339 | 2,149,527 |

- **XGBoost + LightGBM is not cheaper.** Its validation AP is slightly higher (+0.0025, 95% interval 0.0000 to 0.0050), but its validation cost is higher in all five repeats with perfect analysts and in four of five at 90%. It sends about twice as many payments to review (2.1% against 1.0%).
- **The two are very alike.** Their scores on validation frauds have a rank correlation of 0.97. For XGBoost and the network it is 0.90, so the network brings a more different view. That does not show up as a higher AP: the gain from the network is in fewer reviews.
- **All three together is a tie.** It has the best validation AP (+0.0034, 0.0015 to 0.0056). On validation cost the current blend is ahead with perfect analysts (USD 81,777 against 90,360), and the three-model blend is ahead by about 1% at 90%. That difference is well inside the sampling error.
- **What test and OOT show.** They were not used to choose. All three together has a higher AP on test and a lower one on OOT. XGBoost + LightGBM costs more on test and less on OOT, where it misses 1 fraud instead of 8.

**Decision: keep the current blend.** No candidate is clearly better on validation, and any blend with LightGBM adds one more library to the API. The blend of all three is the first one to try if more validation data becomes available.

These costs come from the training-run scores with out-of-fold calibration, so they differ from the deployed values in section 3. Reproduce with `python -m src.models.blend_candidates` (about 5 minutes, needs the scores of stages 6 and 7). Results are in `reports/blend_candidates_v3.json`.

### Would a setting from the imbalance matrix do better?

[The imbalance matrix](imbalance_matrix.md) picks a different treatment than the deployed one for two models: full weights for LightGBM, and no special loss for the network. We refitted the best setting of every model on all of train and put them through the same steps as above, 25 candidates in total. The rule was fixed before the run: a candidate replaces the blend only if its median validation cost is lower at both catch rates, it meets the 5% and 1% limits, and the 95% interval of the cost difference is below zero at both rates.

The network was trained from three random seeds for each loss, to see how much of a difference is only the random start.

| Candidate | Val AP | Val cost, 100% | Val cost, 90% | Difference to current at 90%, thousand USD (95% interval) | Test AP | Test cost, 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost + network, focal loss (deployed)** | 0.9472 | 81,777 | 239,717 | | 0.9396 | 36,220 |
| same, seed 43 | 0.9463 | 96,352 | 256,905 | +12 (-49 to +50) | 0.9382 | 86,142 |
| same, seed 44 | 0.9468 | 93,813 | 251,827 | +6 (-58 to +44) | 0.9397 | 82,819 |
| XGBoost + network, plain loss, seed 42 | 0.9494 | 46,704 | 220,348 | -24 (-84 to +15) | 0.9404 | 34,212 |
| same, seed 43 | 0.9472 | 91,305 | 248,770 | +10 (-55 to +49) | 0.9416 | 64,860 |
| same, seed 44 | 0.9482 | 84,679 | 242,331 | -6 (-25 to +3) | 0.9437 | 39,422 |
| XGBoost + LightGBM, full weight | 0.9509 | 112,736 | 257,484 | +9 (-81 to +83) | 0.9429 | 89,190 |
| XGBoost + LightGBM, full weight + deployed network | 0.9512 | 93,278 | 226,648 | -41 (-108 to +7) | 0.9449 | 47,319 |
| XGBoost + LightGBM, full weight + plain network, seed 42 | 0.9531 | 58,251 | 208,394 | -33 (-121 to +40) | 0.9446 | 46,541 |
| XGBoost + random forest, moderate weight | 0.9450 | 93,393 | 254,516 | +12 (-49 to +50) | 0.9344 | 72,797 |

- **No candidate passes, so the deployed blend stays.** Two are cheaper at both catch rates, but every interval includes zero.
- **The two cheaper ones share one lucky network.** With the same settings and another seed, the cost goes from USD 46,704 to 84,679 and 91,305. The seed alone moves the cost by more than the gain we would claim. A few large frauds decide it.
- **Plain loss is worth another look at the next retraining.** Alone, it has a slightly higher validation AP than focal loss in all three seeds (0.908 to 0.922 against 0.902 to 0.907). It does not yet lower the cost of the blend reliably.
- **Better baselines do not change the choice.** With their best treatment, logistic regression reaches a test AP of 0.728, the random forest 0.887 and the tree 0.426 before calibration. The cheapest of the three on validation is the forest, at USD 270,564.

Test was not used to choose. Reproduce with `python -m src.models.matrix_refits` and `python -m src.models.matrix_candidates` (about 60 and 12 minutes). Results are in `reports/matrix_candidates_v3.json`.

## 3. Choice by business cost

Cost is the amount plus USD 25 for each missed fraud, USD 4 per review and USD 15 per wrongly blocked customer. This table assumes that analysts catch every fraud they review, for every model. The end of this section drops that assumption and lowers the block threshold of the deployed blend.

| Model | Review / block threshold | Val cost | Test cost | OOT cost | Missed frauds val / test / OOT | Review rate val / test / OOT | Limits met val / OOT |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Logistic Regression | 0.000638 / 0.7000 | 330,345 | 2,471,064 | 6,733,957 | 4 / 7 / 40 | 4.61% / 4.10% / 3.74% | Yes / Yes |
| Decision Tree (depth 4) | 0.005000 / 0.0200 | 5,974,862 | 6,588,996 | 35,420,975 | 84 / 99 / 524 | 3.81% / 3.89% / 4.37% | Yes / Yes |
| Random Forest | 0.000562 / 0.7000 | 242,416 | 342,684 | 1,921,958 | 5 / 3 / 26 | 1.50% / 1.39% / 1.67% | Yes / Yes |
| XGBoost | 0.000273 / 0.7000 | 72,372 | 57,688 | 174,932 | 1 / 0 / 3 | 1.56% / 1.43% / 2.08% | Yes / Yes |
| LightGBM | 0.000114 / 0.7000 | 119,036 | 69,363 | 297,679 | 3 / 0 / 3 | 1.92% / 1.72% / 2.82% | Yes / Yes |
| TabularResNet | 0.000089 / 0.7000 | 526,742 | 351,174 | 1,005,562 | 7 / 4 / 17 | 3.64% / 2.80% / 2.03% | Yes / Yes |
| **Blend (80% XGBoost + 20% TabularResNet)** | 0.000245 / 0.7000 | 62,910 | 41,756 | 313,416 | 2 / 0 / 5 | 1.16% / 1.04% / 1.35% | Yes / Yes |

The blend is cheapest on validation, which is the only split used to choose, and also on test. Its lead over XGBoost is small: with out-of-fold calibration the two cost USD 91,877 and USD 92,876 on validation. On OOT, XGBoost alone is cheaper, because it misses 3 frauds instead of 5 and one large fraud can decide the total. We do not switch after seeing that, because it would turn OOT into a second validation set.

![Business cost by model, training run](../reports/figures/m5_03_business_cost_and_thresholds.png)

### Where the cost assumptions come from

The brief asks for a cost-based evaluation but gives no amounts. The three costs and two limits below are **team assumptions**. The sources show whether each one is plausible. None of them measures our own simulated business. Sources were checked in December 2026.

| Assumption | Value | What we found | Verdict |
| --- | ---: | --- | --- |
| Chargeback fee | USD 25 | Stripe charges [USD 15 to receive a dispute in the US and USD 15 more to counter it](https://support.stripe.com/questions/june-2025-pricing-updates-for-disputes). Chargebacks911, a vendor, gives a usual range of [USD 20 to 100](https://chargebacks911.com/chargeback-management/chargeback-fees/how-much-is-a-chargeback-fee/). | Supported |
| Cost per review | USD 4 | Signifyd, a vendor, reports [USD 3.47 per review](https://www.signifyd.com/blog/manual-fraud-review/). As a cross-check, the US median wage for fraud analysts is [USD 38.99 per hour](https://www.onetonline.org/link/localwages/13-2099.04), or USD 3.90 per case at our 10 cases per hour. | Supported |
| Cost per wrongly blocked customer | USD 15 | We found no reliable cost per case. A ClearSale survey says [33% of US consumers would not return](https://www.digitalcommerce360.com/2020/07/16/33-of-us-consumers-drop-retailers-after-a-false-decline-heres-how-to-prevent-those-losses/amp/) after a false decline, so the true value depends on margin and customer lifetime value. | **Assumption only**, tested up to USD 500 |
| Review limit | 5% of payments | Merchants in the [2026 Visa and MRC survey](https://www.visaacceptance.com/content/dam/documents/campaign/fraud-report/2026_Global_eCommerce_PaymentsandFraudReport.pdf) screen 21% of orders by hand (p. 31). | Team limit, stricter than the survey |
| False-block limit | 1% of legitimate payments | In the same survey about 65% of merchants estimate their false positive rate at 2% to 10% (p. 29). Definitions vary by merchant. | Team limit, stricter than the survey |

Counting the full amount as the loss of a missed fraud follows published work on transfer fraud, which also charges a [fixed cost per investigated payment](https://ar5iv.labs.arxiv.org/html/2005.02488).

### Ablation: which cost assumption matters

Each row removes one part of the cost, chooses the thresholds again on validation without it, and then prices the result at the full cost. A higher cost than the first row means the removed part was doing useful work.

| Removed | Review / block threshold | Test reviews | Test false blocks | Missed test / OOT | Test cost | OOT cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Nothing** | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 313,416 |
| Chargeback fee | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 313,416 |
| Review cost | 0.0017% / 95.00% | 4.01% | 3 | 0 / 0 | 160,713 | 94,170 |
| False-block cost | 0.0245% / 0.06% | 0.20% | 8,230 | 0 / 5 | 131,514 | 377,715 |
| 5% review limit | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 313,416 |
| 1% false-block limit | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 313,416 |
| Transaction amount (every fraud costs the same) | 0.0123% / 70.00% | 1.95% | 16 | 0 / 0 | 78,472 | 60,116 |

- **The review cost and the false-block cost shape the policy.** Without the first, reviews rise to 4.0% of payments and test cost to almost four times as much. Without the second, 8,230 legitimate payments are blocked on test instead of 16.
- **The chargeback fee and the two limits change nothing.** The limits are a safety net that this model does not reach.
- **The transaction amount helps on test only.** Treating every fraud alike costs 88% more on test, but less on OOT, where it misses no fraud instead of 5. So does removing the review cost. Both review more payments, and the few large frauds they catch on OOT pay for it.

![Ablation of the cost assumptions](../reports/figures/m5_07_cost_ablation.png)

### What happens if the assumptions change

One assumption changes at a time, and the value we use is in bold. "Retuned" means the thresholds are chosen again on validation for that value. "Kept" means the thresholds of the table above stay, with the block at 70%. Costs are in USD and, except in the last five rows, assume analysts catch every fraud they review. The kept thresholds break the review limit when it is 1% or less, and the false-block limit when it is 0.001%, so those "kept" costs are for comparison only. "Missed" counts frauds that were approved. Frauds that reach an analyst and slip through are in the cost, not in that column.

| Assumption | Value | Retuned review / block threshold | Test reviews | Test false blocks | Missed test / OOT | Test cost, retuned | Test cost, kept | OOT cost, retuned | OOT cost, kept |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chargeback fee | USD 0 | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,291 | 313,291 |
| Chargeback fee | USD 15 | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,366 | 313,366 |
| Chargeback fee | **USD 25** | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| Chargeback fee | USD 50 | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,541 | 313,541 |
| Chargeback fee | USD 100 | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,791 | 313,791 |
| Cost per review | USD 1 | 0.0123% / 85.00% | 1.96% | 8 | 0 / 0 | 19,738 | 10,619 | 15,317 | 290,049 |
| Cost per review | USD 2 | 0.0216% / 85.00% | 1.20% | 8 | 0 / 4 | 24,202 | 20,998 | 164,229 | 297,838 |
| Cost per review | **USD 4** | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| Cost per review | USD 8 | 0.0624% / 35.00% | 0.75% | 45 | 0 / 11 | 60,659 | 83,272 | 636,690 | 344,572 |
| Cost per review | USD 16 | 0.0624% / 0.06% | 0.00% | 7,443 | 0 / 11 | 111,645 | 166,304 | 666,794 | 406,884 |
| Cost per wrongly blocked customer | USD 5 | 0.0245% / 20.00% | 1.02% | 85 | 0 / 5 | 41,373 | 41,596 | 311,912 | 313,296 |
| Cost per wrongly blocked customer | **USD 15** | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| Cost per wrongly blocked customer | USD 50 | 0.0245% / 85.00% | 1.04% | 8 | 0 / 5 | 42,156 | 42,316 | 314,538 | 313,836 |
| Cost per wrongly blocked customer | USD 150 | 0.0245% / 95.00% | 1.05% | 3 | 0 / 5 | 42,354 | 43,916 | 315,544 | 315,036 |
| Cost per wrongly blocked customer | USD 500 | 0.0245% / 95.00% | 1.05% | 3 | 0 / 5 | 43,404 | 49,516 | 316,244 | 319,236 |
| Review limit | 0.5% | 0.0624% / 0.17% | 0.39% | 3,547 | 0 / 11 | 68,813 | 41,756 | 637,768 | 313,416 |
| Review limit | 1.0% | 0.0624% / 70.00% | 0.76% | 16 | 0 / 11 | 30,544 | 41,756 | 615,408 | 313,416 |
| Review limit | 2.5% | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| Review limit | **5.0%** | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| Review limit | 10.0% | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| False-block limit | 0.001% | 0.0245% / 85.00% | 1.04% | 8 | 0 / 5 | 41,876 | 41,756 | 314,433 | 313,416 |
| False-block limit | 0.010% | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| False-block limit | 0.100% | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| False-block limit | **1.000%** | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| False-block limit | 2.000% | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| Payment amounts multiplied by | 0.0001 | 9.0408% / 70.00% | 0.03% | 16 | 52 / 298 | 3,505 | 41,756 | 15,206 | 31,489 |
| Payment amounts multiplied by | 0.001 | 2.0000% / 70.00% | 0.06% | 16 | 33 / 152 | 9,191 | 41,756 | 27,252 | 31,743 |
| Payment amounts multiplied by | 0.01 | 0.5430% / 70.00% | 0.16% | 16 | 13 / 66 | 27,751 | 41,756 | 77,732 | 34,281 |
| Payment amounts multiplied by | 0.1 | 0.0802% / 70.00% | 0.53% | 16 | 1 / 19 | 26,504 | 41,756 | 138,706 | 59,657 |
| Payment amounts multiplied by | **1** | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |
| Frauds analysts catch in review | 70% | 0.0245% / 0.08% | 0.51% | 5,150 | 0 / 5 | 112,979 | 11,903,175 | 627,242 | 49,887,732 |
| Frauds analysts catch in review | 80% | 0.0245% / 0.08% | 0.51% | 5,150 | 0 / 5 | 107,866 | 7,949,369 | 534,595 | 33,362,960 |
| Frauds analysts catch in review | 90% | 0.0245% / 0.17% | 0.67% | 3,547 | 0 / 5 | 133,421 | 3,995,562 | 526,380 | 16,838,188 |
| Frauds analysts catch in review | 95% | 0.0245% / 0.54% | 0.88% | 1,454 | 0 / 5 | 161,496 | 2,018,659 | 652,836 | 8,575,802 |
| Frauds analysts catch in review | **100%** | 0.0245% / 70.00% | 1.04% | 16 | 0 / 5 | 41,756 | 41,756 | 313,416 | 313,416 |

- **The chargeback fee does not matter here.** From USD 0 to 100 the thresholds do not move, because the median fraud on test is about USD 489,000.
- **The cost of a wrong block matters little.** From USD 5 to 500, the block threshold rises from 20% to 95% and the retuned test cost changes by about 5%. This holds only while analysts are perfect. See the next table.
- **Analyst accuracy matters most of all.** Analysts who miss 5% of frauds raise the cost of the 70% block threshold from USD 41,756 to about USD 2.0 million on test. Missing 10% raises it to USD 4.0 million. It sends 149 of 676 test frauds to review instead of blocking them, and each one an analyst misses costs hundreds of thousands of dollars.
- **The cost per review matters most of the three fees.** At USD 8, the kept thresholds cost USD 83,272 on test. Retuning saves money on test but costs more on OOT, where it misses 11 frauds instead of 5. At USD 16, retuning drops reviews and blocks 7,443 legitimate payments on test, which we would not accept in practice.
- **The two limits have slack.** The policy reviews about 1% of payments and wrongly blocks 0.0016%. A review limit of 2.5% or more, or a false-block limit of 0.01% or more, gives the same policy. A review limit of 1% or less forces a higher review threshold and more missed frauds on OOT.
- **The size of payments matters more than any fee.** PaySim payments are very large: the median legitimate payment on test is about USD 78,000. Multiplied by 0.001, that becomes USD 78, closer to a shop order. The review threshold should then be 2% instead of 0.0245%, and test cost falls from USD 41,756 to USD 9,191. **A real shop must choose the thresholds again with its own amounts.** Retuning is not always the safer choice: at 0.01 and 0.1 it is cheaper on test but dearer on OOT, because a higher review threshold misses more of the later frauds. The model itself was not retrained for this test.

**Analyst accuracy and the cost of a wrong block together.** These two pull the block threshold in opposite directions. Test period, in USD:

| Analysts catch | Cost per wrong block | Retuned block threshold | False blocks | Cost, retuned | Cost, kept |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 95% | 15 | 0.54% | 1,454 | 161,496 | 2,018,659 |
| 95% | 50 | 2.00% | 521 | 347,205 | 2,019,219 |
| 95% | 150 | 2.00% | 521 | 399,305 | 2,020,819 |
| 95% | 500 | 9.04% | 174 | 600,101 | 2,026,419 |
| 90% | 15 | 0.17% | 3,547 | 133,421 | 3,995,562 |
| 90% | 50 | 0.54% | 1,454 | 316,851 | 3,996,122 |
| 90% | 150 | 2.00% | 521 | 681,427 | 3,997,722 |
| 90% | 500 | 2.00% | 521 | 863,777 | 4,003,322 |
| 80% | 15 | 0.08% | 5,150 | 107,866 | 7,949,369 |
| 80% | 50 | 0.54% | 1,454 | 525,782 | 7,949,929 |
| 80% | 150 | 0.54% | 1,454 | 671,182 | 7,951,529 |
| 80% | 500 | 2.00% | 521 | 1,428,023 | 7,957,129 |

- **A block threshold of 70% is right only if analysts are almost perfect.** In every row above, a threshold of 10% or less is cheaper.
- **The best value depends on the USD 15 that has no source.** At a 90% catch rate it moves from 0.17% to 2% as that cost goes from USD 15 to 500. A pilot should measure both numbers.

More combinations are in `reports/cost_sensitivity_serving_v3.json`. This table is in `reports/cost_one_way_v3.json`. Reproduce both with `python -m src.models.run_serving_evidence`.

### Decision: block from 2% instead of 70%

Neither analyst accuracy nor the cost of a wrong block is known, so we did not pick one value for each. `choose_block_threshold` prices every candidate on **validation** under 16 combinations: analysts catch 80%, 90%, 95% or 100%, and a wrong block costs USD 15, 50, 150 or 500. It keeps the threshold whose worst extra cost against the best choice is smallest. This is called minimax regret. The answer is **2%**, with a worst regret of USD 0.30 million. For 70% it is USD 5.25 million. The next best are 1% (0.40 million) and 5% (0.42 million). Test and OOT were not used in this step, but we had already seen their results in the tables above, so this is less strict than a choice made blind.

Cost in USD, block at 70% → block at 2%, with the same review threshold:

| Analysts catch | Cost per wrong block | Validation | Test | OOT |
| ---: | ---: | ---: | ---: | ---: |
| 100% | 15 | 62,910 → 68,968 | 41,756 → 46,847 | 313,416 → 315,778 |
| 95% | 15 | 1,396,382 → 135,617 | 2,018,659 → 328,970 | 8,575,802 → 1,249,039 |
| 90% | 15 | 2,729,853 → 202,265 | 3,995,562 → 611,092 | 16,838,188 → 2,182,301 |
| 90% | 150 | 2,731,338 → 282,860 | 3,997,722 → 681,427 | 16,839,808 → 2,244,131 |
| 90% | 500 | 2,735,188 → 491,810 | 4,003,322 → 863,777 | 16,844,008 → 2,404,431 |
| 80% | 150 | 5,398,280 → 416,157 | 7,951,529 → 1,245,673 | 33,364,580 → 4,110,653 |

| Test period | Block at 70% | Block at 2% |
| --- | ---: | ---: |
| Frauds blocked automatically | 527 of 676 (78.0%) | 643 of 676 (95.1%) |
| Frauds sent to an analyst | 149 | 33 |
| Legitimate payments blocked | 16 (0.0016%) | 521 (0.0521%) |
| Precision of a block | 97.1% | 55.2% |
| Payments reviewed | 1.04% | 0.97% |

**Cost of every threshold.** Average over the 16 combinations, in USD. The first five cost columns are validation, where the choice was made.

| Block from | Fraud that gets through | Wrong blocks | Reviews | Total | Worst regret | Test, total | OOT, total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1% | 24,553 | 923,780 | 25,016 | 973,349 | 2,562,476 | 866,263 | 968,823 |
| 0.25% | 63,766 | 435,792 | 35,964 | 535,523 | 1,208,424 | 584,999 | 1,080,356 |
| 0.5% | 63,766 | 340,876 | 38,088 | 442,731 | 945,048 | 522,866 | 1,071,742 |
| 1% | 133,288 | 145,502 | 42,492 | 321,283 | 402,952 | 583,396 | 1,830,564 |
| **2%, deployed** | 133,288 | 106,714 | 43,360 | 283,362 | 295,320 | 625,876 | 2,023,983 |
| 3% | 133,288 | 104,926 | 43,400 | 281,614 | 290,360 | 624,478 | 2,023,633 |
| 5% | 233,066 | 80,080 | 43,976 | 357,122 | 424,761 | 690,836 | 2,374,824 |
| 10% | 451,234 | 31,818 | 45,120 | 528,171 | 920,523 | 974,068 | 5,091,644 |
| 20% | 823,168 | 15,194 | 45,552 | 883,914 | 1,769,696 | 1,324,037 | 6,998,442 |
| 31% | 1,178,403 | 7,865 | 45,756 | 1,232,024 | 2,581,251 | 1,630,556 | 8,639,119 |
| 50% | 1,553,986 | 4,648 | 45,912 | 1,604,546 | 3,439,613 | 2,171,911 | 11,353,946 |
| 70% | 2,350,228 | 1,966 | 46,092 | 2,398,286 | 5,259,549 | 3,503,957 | 14,774,557 |

- **2% sits at the bottom of the cost curve on validation.** Below it, wrong blocks cost more. Above it, fraud that analysts miss costs more. 3% was not among the candidates of the rule. It is 1,748 USD cheaper on average, which is less than 1%, so we treat the two as equal and keep 2%.
- **It is not the cheapest on later data.** Test and OOT would have preferred a lower threshold, about 0.5% and 0.1%. We did not move it after seeing that. Section 11 tests a threshold that follows new labels.
- **The price is customer friction.** 505 more legitimate payments are blocked on test, and almost half of all blocks are wrong. This is still far below the 1% limit. A blocked customer needs a quick way to appeal.
- **If analysts really were perfect, 70% would be cheaper**, by about USD 5,000 on test.
- **To go back,** set `tau_block` to 0.7 in `artifacts/champion.json` and run stages 11 to 15 again.

### Confusion matrix of the deployed model on test

| Counted as positive | TP | FP | FN | TN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reviewed or blocked | 676 | 10,246 | 0 | 990,464 | 6.19% | 100.00% | 98.9761% | 0.1166 |
| Blocked only | 643 | 521 | 33 | 1,000,189 | 55.24% | 95.12% | 99.9479% | 0.6989 |

![Confusion matrices](../reports/figures/m5_08_serving_confusion.png)

Zero missed frauds on test is not a promise. The same thresholds miss 2 of 626 frauds on validation and 5 of 3,736 on OOT.

## 4. Gain by share of payments checked

Share of test frauds, and of fraud money, found when payments are checked from the highest score down (`reports/decision_evidence_v3.json`):

| Payments checked | Frauds found | Fraud money found | Lift over random |
| ---: | ---: | ---: | ---: |
| 0.5% | 99.56% | 99.97% | 199.1x |
| 1.0% | 100.00% | 100.00% | 100.0x |
| 2.0% | 100.00% | 100.00% | 50.0x |
| 5.0% | 100.00% | 100.00% | 20.0x |

![Gain chart by model](../reports/figures/m5_06_gain_chart.png)

## 5. What each part of the blend looks at

| Rank | XGBoost: TreeSHAP, mean absolute value (log-odds) | Network: integrated gradients, mean absolute value (probability) |
| :---: | --- | --- |
| 1 | `oldbalanceOrg` (2.207) | `oldbalanceOrg` (0.444) |
| 2 | `is_high_risk_type` (1.277) | `amount` (0.206) |
| 3 | `amount` (1.212) | `type` (0.205) |
| 4 | `type` (1.136) | `channel` (0.188) |
| 5 | `time_since_last_tx_hours` (0.893) | `is_high_risk_type` (0.084) |
| 6 | `device_age_hours` (0.882) | `velocity_burst_score` (0.059) |
| 7 | `oldbalanceDest` (0.583) | `billing_country` (0.056) |
| 8 | `tx_hour_of_day` (0.569) | `shipping_country` (0.054) |
| 9 | `cust_hist_tx_count` (0.492) | `failed_payment_attempts_24h` (0.051) |
| 10 | `velocity_burst_score` (0.354) | `browser_family` (0.050) |

Both parts start with the sender balance, the amount and the payment type. XGBoost also uses time since the last payment and device age. Section 8 explains the blended score itself.

![SHAP and integrated gradients](../reports/figures/m5_04_explainability_shap_vs_ig.png)

## 6. Out-of-time results

Legitimate traffic falls on OOT while fraud does not, so the fraud rate rises from 0.0675% to 0.6491%.

- Raw AP rises to 0.983. This is **not** an improvement. AP rises with the fraud rate.
- Restated at the validation fraud rate, AP is 0.952 on validation, 0.937 on test and **0.928** on OOT. The ranking gets slightly worse over time.
- The review rate is 1.35% and the false-block rate 0.0021%, both within the limits.

The [monitoring report](monitoring_report.md) follows these numbers window by window and says when to retrain.

![Errors by amount and review rate](../reports/figures/m5_05_error_analysis_and_oot_shift.png)

## 7. Which feature groups matter

LightGBM is trained on each feature group with the same settings. Each number is the mean and standard deviation over five training draws. A draw holds all training frauds and 20 random legitimate payments per fraud. Validation and test keep every row (`reports/ablation_v3.json`).

| Feature group | Features | Val AP | Test AP | Frauds in top 5% | Fraud money in top 1% | Test cost, USD million |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. PaySim columns only | 16 | 0.8465 ± 0.0089 | 0.8400 ± 0.0044 | 100.0% | 99.9% | 0.41 ± 0.31 |
| B. Synthetic columns only | 33 | 0.3181 ± 0.0143 | 0.4594 ± 0.0027 | 84.9% | 94.9% | 24.73 ± 1.02 |
| C. All columns | 49 | 0.9280 ± 0.0073 | 0.9092 ± 0.0073 | 100.0% | 100.0% | 0.13 ± 0.02 |
| D. All columns without balances | 45 | 0.5580 ± 0.0677 | 0.7357 ± 0.0219 | 98.3% | 99.0% | 4.24 ± 1.23 |
| E. PaySim columns without balances | 12 | 0.1642 ± 0.0381 | 0.3573 ± 0.0438 | 85.8% | 96.6% | 17.32 ± 0.42 |

- **PaySim columns carry most of the signal.** They reach 0.840 on their own.
- **Synthetic history now helps.** It raises AP from 0.840 to 0.909. With the previous data version it lowered AP, because each row had its own random context and no customer had a real history.
- **It matters most when balances are missing.** Without balances, it raises AP from 0.357 to 0.736. A payment gateway often cannot see the sender's bank balance, so this is the more realistic case.
- **Read this gain with care.** We designed the attack patterns ourselves. Parameters were set from published sources or stated as assumptions before training, and were not tuned to a score. The [design document](synthetic_data_design.md) shows how the signal changes when the attacks are made weaker or stronger.

These runs use a small training sample, so their AP is below the full LightGBM in section 2. Compare the rows with each other.

![TreeSHAP for group D on the test split](../reports/figures/m5_06_ablation_shap_no_balance.png)

## 8. SHAP for the deployed blend

Section 5 explains XGBoost and the network separately. An analyst needs the reasons behind the final score, so `src/models/blend_shap.py` estimates Shapley values for the blend. The API and the analyst console use the same code.

- **Signal groups.** The 49 features form 15 groups. Columns that describe one signal move together, for example the time-of-day columns.
- **Reference.** Contributions compare a payment with 32 random legitimate validation payments (`artifacts/shap_reference.npz`).
- **Scale.** Values are log-odds of the blend before its final calibrator. They add up to the score, with a largest gap of 2e-14.
- **Error.** Values are sampled, so individual cases carry error bars. Small bars that cross zero should not be read as reasons.

Mean absolute contribution on test, log-odds, for the eight largest groups (`reports/blend_shap_v3.json`):

| Signal group | Fraud (n = 400) | Legitimate sent to review (n = 400) | Legitimate, random (n = 400) |
| --- | ---: | ---: | ---: |
| Amount | 5.16 | 0.97 | 0.19 |
| Transaction type | 5.12 | 2.41 | 0.70 |
| Sender balance | 3.01 | 0.82 | 0.44 |
| Device history | 2.27 | 0.82 | 0.23 |
| Time of day | 1.71 | 0.27 | 0.09 |
| Transaction pace | 1.51 | 1.32 | 0.24 |
| Customer history | 1.33 | 0.41 | 0.14 |
| Recipient profile | 1.26 | 0.67 | 0.48 |

Amount, payment type and sender balance account for **58%** of the total on fraud and **48%** on legitimate payments sent to review. Device, pace and customer history make up most of the rest, so analysts now see reasons that they can check with the customer. Contributions describe the model score. They do not show what causes fraud.

![Blend SHAP by signal group](../reports/figures/m5_10_blend_shap_global.png)
![Blend SHAP for three test cases](../reports/figures/m5_11_blend_shap_cases.png)

Reproduce with `python -m src.models.explain_blend`.

## 9. Cost-sensitive learning by transaction amount

The deployed XGBoost gives every payment the same weight, although missing a USD 1,000,000 fraud costs far more than missing a USD 100 one. `src/models/cost_sensitive.py` tests the amount at two points: as a **training weight**, and in the **decision**, by choosing the cheapest expected action for each payment. All variants share the same rows, settings and seed. The log, square-root and linear variants keep the average fraud weight at 1. Weighting, calibration and policy were chosen on validation only.

Total cost in USD with tuned thresholds, assuming analysts catch every reviewed fraud (`reports/cost_sensitive_v3.json`):

| Model | Test AP | Val cost | Test cost | OOT cost | Missed frauds test / OOT |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost, no weights (deployed setting) | 0.9432 | 92,876 | 81,804 | 64,734 | 0 / 0 |
| XGBoost, every fraud x5 | 0.9446 | 66,793 | 49,160 | 78,960 | 0 / 2 |
| XGBoost, log(amount), **chosen on validation** | 0.9449 | 84,899 | 30,605 | 485,334 | 0 / 12 |
| XGBoost, sqrt(amount) | 0.9377 | 85,083 | 76,205 | 478,469 | 2 / 18 |
| XGBoost, amount | 0.9321 | 130,356 | 96,860 | 542,266 | 4 / 36 |
| XGBoost, full cost ratio (loss / USD 4) | 0.9218 | 96,248 | 252,652 | 1,498,693 | 1 / 13 |
| **Deployed blend** (block at 70%) | 0.9396 | 62,910 | 41,756 | 313,416 | 0 / 5 |
| Blend rebuilt with the unweighted XGBoost | 0.9396 | 90,138 | 84,848 | 66,076 | 0 / 0 |
| Blend rebuilt with the log(amount) XGBoost | 0.9414 | 91,888 | 36,782 | 487,017 | 0 / 9 |

Cost change against the current approach, with a paired 95% bootstrap interval in USD. Negative means cheaper. The 90% rows retune both policies for analysts who catch 90% of reviewed fraud, as in the capacity analysis.

| Cost-sensitive step | Analyst catch rate | Test | OOT |
| --- | --- | ---: | ---: |
| training, XGBoost alone | 100% | -51k (-52k to -50k) | +421k (+93k to +835k) |
| training, XGBoost alone | 90% | -143k (-325k to -43k) | +100k (-225k to +473k) |
| training, inside the blend | 100% | -48k (-49k to -47k) | +421k (+113k to +812k) |
| training, inside the blend | 90% | -4k (-5k to -3k) | +11k (-156k to +158k) |
| decision rule, deployed blend | 100% | +31k (+23k to +42k) | +356k (+134k to +621k) |
| decision rule, deployed blend | 90% | +65k (+20k to +107k) | +212k (-123k to +514k) |

![Cost change of each cost-sensitive step](../reports/figures/m5_12_cost_sensitive_differences.png)

This comparison uses the 70% block threshold for the 100% rows, and thresholds tuned for each model in the 90% rows.

**Decision: keep the deployed model.** Weighting by log(amount) was chosen on validation. It lowers cost on test but raises it by about USD 420,000 on OOT, where it misses 9 to 12 frauds. The expected-cost rule costs more on both periods. Neither change is reliable enough to deploy.

**Why validation misled.** Each policy misses only a few frauds on validation or test, and one fraud can be worth more than USD 1 million. The lowest validation cost therefore depends on a few cases. The intervals cover which payments occur, not the randomness of training, because each variant was trained once with one seed.

**How to read the table.** AP for XGBoost is measured before calibration, so it is higher than in section 2. The validation cost of the deployed blend uses its final calibrator, while the other rows use out-of-fold calibration. Compare the deployed blend with the others on test and OOT only.

Reproduce with `python -m src.models.cost_sensitive`. Training takes about 40 minutes on 4 CPU cores and caches scores in `data/cost_sensitive/`.

## 10. Threshold optimisation, measured on the data

Section 3 chose the 2% block threshold with assumed costs and assumed analyst accuracy. This section checks the choice with labels and amounts only.

**Method.** Lowering the threshold blocks more fraud automatically and wrongly blocks more customers. Both can be counted. All the assumptions combine into one number, the exchange rate R = cost of a wrong block / share of reviewed fraud that analysts miss. Example: USD 15 and 10% give R = 150. We do two things with it.

1. **Break-even.** We compute the R at which two thresholds are equally good, so nobody has to guess it.
2. **Robust choice.** On validation, we take the threshold whose loss is never far from the best one for any R from 100 to 10,000. This rule gives 3%, and 2% is practically the same (2.26 times the best loss in the worst case, against 2.26). The threshold with the highest F1 has 21 times, 50% has 28 and 70% has 43.

**Result on test and the later period**, 17 days, 1,576,976 payments, 4,412 frauds worth USD 6.93 billion:

| Block threshold | Fraud not blocked automatically, million USD | Frauds not blocked automatically | Customers wrongly blocked | Worst loss against the best threshold |
| --- | ---: | ---: | ---: | ---: |
| 70%, old threshold | 205.0 | 937 | 28 (0.002%) | 100x |
| 50%, common default | 150.7 | 747 | 68 (0.004%) | 73x |
| 31%, highest F1 on validation | 113.4 | 596 | 104 (0.007%) | 55x |
| **2%, deployed** | 24.6 | 185 | 979 (0.062%) | 12x |
| Chosen again each day, see section 11 | 11.2 | 88 | 1,785 (0.114%) | 6x |

Fraud that is not blocked automatically is not lost. Nearly all of it goes to an analyst, and the system then depends on that person.

| 2% compared with | More frauds blocked | Million USD | More wrong blocks | Break-even, USD of fraud per wrong block (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| 70% | 752 | 180 | 951 | 189,757 (165,336 to 219,072) |
| 50% | 562 | 126 | 911 | 138,394 (117,532 to 161,881) |
| 31%, highest F1 | 411 | 89 | 875 | 101,488 (83,908 to 120,707) |

- **The gain is large.** Against 70%, fraud that depends on analysts falls by 88%. For every 100 more customers wrongly blocked, 79 more frauds are stopped.
- **It holds every day.** A lower threshold always stops at least as much fraud, so the test is the exchange rate. On the weakest of the 17 days, each extra wrong block still stops USD 56,577 of fraud.
- **When 70% would be better.** If analysts catch 90% of fraud, a wrong block must cost more than USD 18,976. At 99% it is USD 1,898, and at 99.9% USD 190.

![Threshold optimisation](../reports/figures/m5_13_threshold_exchange.png)

**What did not help.** We also tried two other ideas on development days only. Training XGBoost again each day on newer data gave almost the same ranking on three days (AP 0.928, 0.955 and 0.927, against 0.928, 0.956 and 0.923). Using the amount together with the score to decide who to block did not stop more fraud at the same number of wrong blocks. The ranking is already good, so the gain is in the threshold.

**Limits.**
- The rule was fixed on validation before this comparison ran. However, we had already seen on test that a lower threshold costs less, so test is not fully independent evidence. The split by day is new.
- PaySim amounts are very large (USD 1.6 million per fraud on average). Break-even values shrink with the amounts. With amounts 1,000 times smaller and 90% analyst accuracy, the break-even cost of a wrong block is about USD 19, close to our assumed USD 15. A real shop must choose the threshold again on its own data.
- The amounts and labels are simulated, so this is evidence on the project data, not on a real company.

Reproduce with `python -m src.models.threshold_exchange`. Results are in `reports/threshold_exchange_v3.json`.

## 11. Extension: an adaptive threshold

The fixed threshold was chosen once. Fraud and traffic change, so the same rule can also run every day and choose the threshold for the next one. No new model and no new cost assumption is needed.

**How it works.** At the start of each day, take all payments whose label is known, apply the robust rule of section 10, and use that threshold for the day. We replayed this over the 17 days after validation. A test checks that no label is used before it would be known.

| Threshold, labels known after 24 hours | Fraud not blocked automatically, million USD | Frauds not blocked automatically | Customers wrongly blocked |
| --- | ---: | ---: | ---: |
| Fixed, 2% | 24.6 | 185 | 979 (0.062%) |
| **Chosen again each day** | 11.2 | 88 | 1,785 (0.114%) |

- **It adapts.** The threshold stays at 3% for the first three days, then moves to 0.5% and to 0.2%, as fraud becomes a larger share of payments.
- **It stops more fraud.** Another USD 13.4 million and 97 frauds are blocked, for 806 more legitimate payments. That is USD 16,632 of fraud per extra wrong block (95% interval 12,107 to 21,561).
- **It needs fast labels.** The longer labels take, the more legitimate payments it blocks:

| Labels known after | Fraud not blocked, million USD | Wrong blocks | Extra fraud stopped per extra wrong block against fixed 2%, USD |
| --- | ---: | ---: | ---: |
| 24 h | 11.2 | 1,785 | 16,632 |
| 72 h | 13.3 | 3,340 | 4,784 |
| 168 h | 7.5 | 6,615 | 3,027 |

**Decision: the deployed threshold stays fixed at 2%.** Card disputes can take weeks, and in real use the label of a blocked payment must first be confirmed with the customer. The adaptive version is ready to test once confirmed labels arrive within about a day.

The same command as in section 10 reproduces these results.
