# Class imbalance: every strategy on every model

Stage 5 compared the strategies on LightGBM only. This experiment fills the whole matrix: 6 models, 6 settings, 34 of 36 cells. It does not change the deployed model.

**Result:** the best treatment depends on the model. XGBoost, LightGBM and the network do not need any. The single tree and the random forest do. The deployed choice, XGBoost without weights, is the best XGBoost cell.

## Test average precision

Bold marks the setting with the best AP on the tuning window, which is the one we would pick. Test was not used to choose.

| Model | No handling | Weight 34.5 | Full weight | Undersampling 1:20 | Undersampling + SMOTE | Focal loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | **0.727** | 0.703 | 0.628 | 0.684 | 0.652 | 0.720 |
| Decision Tree (depth 4) | 0.027 | 0.398 | 0.027 | **0.437** | 0.371 | n/a |
| Random Forest | 0.697 | **0.884** | 0.811 | 0.842 | 0.860 | n/a |
| XGBoost | **0.937** | 0.926 | 0.920 | 0.922 | 0.917 | 0.920 |
| LightGBM | 0.941 | 0.940 | **0.940** | 0.918 | 0.918 | 0.935 |
| TabularResNet | **0.908** | 0.869 | 0.846 | 0.774 | 0.810 | 0.904 |

## Validation average precision

| Model | No handling | Weight 34.5 | Full weight | Undersampling 1:20 | Undersampling + SMOTE | Focal loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | **0.698** | 0.668 | 0.571 | 0.654 | 0.616 | 0.692 |
| Decision Tree (depth 4) | 0.004 | 0.319 | 0.020 | **0.385** | 0.309 | n/a |
| Random Forest | 0.523 | **0.895** | 0.824 | 0.849 | 0.869 | n/a |
| XGBoost | **0.945** | 0.938 | 0.931 | 0.939 | 0.935 | 0.930 |
| LightGBM | 0.950 | 0.949 | **0.950** | 0.932 | 0.935 | 0.938 |
| TabularResNet | **0.906** | 0.889 | 0.867 | 0.766 | 0.796 | 0.910 |

## What it shows

- **XGBoost: no handling is best.** All five alternatives lose 0.006 to 0.015 AP on validation, and every interval excludes zero.
- **LightGBM: weights make no difference.** Both weights are within 0.001 of no handling and the intervals include zero. Undersampling, SMOTE and focal loss are worse.
- **TabularResNet: focal loss and no handling tie.** Focal loss does beat weighted cross-entropy, but not plain cross-entropy.
- **Random forest and the single tree need help.** The forest goes from 0.697 to 0.884 on test with a moderate weight, the tree from 0.027 to 0.437 with undersampling. A likely reason is that they split once on raw class shares, while boosting keeps working on the remaining errors.
- **A full weight is rarely a good default.** It is clearly worse than the moderate weight for logistic regression, the tree, the forest and the network.
- **The ranking of models does not change.** The best forest (0.884) and the best logistic regression (0.727) stay below XGBoost and LightGBM (about 0.94).

## The two cells that were not run

Focal loss for the decision tree and the random forest. Splits are chosen by Gini impurity and leaves store class shares. There is no gradient or loss function to replace, so focal loss is not defined for this model. Logistic regression, XGBoost and LightGBM can use it, with our own gradient code.

## The baselines in the main comparison are weaker than they need to be

- **Logistic regression** uses a full weight there: 0.626 on test. Without weights it reaches 0.727. This only shows if the solver converges. With the `tol=1e-3` of `train_classical.py`, the unweighted model stops after 8 steps with an AP of 0.001, because the average gradient is tiny when frauds are rare. Every cell here uses `tol=1e-6`.
- **Decision tree and random forest** use a full weight there: 0.017 and 0.845 on test. A better treatment gives 0.437 and 0.884.

The saved models and the main tables in `modeling_report.md` are unchanged. The boosted models stay ahead either way.

## Does any cell improve the deployed blend?

No. We refitted the best setting of each model on all of train and tested 25 single models and blends by validation cost, the rule of the project. Two blends are cheaper than the deployed one, but the intervals include zero, and the gain disappears when the same network starts from another random seed (USD 46,704, then 91,305 and 84,679, against 81,777 for the deployed blend). So the blend of 80% XGBoost without weights and 20% network with focal loss stays. The table is in the [modeling report](modeling_report.md#would-a-setting-from-the-imbalance-matrix-do-better), the results in `reports/matrix_candidates_v3.json`.

## Method

- Every cell is fitted on hours 1 to 240 (3,190,681 payments, 2,719 frauds). Hours 241 to 280 are used for early stopping and to choose a setting. Models are not refitted on all of train, so numbers differ slightly from the deployed ones.
- Model settings are those of `train_classical.py` and `train_dl.py`, the same in each row. The tree and the forest see all rows here, not a sample of 320,000.
- Weight 34.5 is the square root of the class ratio. Full weight is the class ratio, 1,172. For the network it is 368, the ratio inside one of its epochs, because each epoch already draws 1 million legitimate payments. So "no handling" for the network still includes that sampling.
- Small resampled sets are repeated for the network, so that every setting gets about the same number of updates per epoch.
- Check: the LightGBM, XGBoost and focal network cells that existed before give the same tuning AP as the saved runs (0.9414, 0.9439, 0.9423, 0.9311, 0.9183). SMOTE cells differ by up to 0.004, probably because of number types during interpolation.
- Limits: one random seed and fixed model settings. The intervals cover the choice of payments, not the randomness of training.

## Difference from no handling

AP difference with a 95% paired bootstrap interval (300 draws).

| Model | Setting | Validation | Test |
| --- | --- | ---: | ---: |
| Logistic Regression | sqrt weight | -0.030 (-0.038 to -0.022) | -0.023 (-0.030 to -0.017) |
| Logistic Regression | full weight | -0.127 (-0.148 to -0.107) | -0.099 (-0.119 to -0.082) |
| Logistic Regression | undersampling | -0.044 (-0.054 to -0.034) | -0.043 (-0.052 to -0.034) |
| Logistic Regression | smote hybrid | -0.083 (-0.099 to -0.068) | -0.075 (-0.088 to -0.062) |
| Logistic Regression | focal loss | -0.007 (-0.010 to -0.003) | -0.007 (-0.009 to -0.004) |
| Decision Tree (depth 4) | sqrt weight | +0.315 (+0.279 to +0.350) | +0.371 (+0.334 to +0.410) |
| Decision Tree (depth 4) | full weight | +0.016 (+0.014 to +0.018) | +0.000 (-0.006 to +0.004) |
| Decision Tree (depth 4) | undersampling | +0.380 (+0.342 to +0.421) | +0.410 (+0.372 to +0.447) |
| Decision Tree (depth 4) | smote hybrid | +0.305 (+0.265 to +0.349) | +0.344 (+0.306 to +0.385) |
| Random Forest | sqrt weight | +0.372 (+0.335 to +0.408) | +0.187 (+0.163 to +0.207) |
| Random Forest | full weight | +0.302 (+0.265 to +0.342) | +0.114 (+0.084 to +0.137) |
| Random Forest | undersampling | +0.327 (+0.293 to +0.360) | +0.144 (+0.123 to +0.162) |
| Random Forest | smote hybrid | +0.346 (+0.312 to +0.380) | +0.163 (+0.140 to +0.183) |
| XGBoost | sqrt weight | -0.007 (-0.012 to -0.004) | -0.011 (-0.016 to -0.008) |
| XGBoost | full weight | -0.014 (-0.019 to -0.009) | -0.017 (-0.023 to -0.012) |
| XGBoost | undersampling | -0.006 (-0.010 to -0.002) | -0.015 (-0.020 to -0.011) |
| XGBoost | smote hybrid | -0.010 (-0.014 to -0.006) | -0.021 (-0.026 to -0.016) |
| XGBoost | focal loss | -0.015 (-0.023 to -0.010) | -0.018 (-0.025 to -0.011) |
| LightGBM | sqrt weight | -0.001 (-0.003 to +0.002) | -0.001 (-0.004 to +0.002) |
| LightGBM | full weight | +0.000 (-0.003 to +0.004) | -0.001 (-0.004 to +0.002) |
| LightGBM | undersampling | -0.017 (-0.023 to -0.011) | -0.023 (-0.029 to -0.018) |
| LightGBM | smote hybrid | -0.015 (-0.019 to -0.009) | -0.023 (-0.030 to -0.017) |
| LightGBM | focal loss | -0.012 (-0.017 to -0.007) | -0.006 (-0.011 to -0.002) |
| TabularResNet | sqrt weight | -0.017 (-0.027 to -0.008) | -0.039 (-0.051 to -0.028) |
| TabularResNet | full weight | -0.040 (-0.053 to -0.026) | -0.062 (-0.077 to -0.049) |
| TabularResNet | undersampling | -0.140 (-0.162 to -0.118) | -0.134 (-0.160 to -0.115) |
| TabularResNet | smote hybrid | -0.110 (-0.128 to -0.094) | -0.098 (-0.116 to -0.082) |
| TabularResNet | focal loss | +0.003 (-0.003 to +0.010) | -0.004 (-0.011 to +0.002) |

Reproduce with `python -m src.models.imbalance_matrix` after stage 4. It took 160 minutes of fitting in total with two CPU cores per model. Source: `reports/imbalance_matrix_v3.json`.
