# Step 9 results: features, ComBat, per-slice normalisation (2026-10-28 15:09)

> Notebook: [`kaggle/vaib/step9_features_combat_per_slice.ipynb`](../../../kaggle/vaib/step9_features_combat_per_slice.ipynb) (CPU).
> Hand-crafted 2D, 3D and temporal (per-slice kinetic) tumour features; ComBat harmonisation; per-slice vs volume normalisation.
>
> **Files**
> - `combat_batch_cohort/`: ComBat batch = cohort. The run summarised below: `results.csv` (every setting), `val_preds.csv`, `harmonisation_check.csv`, and the extracted features (`features_volume.csv`, `features_slice.csv`; 1275 patients, train + val only)
> - `combat_batch_protocol/`: ComBat batch = acquisition protocol. Only the extracted features were saved for this variant, with no model results

Train 1098 / val 177 patients. Caches: ispy1 = v1 uint8 builder 1, ispy2 = v1 uint8 builder 1, duke = v1 uint8 builder 1. ComBat batch = cohort, covariates HR + HER2, fitted on train only.

Rank by `cv_auc` (5-fold CV on the 1098 train patients); `val_auc` has a 95% CI of about +-0.08. `vs_lookup` = paired val AUC difference to the subtype lookup table (counts only if p < 0.05).

## Top 15 by CV AUC

| ref | set | combat | subtype | n_features | cv_auc | val_auc | val_ci_lo | val_ci_hi | val_auc_within | val_auc_duke | val_auc_ispy1 | val_auc_ispy2 | vs_lookup | vs_lookup_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| volume | 2d | True | True | 76 | 0.691 | 0.634 | 0.545 | 0.715 | 0.632 | 0.680 | 0.574 | 0.642 | -0.028 | 0.496 |
| volume | 3d | False | True | 79 | 0.689 | 0.654 | 0.561 | 0.735 | 0.662 | 0.737 | 0.607 | 0.641 | -0.008 | 0.880 |
| volume | 2d | False | True | 76 | 0.689 | 0.616 | 0.527 | 0.700 | 0.608 | 0.669 | 0.529 | 0.627 | -0.046 | 0.280 |
| slice | 2d | True | True | 76 | 0.688 | 0.628 | 0.534 | 0.709 | 0.628 | 0.680 | 0.574 | 0.630 | -0.034 | 0.404 |
| slice | 2d | False | True | 76 | 0.685 | 0.607 | 0.517 | 0.693 | 0.607 | 0.674 | 0.533 | 0.613 | -0.055 | 0.188 |
| slice | 3d | False | True | 79 | 0.683 | 0.624 | 0.527 | 0.715 | 0.623 | 0.691 | 0.545 | 0.631 | -0.038 | 0.350 |
| volume | 3d | True | True | 79 | 0.682 | 0.649 | 0.561 | 0.730 | 0.658 | 0.757 | 0.591 | 0.627 | -0.013 | 0.794 |
| slice | 3d | True | True | 79 | 0.680 | 0.612 | 0.522 | 0.699 | 0.616 | 0.706 | 0.537 | 0.606 | -0.049 | 0.232 |
| volume | 2d+temporal | False | True | 107 | 0.680 | 0.616 | 0.526 | 0.699 | 0.613 | 0.663 | 0.541 | 0.634 | -0.046 | 0.238 |
| - | cohort+subtype_LR | False | True | 3 | 0.680 | 0.654 | 0.570 | 0.735 | 0.676 | 0.717 | 0.674 | 0.638 |  |  |
| volume | 2d+temporal | True | True | 107 | 0.680 | 0.624 | 0.535 | 0.707 | 0.616 | 0.666 | 0.550 | 0.634 | -0.038 | 0.340 |
| volume | 3d+temporal | False | True | 110 | 0.678 | 0.645 | 0.556 | 0.726 | 0.654 | 0.726 | 0.599 | 0.637 | -0.017 | 0.704 |
| slice | kinetic16 | True | True | 16 | 0.676 | 0.673 | 0.592 | 0.750 | 0.667 | 0.700 | 0.632 | 0.667 | 0.011 | 0.696 |
| volume | kinetic16 | True | True | 16 | 0.676 | 0.673 | 0.592 | 0.750 | 0.667 | 0.700 | 0.632 | 0.667 | 0.011 | 0.696 |
| volume | 2d+3d+temporal | False | True | 186 | 0.676 | 0.636 | 0.547 | 0.721 | 0.614 | 0.694 | 0.483 | 0.664 | -0.026 | 0.618 |

## Does ComBat help? (a = no ComBat, b = ComBat)

Same features, same patients; only the harmonisation differs.

| comparison | val AUC a | val AUC b | b - a | ci_lo | ci_hi | p |
|---|---|---|---|---|---|---|
| volume|kinetic16|image | 0.615 | 0.569 | -0.047 | -0.122 | 0.030 | 0.228 |
| volume|kinetic16|+subtype | 0.671 | 0.673 | 0.002 | -0.029 | 0.035 | 0.900 |
| volume|2d|image | 0.546 | 0.567 | 0.021 | -0.012 | 0.055 | 0.208 |
| volume|2d|+subtype | 0.616 | 0.634 | 0.017 | -0.012 | 0.052 | 0.270 |
| volume|3d|image | 0.595 | 0.573 | -0.022 | -0.063 | 0.015 | 0.256 |
| volume|3d|+subtype | 0.654 | 0.649 | -0.005 | -0.033 | 0.021 | 0.746 |
| volume|temporal|image | 0.564 | 0.546 | -0.018 | -0.091 | 0.059 | 0.676 |
| volume|temporal|+subtype | 0.638 | 0.634 | -0.005 | -0.035 | 0.029 | 0.764 |
| volume|2d+temporal|image | 0.555 | 0.565 | 0.010 | -0.032 | 0.051 | 0.658 |
| volume|2d+temporal|+subtype | 0.616 | 0.624 | 0.008 | -0.017 | 0.032 | 0.524 |
| volume|3d+temporal|image | 0.591 | 0.562 | -0.029 | -0.077 | 0.016 | 0.244 |
| volume|3d+temporal|+subtype | 0.645 | 0.628 | -0.017 | -0.053 | 0.016 | 0.322 |
| volume|2d+3d+temporal|image | 0.595 | 0.579 | -0.016 | -0.062 | 0.027 | 0.478 |
| volume|2d+3d+temporal|+subtype | 0.636 | 0.626 | -0.011 | -0.044 | 0.021 | 0.498 |
| volume|all|image | 0.596 | 0.582 | -0.014 | -0.059 | 0.029 | 0.564 |
| volume|all|+subtype | 0.639 | 0.628 | -0.011 | -0.043 | 0.016 | 0.456 |
| slice|kinetic16|image | 0.615 | 0.569 | -0.047 | -0.122 | 0.030 | 0.228 |
| slice|kinetic16|+subtype | 0.671 | 0.673 | 0.002 | -0.029 | 0.035 | 0.900 |
| slice|2d|image | 0.540 | 0.548 | 0.008 | -0.035 | 0.049 | 0.688 |
| slice|2d|+subtype | 0.607 | 0.628 | 0.021 | -0.018 | 0.068 | 0.324 |
| slice|3d|image | 0.553 | 0.537 | -0.016 | -0.062 | 0.028 | 0.504 |
| slice|3d|+subtype | 0.624 | 0.612 | -0.011 | -0.044 | 0.021 | 0.496 |
| slice|temporal|image | 0.570 | 0.554 | -0.016 | -0.082 | 0.054 | 0.678 |
| slice|temporal|+subtype | 0.644 | 0.640 | -0.004 | -0.036 | 0.029 | 0.806 |
| slice|2d+temporal|image | 0.543 | 0.548 | 0.005 | -0.045 | 0.052 | 0.806 |
| slice|2d+temporal|+subtype | 0.613 | 0.614 | 0.001 | -0.032 | 0.034 | 0.964 |
| slice|3d+temporal|image | 0.554 | 0.529 | -0.025 | -0.075 | 0.027 | 0.364 |
| slice|3d+temporal|+subtype | 0.610 | 0.600 | -0.010 | -0.050 | 0.029 | 0.642 |
| slice|2d+3d+temporal|image | 0.554 | 0.541 | -0.013 | -0.062 | 0.035 | 0.606 |
| slice|2d+3d+temporal|+subtype | 0.610 | 0.605 | -0.005 | -0.036 | 0.025 | 0.754 |
| slice|all|image | 0.557 | 0.549 | -0.008 | -0.057 | 0.038 | 0.740 |
| slice|all|+subtype | 0.613 | 0.607 | -0.007 | -0.041 | 0.029 | 0.706 |

## Does per-slice normalisation help? (a = volume reference, b = per-slice reference)

Only intensity features change (PE, SER and shape do not depend on the reference).

| comparison | val AUC a | val AUC b | b - a | ci_lo | ci_hi | p |
|---|---|---|---|---|---|---|
| 2d|raw|image | 0.546 | 0.540 | -0.006 | -0.028 | 0.013 | 0.500 |
| 2d|raw|+subtype | 0.616 | 0.607 | -0.009 | -0.027 | 0.007 | 0.298 |
| 2d|combat|image | 0.567 | 0.548 | -0.019 | -0.047 | 0.006 | 0.134 |
| 2d|combat|+subtype | 0.634 | 0.628 | -0.006 | -0.024 | 0.013 | 0.548 |
| 3d|raw|image | 0.595 | 0.553 | -0.042 | -0.083 | -0.000 | 0.050 |
| 3d|raw|+subtype | 0.654 | 0.624 | -0.030 | -0.059 | 0.000 | 0.056 |
| 3d|combat|image | 0.573 | 0.537 | -0.036 | -0.070 | -0.001 | 0.036 |
| 3d|combat|+subtype | 0.649 | 0.612 | -0.036 | -0.063 | -0.009 | 0.014 |
| temporal|raw|image | 0.564 | 0.570 | 0.006 | -0.013 | 0.025 | 0.520 |
| temporal|raw|+subtype | 0.638 | 0.644 | 0.005 | -0.005 | 0.016 | 0.330 |
| temporal|combat|image | 0.546 | 0.554 | 0.008 | -0.019 | 0.037 | 0.612 |
| temporal|combat|+subtype | 0.634 | 0.640 | 0.006 | -0.008 | 0.019 | 0.360 |
| 2d+temporal|raw|image | 0.555 | 0.543 | -0.013 | -0.042 | 0.011 | 0.282 |
| 2d+temporal|raw|+subtype | 0.616 | 0.613 | -0.003 | -0.023 | 0.015 | 0.688 |
| 2d+temporal|combat|image | 0.565 | 0.548 | -0.017 | -0.047 | 0.011 | 0.232 |
| 2d+temporal|combat|+subtype | 0.624 | 0.614 | -0.010 | -0.031 | 0.010 | 0.298 |
| 3d+temporal|raw|image | 0.591 | 0.554 | -0.037 | -0.072 | -0.000 | 0.050 |
| 3d+temporal|raw|+subtype | 0.645 | 0.610 | -0.035 | -0.067 | -0.005 | 0.030 |
| 3d+temporal|combat|image | 0.562 | 0.529 | -0.033 | -0.066 | -0.004 | 0.024 |
| 3d+temporal|combat|+subtype | 0.628 | 0.600 | -0.029 | -0.052 | -0.005 | 0.018 |
| 2d+3d+temporal|raw|image | 0.595 | 0.554 | -0.041 | -0.088 | 0.005 | 0.062 |
| 2d+3d+temporal|raw|+subtype | 0.636 | 0.610 | -0.026 | -0.062 | 0.009 | 0.124 |
| 2d+3d+temporal|combat|image | 0.579 | 0.541 | -0.038 | -0.074 | -0.005 | 0.030 |
| 2d+3d+temporal|combat|+subtype | 0.626 | 0.605 | -0.021 | -0.057 | 0.016 | 0.246 |
| all|raw|image | 0.596 | 0.557 | -0.039 | -0.084 | 0.004 | 0.066 |
| all|raw|+subtype | 0.639 | 0.613 | -0.026 | -0.064 | 0.011 | 0.184 |
| all|combat|image | 0.582 | 0.549 | -0.034 | -0.070 | -0.000 | 0.050 |
| all|combat|+subtype | 0.628 | 0.607 | -0.021 | -0.052 | 0.009 | 0.150 |

## 2D vs 3D vs temporal (a = 2d, b = the other family; ComBat, image only)

ref = volume. Positive = the other family beats the single largest slice.

| comparison | val AUC a | val AUC b | b - a | ci_lo | ci_hi | p |
|---|---|---|---|---|---|---|
| 2d -> 3d | 0.567 | 0.573 | 0.005 | -0.053 | 0.064 | 0.882 |
| 2d -> temporal | 0.567 | 0.546 | -0.021 | -0.117 | 0.077 | 0.662 |
| 2d -> 3d+temporal | 0.567 | 0.562 | -0.005 | -0.067 | 0.065 | 0.858 |
| 2d -> 2d+3d+temporal | 0.567 | 0.579 | 0.012 | -0.031 | 0.055 | 0.604 |
| 2d -> kinetic16 | 0.567 | 0.569 | 0.001 | -0.082 | 0.081 | 0.976 |

## Do the image features add to subtype? (a = subtype lookup, b = features + subtype, ComBat)

The question of results section 6, now with trained models on all cohorts.

| comparison | val AUC a | val AUC b | b - a | ci_lo | ci_hi | p |
|---|---|---|---|---|---|---|
| kinetic16 | 0.662 | 0.673 | 0.011 | -0.057 | 0.075 | 0.696 |
| 2d | 0.662 | 0.634 | -0.028 | -0.111 | 0.050 | 0.496 |
| 3d | 0.662 | 0.649 | -0.013 | -0.102 | 0.066 | 0.794 |
| temporal | 0.662 | 0.634 | -0.028 | -0.086 | 0.030 | 0.366 |
| 2d+temporal | 0.662 | 0.624 | -0.038 | -0.116 | 0.036 | 0.340 |
| 3d+temporal | 0.662 | 0.628 | -0.033 | -0.123 | 0.047 | 0.450 |
| 2d+3d+temporal | 0.662 | 0.626 | -0.036 | -0.126 | 0.047 | 0.422 |
| all | 0.662 | 0.628 | -0.034 | -0.126 | 0.048 | 0.458 |

## Harmonisation check

Macro one-vs-rest AUC of recognising the cohort from the features (5-fold CV on train). Lower after ComBat = the scanner / site signal was reduced.

| ref | set | before_combat | after_combat |
|---|---|---|---|
| volume | 3d+temporal | 0.934 | 0.550 |
| volume | all | 0.934 | 0.567 |
| slice | 3d+temporal | 0.944 | 0.563 |
| slice | all | 0.945 | 0.579 |

