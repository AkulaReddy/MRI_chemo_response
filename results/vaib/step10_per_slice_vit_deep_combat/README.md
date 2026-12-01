# Step 10 results: per-slice normalisation for the ViT, ComBat on ViT features (2026-10-28 16:53)

> Notebook: [`kaggle/vaib/step10_per_slice_vit_deep_combat.ipynb`](../../../kaggle/vaib/step10_per_slice_vit_deep_combat.ipynb) (GPU).
> Per-slice normalisation (`slice_*`) vs its volume twin for the ViT, both frozen (probe) and fine-tuned (DINOv2-base, 2 seeds), plus ComBat on ViT embeddings.
>
> **Files**
> - `probe_per_slice_vs_volume.csv`, `finetune_per_slice_vs_volume.csv`: paired comparisons (DeLong p)
> - `finetune_runs.csv`: one row per fine-tune run; `runs.json` maps each setting to its original Kaggle run names
> - `frozen_probe/`: probe results and validation predictions
> - `vit_features_combat/`: ComBat on frozen ViT embeddings (its own README)
> - `finetune/<norm>_seed0|seed1/`: one fine-tune run each (config, curve, metrics, predictions, log); `finetune/<norm>_ensemble/`: seed-averaged validation predictions

## Probe (frozen backbones): per-slice minus volume twin

| backbone | pool | crop | per_slice | volume_twin | cv_twin | cv_slice | cv_diff | val_twin | val_slice | val_diff | val_diff_lo | val_diff_hi | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dinov2_b | cls | tumor | slice_joint | joint_wide | 0.553 | 0.553 | 0.001 | 0.582 | 0.582 | 0.000 | -0.001 | 0.002 | 0.644 |
| dinov2_b | cls | tumor | slice_pre | pre_ref | 0.552 | 0.553 | 0.001 | 0.543 | 0.542 | -0.002 | -0.006 | 0.003 | 0.538 |
| dinov2_b | cls | tumor | slice_zscore | zscore | 0.565 | 0.566 | 0.001 | 0.575 | 0.569 | -0.006 | -0.020 | 0.005 | 0.326 |
| dinov2_b | cls | tumor | slice_phase | per_phase | 0.581 | 0.570 | -0.011 | 0.550 | 0.553 | 0.003 | -0.011 | 0.017 | 0.652 |
| dinov2_b | gap | tumor | slice_joint | joint_wide | 0.579 | 0.580 | 0.000 | 0.549 | 0.550 | 0.001 | -0.002 | 0.004 | 0.542 |
| dinov2_b | gap | tumor | slice_pre | pre_ref | 0.574 | 0.574 | 0.000 | 0.530 | 0.532 | 0.002 | -0.004 | 0.008 | 0.630 |
| dinov2_b | gap | tumor | slice_zscore | zscore | 0.583 | 0.585 | 0.003 | 0.546 | 0.532 | -0.014 | -0.036 | 0.001 | 0.068 |
| dinov2_b | gap | tumor | slice_phase | per_phase | 0.606 | 0.595 | -0.011 | 0.530 | 0.534 | 0.004 | -0.013 | 0.021 | 0.600 |
| mae | cls | tumor | slice_joint | joint_wide | 0.564 | 0.563 | -0.000 | 0.546 | 0.544 | -0.002 | -0.006 | 0.000 | 0.096 |
| mae | cls | tumor | slice_pre | pre_ref | 0.576 | 0.579 | 0.003 | 0.581 | 0.581 | -0.000 | -0.011 | 0.011 | 0.938 |
| mae | cls | tumor | slice_zscore | zscore | 0.593 | 0.592 | -0.000 | 0.513 | 0.508 | -0.005 | -0.019 | 0.009 | 0.504 |
| mae | cls | tumor | slice_phase | per_phase | 0.568 | 0.559 | -0.009 | 0.584 | 0.551 | -0.033 | -0.082 | 0.012 | 0.152 |
| mae | gap | tumor | slice_joint | joint_wide | 0.574 | 0.574 | 0.000 | 0.541 | 0.542 | 0.001 | -0.002 | 0.004 | 0.470 |
| mae | gap | tumor | slice_pre | pre_ref | 0.571 | 0.573 | 0.002 | 0.544 | 0.541 | -0.003 | -0.013 | 0.006 | 0.572 |
| mae | gap | tumor | slice_zscore | zscore | 0.575 | 0.575 | -0.001 | 0.516 | 0.508 | -0.009 | -0.021 | 0.003 | 0.144 |
| mae | gap | tumor | slice_phase | per_phase | 0.556 | 0.556 | -0.000 | 0.559 | 0.545 | -0.014 | -0.043 | 0.013 | 0.324 |

## ComBat on ViT features (from step 9 code): features, ComBat, per-slice normalisation (2026-10-28 15:19)

Train 1098 / val 177 patients. Caches: ispy1 = v1 uint8 builder 1, ispy2 = v1 uint8 builder 1, duke = v1 uint8 builder 1. ComBat batch = cohort, covariates HR + HER2, fitted on train only.

Rank by `cv_auc` (5-fold CV on the 1098 train patients); `val_auc` has a 95% CI of about +-0.08. `vs_lookup` = paired val AUC difference to the subtype lookup table (counts only if p < 0.05).

## Top 15 by CV AUC

| ref | set | combat | subtype | n_features | cv_auc | val_auc | val_ci_lo | val_ci_hi | val_auc_within | val_auc_duke | val_auc_ispy1 | val_auc_ispy2 | vs_lookup | vs_lookup_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | cohort+subtype_LR | False | True | 3 | 0.680 | 0.654 | 0.570 | 0.735 | 0.676 | 0.717 | 0.674 | 0.638 |  |  |
| - | subtype_LR | False | True | 0 | 0.661 | 0.662 | 0.575 | 0.740 | 0.676 | 0.717 | 0.674 | 0.638 |  |  |
| - | deep:dinov2_b|per_phase|tumor|gap | False | True | 768 | 0.648 | 0.563 | 0.472 | 0.661 | 0.562 | 0.534 | 0.612 | 0.540 | -0.099 | 0.052 |
| - | deep:dinov2_b|per_phase|tumor|gap | True | True | 768 | 0.638 | 0.558 | 0.466 | 0.656 | 0.563 | 0.549 | 0.599 | 0.542 | -0.104 | 0.040 |
| - | deep:dinov2_b|slice_phase|tumor|gap | False | True | 768 | 0.637 | 0.573 | 0.481 | 0.672 | 0.572 | 0.546 | 0.612 | 0.558 | -0.089 | 0.082 |
| - | deep:dinov2_b|slice_phase|tumor|gap | True | True | 768 | 0.630 | 0.566 | 0.471 | 0.667 | 0.573 | 0.557 | 0.607 | 0.553 | -0.096 | 0.058 |
| - | deep:dinov2_b|slice_zscore|tumor|gap | False | True | 768 | 0.629 | 0.569 | 0.472 | 0.670 | 0.579 | 0.580 | 0.612 | 0.545 | -0.093 | 0.078 |
| - | deep:dinov2_b|slice_joint|tumor|gap | False | True | 768 | 0.628 | 0.585 | 0.490 | 0.686 | 0.581 | 0.617 | 0.558 | 0.568 | -0.077 | 0.136 |
| - | deep:dinov2_b|joint_wide|tumor|gap | False | True | 768 | 0.628 | 0.585 | 0.489 | 0.686 | 0.581 | 0.617 | 0.558 | 0.567 | -0.077 | 0.134 |
| - | deep:dinov2_b|zscore|tumor|gap | False | True | 768 | 0.627 | 0.579 | 0.482 | 0.678 | 0.587 | 0.580 | 0.620 | 0.560 | -0.083 | 0.124 |
| - | deep:dinov2_b|slice_pre|tumor|gap | False | True | 768 | 0.625 | 0.549 | 0.452 | 0.651 | 0.547 | 0.589 | 0.508 | 0.544 | -0.113 | 0.018 |
| - | deep:dinov2_b|pre_ref|tumor|gap | False | True | 768 | 0.624 | 0.557 | 0.459 | 0.659 | 0.572 | 0.594 | 0.587 | 0.534 | -0.105 | 0.036 |
| - | deep:mae|zscore|tumor|gap | False | True | 768 | 0.621 | 0.570 | 0.471 | 0.664 | 0.574 | 0.603 | 0.583 | 0.535 | -0.092 | 0.102 |
| - | deep:dinov2_b|slice_zscore|tumor|gap | True | True | 768 | 0.619 | 0.562 | 0.463 | 0.663 | 0.568 | 0.574 | 0.587 | 0.544 | -0.100 | 0.048 |
| - | deep:dinov2_b|slice_joint|tumor|gap | True | True | 768 | 0.619 | 0.583 | 0.483 | 0.684 | 0.582 | 0.620 | 0.558 | 0.568 | -0.079 | 0.126 |

## ViT embeddings: ComBat and subtype (a = raw image-only, b = ComBat + subtype)

Frozen backbone features from the probe.

| comparison | val AUC a | val AUC b | b - a | ci_lo | ci_hi | p |
|---|---|---|---|---|---|---|
| -|deep:dinov2_b|early3|tumor|gap | 0.581 | 0.594 | 0.014 | -0.080 | 0.097 | 0.794 |
| -|deep:dinov2_b|joint_wide|tumor|gap | 0.549 | 0.583 | 0.033 | -0.009 | 0.072 | 0.122 |
| -|deep:dinov2_b|kinetic|tumor|gap | 0.556 | 0.619 | 0.063 | -0.029 | 0.154 | 0.198 |
| -|deep:dinov2_b|per_phase|tumor|gap | 0.530 | 0.558 | 0.028 | -0.013 | 0.065 | 0.186 |
| -|deep:dinov2_b|pre_ref|tumor|gap | 0.530 | 0.544 | 0.013 | -0.038 | 0.058 | 0.612 |
| -|deep:dinov2_b|slice_joint|tumor|gap | 0.550 | 0.583 | 0.034 | -0.009 | 0.073 | 0.124 |
| -|deep:dinov2_b|slice_phase|tumor|gap | 0.534 | 0.566 | 0.032 | -0.009 | 0.071 | 0.126 |
| -|deep:dinov2_b|slice_pre|tumor|gap | 0.532 | 0.543 | 0.011 | -0.041 | 0.055 | 0.662 |
| -|deep:dinov2_b|slice_zscore|tumor|gap | 0.532 | 0.562 | 0.030 | -0.009 | 0.064 | 0.128 |
| -|deep:dinov2_b|zscore|tumor|gap | 0.546 | 0.573 | 0.027 | -0.011 | 0.061 | 0.158 |
| -|deep:mae|early3|tumor|gap | 0.568 | 0.602 | 0.034 | -0.007 | 0.074 | 0.090 |
| -|deep:mae|joint_wide|tumor|gap | 0.541 | 0.591 | 0.050 | -0.023 | 0.115 | 0.168 |
| -|deep:mae|kinetic|tumor|gap | 0.551 | 0.591 | 0.040 | -0.045 | 0.121 | 0.382 |
| -|deep:mae|per_phase|tumor|gap | 0.559 | 0.611 | 0.051 | -0.006 | 0.103 | 0.090 |
| -|deep:mae|pre_ref|tumor|gap | 0.543 | 0.574 | 0.030 | -0.029 | 0.082 | 0.286 |
| -|deep:mae|slice_joint|tumor|gap | 0.542 | 0.591 | 0.049 | -0.023 | 0.114 | 0.174 |
| -|deep:mae|slice_phase|tumor|gap | 0.545 | 0.629 | 0.084 | -0.001 | 0.159 | 0.054 |
| -|deep:mae|slice_pre|tumor|gap | 0.541 | 0.549 | 0.009 | -0.024 | 0.040 | 0.626 |
| -|deep:mae|slice_zscore|tumor|gap | 0.508 | 0.571 | 0.064 | 0.005 | 0.118 | 0.042 |
| -|deep:mae|zscore|tumor|gap | 0.516 | 0.568 | 0.052 | -0.005 | 0.105 | 0.076 |

## Harmonisation check

Macro one-vs-rest AUC of recognising the cohort from the features (5-fold CV on train). Lower after ComBat = the scanner / site signal was reduced.

| ref | set | before_combat | after_combat |
|---|---|---|---|
| - | deep:dinov2_b|joint_wide|tumor|gap | 0.976 | 0.452 |
| - | deep:dinov2_b|slice_joint|tumor|gap | 0.976 | 0.452 |
| - | deep:dinov2_b|pre_ref|tumor|gap | 0.974 | 0.449 |
| - | deep:dinov2_b|slice_pre|tumor|gap | 0.974 | 0.449 |
| - | deep:dinov2_b|zscore|tumor|gap | 0.976 | 0.459 |
| - | deep:dinov2_b|slice_zscore|tumor|gap | 0.976 | 0.459 |
| - | deep:dinov2_b|per_phase|tumor|gap | 0.972 | 0.466 |
| - | deep:dinov2_b|slice_phase|tumor|gap | 0.974 | 0.460 |
| - | deep:dinov2_b|early3|tumor|gap | 0.975 | 0.462 |
| - | deep:dinov2_b|kinetic|tumor|gap | 0.971 | 0.465 |
| - | deep:mae|joint_wide|tumor|gap | 0.986 | 0.493 |
| - | deep:mae|slice_joint|tumor|gap | 0.986 | 0.493 |
| - | deep:mae|pre_ref|tumor|gap | 0.986 | 0.484 |
| - | deep:mae|slice_pre|tumor|gap | 0.986 | 0.484 |
| - | deep:mae|zscore|tumor|gap | 0.985 | 0.482 |
| - | deep:mae|slice_zscore|tumor|gap | 0.986 | 0.481 |
| - | deep:mae|per_phase|tumor|gap | 0.986 | 0.484 |
| - | deep:mae|slice_phase|tumor|gap | 0.987 | 0.485 |
| - | deep:mae|early3|tumor|gap | 0.982 | 0.483 |
| - | deep:mae|kinetic|tumor|gap | 0.980 | 0.479 |



## Fine-tuned DINOv2 (2 blocks): every run

| norm | seed | best_epoch | val_auc_best | val_auc_ep5_15 | train_auc | val_duke | val_ispy1 | val_ispy2 |
|---|---|---|---|---|---|---|---|---|
| pre_ref | 0 | 2 | 0.597 | 0.570 | 0.652 | 0.497 | 0.541 | 0.656 |
| pre_ref | 1 | 1 | 0.602 | 0.581 | 0.621 | 0.483 | 0.769 | 0.596 |
| slice_pre | 0 | 2 | 0.595 | 0.571 | 0.652 | 0.489 | 0.545 | 0.653 |
| slice_pre | 1 | 1 | 0.603 | 0.582 | 0.620 | 0.480 | 0.767 | 0.595 |
| joint_wide | 0 | 2 | 0.607 | 0.585 | 0.651 | 0.500 | 0.517 | 0.673 |
| joint_wide | 1 | 1 | 0.608 | 0.581 | 0.631 | 0.483 | 0.736 | 0.604 |
| slice_joint | 0 | 2 | 0.606 | 0.585 | 0.651 | 0.494 | 0.517 | 0.672 |
| slice_joint | 1 | 1 | 0.606 | 0.580 | 0.631 | 0.483 | 0.723 | 0.602 |

## Fine-tuned seed ensembles vs B1 (paired DeLong)

| model | n | pcr | auc | ci_lo | ci_hi | auprc | brier | ece | sens@90spec | ppv@90spec | npv@90spec | diff_vs_ref | delong_ci_lo | delong_ci_hi | delong_p | boot_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 LR (clinical + size) | 177 | 53 | 0.653 | 0.566 | 0.740 | 0.448 | 0.196 | 0.041 | 0.245 | 0.520 | 0.737 |  |  |  |  |  |
| DINOv2 pre_ref (2 seeds) | 177 | 53 | 0.607 | 0.520 | 0.695 | 0.365 | 0.213 | 0.076 | 0.151 | 0.400 | 0.713 | -0.045 | -0.155 | 0.064 | 0.418 | 0.429 |
| DINOv2 slice_pre (2 seeds) | 177 | 53 | 0.606 | 0.519 | 0.694 | 0.366 | 0.213 | 0.075 | 0.151 | 0.400 | 0.713 | -0.046 | -0.156 | 0.064 | 0.410 | 0.423 |
| DINOv2 joint_wide (2 seeds) | 177 | 53 | 0.611 | 0.522 | 0.700 | 0.374 | 0.212 | 0.078 | 0.113 | 0.333 | 0.704 | -0.042 | -0.153 | 0.069 | 0.461 | 0.478 |
| DINOv2 slice_joint (2 seeds) | 177 | 53 | 0.611 | 0.521 | 0.700 | 0.373 | 0.212 | 0.078 | 0.113 | 0.333 | 0.704 | -0.042 | -0.153 | 0.069 | 0.458 | 0.476 |

## Fine-tuned: per-slice minus volume twin

| per_slice | volume_twin | auc_twin | auc_slice | diff | ci_lo | ci_hi | delong_p |
|---|---|---|---|---|---|---|---|
| slice_joint | joint_wide | 0.611 | 0.611 | -0.000 | -0.002 | 0.001 | 0.618 |
| slice_pre | pre_ref | 0.607 | 0.606 | -0.001 | -0.005 | 0.003 | 0.635 |

