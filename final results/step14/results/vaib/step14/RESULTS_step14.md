# Step 14 results: clinical-offset residual 3D CNN (2026-11-18 22:55)

Encoder init: SimCLR pretrained here (100 epochs); fine-tuned stages 2; protocol adversary weight 0.1; 2 x 5-fold CV on 1098 train patients, refit -> 177 val. Mean best epoch 4.5.

`image_residual` is the image network's own score: what it adds beyond the clinical model (its AUC within subtype is the image's value beyond receptor status).

## Models

| model | cv_auc | cv_auc_sd | oof_auc | oof_within_subtype | oof_within_cohort | val_auc | val_ci_lo | val_ci_hi | val_within_subtype | val_within_cohort | val_hrpos_her2neg | val_her2pos | val_tn | val_duke | val_ispy1 | val_ispy2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| subtype_lookup | 0.657 | 0.017 | 0.643 | 0.451 | 0.661 | 0.662 | 0.575 | 0.740 | 0.500 | 0.676 | 0.500 | 0.500 | 0.500 | 0.717 | 0.674 | 0.638 |
| clinical_offset | 0.703 | 0.025 | 0.703 | 0.601 | 0.735 | 0.654 | 0.569 | 0.739 | 0.553 | 0.674 | 0.559 | 0.620 | 0.481 | 0.671 | 0.698 | 0.652 |
| image_residual | 0.574 | 0.037 | 0.576 | 0.583 | 0.536 | 0.579 | 0.492 | 0.661 | 0.573 | 0.515 | 0.584 | 0.515 | 0.619 | 0.589 | 0.335 | 0.622 |
| offset+image | 0.713 | 0.027 | 0.712 | 0.628 | 0.728 | 0.668 | 0.583 | 0.750 | 0.589 | 0.685 | 0.574 | 0.603 | 0.590 | 0.691 | 0.694 | 0.671 |

## Paired comparisons (b - a, same patients)

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| clinical offset -> offset + image | 0.703 | 0.712 | 0.010 | -0.003 | 0.022 | 0.142 | 0.654 | 0.668 | 0.013 | 0.440 |
| subtype lookup -> offset + image | 0.643 | 0.712 | 0.069 | 0.040 | 0.099 | 0.000 | 0.662 | 0.668 | 0.006 | 0.872 |


## vs the team's models (val, paired DeLong vs the subtype lookup)

| model | n | pcr | auc | ci_lo | ci_hi | auprc | brier | ece | sens@90spec | ppv@90spec | npv@90spec | diff_vs_ref | delong_ci_lo | delong_ci_hi | delong_p | boot_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| subtype lookup | 177 | 53 | 0.662 | 0.579 | 0.745 | 0.411 | 0.198 | 0.061 | 0.000 |  | 0.701 |  |  |  |  |  |
| step14: clinical offset | 177 | 53 | 0.654 | 0.567 | 0.742 | 0.454 | 0.197 | 0.072 | 0.245 | 0.520 | 0.737 | -0.007 | -0.073 | 0.058 | 0.825 | 0.819 |
| step14: offset + image (step 14) | 177 | 53 | 0.668 | 0.581 | 0.755 | 0.481 | 0.196 | 0.074 | 0.226 | 0.500 | 0.732 | 0.006 | -0.066 | 0.078 | 0.872 | 0.861 |
