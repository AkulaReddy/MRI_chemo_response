# Step 15 results: kinetic-map 3D encoder (2026-11-11 14:16)

Train 1098 / val 177. Probes: 5 x 5-fold CV (OOF = every train patient) + refit on train for val. Fine-tuning: 2 x 5-fold outer CV, early stopping on an inner 15% split; val = mean of the fold models. Caches: ispy1 uint8_v1, ispy2 uint8_v1, duke uint8_v1

## Every model (sorted by CV AUC)

| model | cv_auc | cv_sd | oof_auc | oof_within_subtype | oof_within_cohort | val_auc | val_ci_lo | val_ci_hi | val_within_subtype | val_within_cohort | oof_ispy1 | oof_ispy2 | oof_duke | val_ispy1 | val_ispy2 | val_duke | oof_vs_lookup | oof_vs_lookup_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clinical (LR) | 0.700 | 0.033 | 0.695 | 0.588 | 0.686 | 0.652 | 0.566 | 0.737 | 0.544 | 0.655 | 0.751 | 0.683 | 0.718 | 0.690 | 0.648 | 0.674 | 0.065 | 0.000 |
| SSL probe: clinical + image | 0.678 | 0.038 | 0.682 | 0.598 | 0.680 | 0.698 | 0.614 | 0.779 | 0.624 | 0.714 | 0.695 | 0.681 | 0.653 | 0.620 | 0.727 | 0.703 | 0.053 | 0.002 |
| random probe: clinical + image | 0.674 | 0.031 | 0.675 | 0.583 | 0.670 | 0.656 | 0.566 | 0.743 | 0.572 | 0.659 | 0.717 | 0.670 | 0.664 | 0.624 | 0.655 | 0.706 | 0.046 | 0.002 |
| fine-tuned + clinical (FiLM) | 0.671 | 0.045 | 0.676 | 0.580 | 0.670 | 0.702 | 0.618 | 0.781 | 0.620 | 0.705 | 0.677 | 0.670 | 0.683 | 0.715 | 0.705 | 0.700 | 0.047 | 0.004 |
| subtype lookup | 0.661 | 0.034 | 0.629 | 0.394 | 0.617 | 0.662 | 0.578 | 0.740 | 0.500 | 0.651 | 0.704 | 0.614 | 0.661 | 0.674 | 0.638 | 0.717 |  |  |
| SSL probe: image only | 0.577 | 0.046 | 0.572 | 0.580 | 0.581 | 0.621 | 0.530 | 0.709 | 0.603 | 0.642 | 0.539 | 0.586 | 0.512 | 0.500 | 0.658 | 0.646 | -0.058 | 0.046 |
| fine-tuned: image only | 0.548 | 0.044 | 0.550 | 0.552 | 0.552 | 0.591 | 0.499 | 0.681 | 0.589 | 0.598 | 0.539 | 0.555 | 0.502 | 0.550 | 0.603 | 0.603 | -0.079 | 0.010 |
| random probe: image only | 0.546 | 0.039 | 0.538 | 0.544 | 0.543 | 0.546 | 0.451 | 0.640 | 0.561 | 0.548 | 0.530 | 0.547 | 0.473 | 0.459 | 0.548 | 0.609 | -0.092 | 0.002 |

## Paired comparisons (b - a, same patients)

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| random weights -> SimCLR (image only) | 0.538 | 0.572 | 0.034 | -0.009 | 0.078 | 0.107 | 0.546 | 0.621 | 0.076 | 0.117 |
| random weights -> SimCLR (clinical + image) | 0.675 | 0.682 | 0.007 | -0.021 | 0.036 | 0.632 | 0.656 | 0.698 | 0.042 | 0.176 |
| clinical -> clinical + SimCLR image (probe) | 0.695 | 0.682 | -0.013 | -0.038 | 0.013 | 0.355 | 0.652 | 0.698 | 0.046 | 0.160 |
| SimCLR probe -> fine-tuned (image only) | 0.572 | 0.550 | -0.022 | -0.054 | 0.011 | 0.190 | 0.621 | 0.591 | -0.030 | 0.312 |
| clinical -> fine-tuned + clinical (FiLM) | 0.695 | 0.676 | -0.018 | -0.043 | 0.007 | 0.151 | 0.652 | 0.702 | 0.050 | 0.044 |
| probe clinical + image -> FiLM | 0.682 | 0.676 | -0.006 | -0.027 | 0.016 | 0.584 | 0.698 | 0.702 | 0.004 | 0.832 |
| subtype lookup -> clinical | 0.629 | 0.695 | 0.065 | 0.040 | 0.091 | 0.000 | 0.662 | 0.652 | -0.010 | 0.785 |

## Best models vs the team's models (val, paired DeLong vs the subtype lookup)

| model | n | pcr | auc | ci_lo | ci_hi | auprc | brier | ece | sens@90spec | ppv@90spec | npv@90spec | diff_vs_ref | delong_ci_lo | delong_ci_hi | delong_p | boot_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 LR (clinical + size) | 177 | 53 | 0.653 | 0.566 | 0.740 | 0.448 | 0.196 | 0.041 | 0.245 | 0.520 | 0.737 | -0.009 | -0.077 | 0.058 | 0.787 | 0.772 |
| subtype lookup | 177 | 53 | 0.662 | 0.579 | 0.745 | 0.411 | 0.198 | 0.061 | 0.000 |  | 0.701 |  |  |  |  |  |
| F2 fusion v1 (old cache) | 177 | 53 | 0.690 | 0.603 | 0.777 | 0.516 | 0.194 | 0.080 | 0.283 | 0.556 | 0.747 | 0.028 | -0.001 | 0.057 | 0.058 | 0.068 |
| step15: clinical (LR) | 177 | 53 | 0.652 | 0.565 | 0.739 | 0.444 | 0.197 | 0.045 | 0.226 | 0.500 | 0.732 | -0.010 | -0.075 | 0.055 | 0.764 | 0.749 |
| step15: SSL probe: clinical + image | 177 | 53 | 0.698 | 0.614 | 0.783 | 0.479 | 0.189 | 0.043 | 0.302 | 0.571 | 0.752 | 0.036 | -0.039 | 0.112 | 0.346 | 0.362 |
| step15: fine-tuned + clinical (FiLM) | 177 | 53 | 0.702 | 0.617 | 0.787 | 0.484 | 0.189 | 0.063 | 0.321 | 0.586 | 0.757 | 0.040 | -0.024 | 0.105 | 0.221 | 0.229 |
