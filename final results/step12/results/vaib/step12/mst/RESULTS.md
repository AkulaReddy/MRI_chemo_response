# Step 12 results: Medical Slice Transformer on every tumour slice (2026-11-04 11:51)

Train 1098 / val 177 patients; 3 x 5-fold outer CV per variant (early stopping on an inner 15% split), val = mean of all fold models.

## Every variant

| variant | best_epoch | cv_auc | cv_auc_sd | oof_auc | oof_within_subtype | oof_within_cohort | val_auc | val_ci_lo | val_ci_hi | val_within_subtype | val_within_cohort | val_hrpos_her2neg | val_her2pos | val_tn | val_duke | val_ispy1 | val_ispy2 | oof_vs_lookup | oof_vs_lookup_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| subtype_lookup |  | 0.658 | 0.023 | 0.639 | 0.435 | 0.649 | 0.662 | 0.575 | 0.740 | 0.500 | 0.676 | 0.500 | 0.500 | 0.500 | 0.717 | 0.674 | 0.638 |  |  |
| mean | 5.267 | 0.598 | 0.044 | 0.607 | 0.596 | 0.616 | 0.582 | 0.494 | 0.672 | 0.571 | 0.564 | 0.473 | 0.608 | 0.631 | 0.589 | 0.525 | 0.578 | -0.032 | 0.220 |
| attn_mil | 7.333 | 0.601 | 0.045 | 0.610 | 0.599 | 0.617 | 0.586 | 0.499 | 0.672 | 0.567 | 0.586 | 0.468 | 0.607 | 0.626 | 0.649 | 0.541 | 0.568 | -0.029 | 0.270 |
| mst | 6.933 | 0.603 | 0.038 | 0.596 | 0.587 | 0.622 | 0.582 | 0.491 | 0.670 | 0.564 | 0.574 | 0.443 | 0.610 | 0.638 | 0.603 | 0.558 | 0.562 | -0.043 | 0.112 |
| mst_noaux | 7.200 | 0.610 | 0.038 | 0.618 | 0.613 | 0.632 | 0.580 | 0.492 | 0.667 | 0.567 | 0.572 | 0.458 | 0.620 | 0.623 | 0.611 | 0.545 | 0.560 | -0.021 | 0.442 |
| mst_subtype | 5.400 | 0.608 | 0.037 | 0.591 | 0.572 | 0.600 | 0.576 | 0.485 | 0.668 | 0.558 | 0.567 | 0.441 | 0.612 | 0.622 | 0.600 | 0.537 | 0.565 | -0.048 | 0.052 |

## Paired comparisons (b - a, same patients)

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| mean -> attention MIL | 0.607 | 0.610 | 0.003 | -0.015 | 0.022 | 0.784 | 0.582 | 0.586 | 0.004 | 0.730 |
| mean -> MST | 0.607 | 0.596 | -0.011 | -0.031 | 0.008 | 0.252 | 0.582 | 0.582 | 0.001 | 1.000 |
| attention MIL -> MST | 0.610 | 0.596 | -0.014 | -0.034 | 0.006 | 0.192 | 0.586 | 0.582 | -0.004 | 0.660 |
| MST without -> with HR/HER2 heads | 0.618 | 0.596 | -0.022 | -0.041 | -0.002 | 0.022 | 0.580 | 0.582 | 0.002 | 0.780 |
| subtype lookup -> MST + subtype | 0.639 | 0.591 | -0.048 | -0.097 | 0.001 | 0.052 | 0.662 | 0.576 | -0.086 | 0.114 |
| subtype lookup -> MST (image only) | 0.639 | 0.596 | -0.043 | -0.092 | 0.009 | 0.112 | 0.662 | 0.582 | -0.080 | 0.152 |

