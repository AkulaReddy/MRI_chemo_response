# Step 13b results: subtype-aware stacking (2026-11-04 11:38)

Train 1098 / val 177. Level-1 image scores: s13_kin16, s13_ssl3d. Every level-2 model: 5 x 5-fold CV on the train OOF scores, then a refit scored on val.

## Level-2 models

| model | inputs | cv_auc | cv_auc_sd | oof_auc | oof_within_subtype | oof_within_cohort | val_auc | val_ci_lo | val_ci_hi | val_within_subtype | val_within_cohort | val_hrpos_her2neg | val_her2pos | val_tn | val_duke | val_ispy1 | val_ispy2 | oof_vs_lookup | oof_vs_lookup_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| subtype_lookup | - | 0.658 | 0.031 | 0.627 | 0.394 | 0.643 | 0.662 | 0.575 | 0.740 | 0.500 | 0.676 | 0.500 | 0.500 | 0.500 | 0.717 | 0.674 | 0.638 |  |  |
| clinical | 10 | 0.691 | 0.027 | 0.688 | 0.554 | 0.723 | 0.649 | 0.555 | 0.739 | 0.536 | 0.683 | 0.478 | 0.618 | 0.514 | 0.686 | 0.752 | 0.611 | 0.061 | 0.000 |
| clinical+volume | 11 | 0.695 | 0.028 | 0.696 | 0.582 | 0.728 | 0.656 | 0.569 | 0.742 | 0.556 | 0.676 | 0.527 | 0.633 | 0.507 | 0.660 | 0.723 | 0.646 | 0.068 | 0.000 |
| clinical+volume+kin16 | 12 | 0.695 | 0.028 | 0.694 | 0.577 | 0.727 | 0.653 | 0.563 | 0.739 | 0.544 | 0.675 | 0.505 | 0.623 | 0.505 | 0.660 | 0.719 | 0.646 | 0.067 | 0.000 |
| clinical+volume+s13_ssl3d | 12 | 0.711 | 0.031 | 0.712 | 0.616 | 0.736 | 0.670 | 0.584 | 0.754 | 0.585 | 0.685 | 0.566 | 0.625 | 0.565 | 0.683 | 0.715 | 0.656 | 0.085 | 0.000 |
| clinical+volume+all_images | 13 | 0.712 | 0.032 | 0.712 | 0.618 | 0.740 | 0.664 | 0.578 | 0.751 | 0.568 | 0.685 | 0.524 | 0.625 | 0.554 | 0.683 | 0.723 | 0.649 | 0.085 | 0.000 |
| clinical+volume+all_images x subtype | 19 | 0.710 | 0.032 | 0.711 | 0.615 | 0.736 | 0.651 | 0.563 | 0.739 | 0.531 | 0.683 | 0.443 | 0.610 | 0.541 | 0.680 | 0.731 | 0.637 | 0.084 | 0.000 |
| clinical+volume+all_images per_subtype | 13 | 0.696 | 0.029 | 0.698 | 0.593 | 0.714 | 0.662 | 0.574 | 0.749 | 0.517 | 0.677 | 0.338 | 0.635 | 0.579 | 0.660 | 0.736 | 0.635 | 0.071 | 0.000 |

## Paired comparisons (b - a, same patients)

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| subtype lookup -> clinical | 0.627 | 0.688 | 0.061 | 0.034 | 0.089 | 0.000 | 0.662 | 0.649 | -0.013 | 0.680 |
| clinical -> + volume | 0.688 | 0.696 | 0.008 | -0.003 | 0.020 | 0.170 | 0.649 | 0.656 | 0.008 | 0.640 |
| clinical+volume -> clinical+volume+kin16 | 0.696 | 0.694 | -0.002 | -0.005 | 0.001 | 0.202 | 0.656 | 0.653 | -0.003 | 0.424 |
| clinical+volume -> clinical+volume+s13_ssl3d | 0.696 | 0.712 | 0.016 | 0.003 | 0.029 | 0.028 | 0.656 | 0.670 | 0.014 | 0.164 |
| clinical+volume -> clinical+volume+all_images | 0.696 | 0.712 | 0.017 | 0.003 | 0.030 | 0.022 | 0.656 | 0.664 | 0.008 | 0.472 |
| clinical+volume -> clinical+volume+all_images x subtype | 0.696 | 0.711 | 0.015 | 0.001 | 0.030 | 0.048 | 0.656 | 0.651 | -0.006 | 0.630 |
| clinical+volume -> clinical+volume+all_images per_subtype | 0.696 | 0.698 | 0.002 | -0.013 | 0.018 | 0.750 | 0.656 | 0.662 | 0.005 | 0.874 |
| all_images -> x subtype | 0.712 | 0.711 | -0.001 | -0.007 | 0.004 | 0.606 | 0.664 | 0.651 | -0.013 | 0.054 |
| all_images -> per_subtype | 0.712 | 0.698 | -0.014 | -0.025 | -0.003 | 0.006 | 0.664 | 0.662 | -0.002 | 0.884 |

