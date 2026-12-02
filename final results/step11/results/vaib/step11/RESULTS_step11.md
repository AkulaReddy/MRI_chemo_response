# Step 11 results: steps 9 + 10 fixed and combined (2026-11-04 11:10)

Train 1098 / val 177 patients. Every row: 5 x 5-fold CV on train (C chosen by an inner 3-fold CV), out-of-fold (OOF) predictions for every train patient, then a refit on all train scored on val.

Rank by `cv_auc`. `oof_*` = AUC of the OOF predictions on all train patients (overall / mean within subtype / mean within cohort): the low-noise numbers. `val_*` = the confirmation on 177 patients (95% CI about +-0.08). `oof_vs_lookup` = paired OOF AUC difference to the subtype lookup table.

Tumour mask check (I-SPY, 1020 patients): Dice with the shipped mask 0.486 for our cleaned mask vs 0.492 for the step-9 threshold mask. N4 applied to 1275/1275 patients.

## Top 20 by CV AUC

| set | mode | combat | n_features | cv_auc | cv_auc_sd | oof_auc | oof_within_subtype | oof_within_cohort | val_auc | val_ci_lo | val_ci_hi | val_within_subtype | val_within_cohort | val_hrpos_her2neg | val_her2pos | val_tn | val_duke | val_ispy1 | val_ispy2 | oof_vs_lookup | oof_vs_lookup_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vit_all | +subtype | False | 768 | 0.691 | 0.028 | 0.694 | 0.598 | 0.711 | 0.630 | 0.544 | 0.714 | 0.529 | 0.618 | 0.487 | 0.488 | 0.611 | 0.649 | 0.562 | 0.643 | 0.067 | 0.000 |
| vit_all | +subtype | True | 768 | 0.687 | 0.032 | 0.689 | 0.589 | 0.711 | 0.631 | 0.540 | 0.711 | 0.524 | 0.621 | 0.478 | 0.515 | 0.578 | 0.637 | 0.579 | 0.646 | 0.062 | 0.000 |
| volume_only | +subtype | True | 5 | 0.686 | 0.028 | 0.686 | 0.568 | 0.695 | 0.655 | 0.568 | 0.739 | 0.569 | 0.641 | 0.636 | 0.497 | 0.575 | 0.631 | 0.624 | 0.667 | 0.059 | 0.000 |
| kin16 | per_subtype | True | 16 | 0.684 | 0.033 | 0.687 | 0.579 | 0.694 | 0.647 | 0.555 | 0.735 | 0.548 | 0.671 | 0.475 | 0.628 | 0.542 | 0.700 | 0.711 | 0.602 | 0.060 | 0.000 |
| vit_mid8 | +subtype | False | 768 | 0.684 | 0.026 | 0.686 | 0.586 | 0.700 | 0.634 | 0.544 | 0.718 | 0.536 | 0.625 | 0.520 | 0.493 | 0.594 | 0.631 | 0.603 | 0.639 | 0.059 | 0.000 |
| tumour_s9norm | +subtype | True | 79 | 0.680 | 0.032 | 0.685 | 0.582 | 0.674 | 0.649 | 0.561 | 0.727 | 0.585 | 0.632 | 0.628 | 0.517 | 0.610 | 0.711 | 0.508 | 0.675 | 0.058 | 0.000 |
| vit_mid8 | +subtype | True | 768 | 0.679 | 0.027 | 0.683 | 0.578 | 0.705 | 0.635 | 0.545 | 0.717 | 0.532 | 0.626 | 0.512 | 0.510 | 0.573 | 0.611 | 0.607 | 0.659 | 0.056 | 0.000 |
| tumour_s9norm | +subtype | False | 79 | 0.679 | 0.028 | 0.684 | 0.576 | 0.683 | 0.640 | 0.546 | 0.724 | 0.583 | 0.628 | 0.620 | 0.507 | 0.622 | 0.689 | 0.545 | 0.649 | 0.057 | 0.000 |
| kin16 | per_subtype | False | 16 | 0.678 | 0.030 | 0.680 | 0.561 | 0.695 | 0.649 | 0.562 | 0.734 | 0.546 | 0.656 | 0.497 | 0.615 | 0.527 | 0.643 | 0.678 | 0.646 | 0.053 | 0.000 |
| volume_only | per_subtype | True | 5 | 0.677 | 0.029 | 0.674 | 0.535 | 0.681 | 0.656 | 0.568 | 0.736 | 0.568 | 0.643 | 0.667 | 0.512 | 0.526 | 0.643 | 0.620 | 0.667 | 0.047 | 0.002 |
| volume_only | +subtype | False | 5 | 0.675 | 0.027 | 0.673 | 0.537 | 0.680 | 0.659 | 0.573 | 0.742 | 0.582 | 0.651 | 0.685 | 0.508 | 0.552 | 0.640 | 0.628 | 0.686 | 0.045 | 0.000 |
| kin16 | +subtype | True | 16 | 0.675 | 0.028 | 0.676 | 0.548 | 0.668 | 0.671 | 0.588 | 0.748 | 0.624 | 0.682 | 0.754 | 0.530 | 0.589 | 0.737 | 0.649 | 0.661 | 0.049 | 0.000 |
| tumour_s9norm | per_subtype | True | 79 | 0.673 | 0.038 | 0.684 | 0.580 | 0.685 | 0.616 | 0.524 | 0.699 | 0.532 | 0.613 | 0.545 | 0.538 | 0.512 | 0.700 | 0.541 | 0.597 | 0.057 | 0.000 |
| vit_mid8 | per_subtype | False | 768 | 0.671 | 0.034 | 0.681 | 0.572 | 0.708 | 0.575 | 0.484 | 0.665 | 0.499 | 0.594 | 0.513 | 0.465 | 0.517 | 0.617 | 0.657 | 0.508 | 0.054 | 0.000 |
| vit_all | per_subtype | False | 768 | 0.671 | 0.039 | 0.679 | 0.568 | 0.702 | 0.568 | 0.475 | 0.652 | 0.473 | 0.593 | 0.480 | 0.457 | 0.481 | 0.669 | 0.616 | 0.494 | 0.052 | 0.000 |
| kin16 | +subtype | False | 16 | 0.670 | 0.024 | 0.671 | 0.529 | 0.675 | 0.671 | 0.584 | 0.749 | 0.634 | 0.672 | 0.766 | 0.547 | 0.589 | 0.686 | 0.645 | 0.684 | 0.044 | 0.000 |
| tumour_s9norm | per_subtype | False | 79 | 0.668 | 0.031 | 0.681 | 0.587 | 0.685 | 0.601 | 0.511 | 0.685 | 0.530 | 0.594 | 0.574 | 0.537 | 0.480 | 0.654 | 0.529 | 0.600 | 0.054 | 0.000 |
| vit_mid8 | per_subtype | True | 768 | 0.668 | 0.032 | 0.677 | 0.554 | 0.710 | 0.627 | 0.537 | 0.707 | 0.494 | 0.643 | 0.537 | 0.472 | 0.473 | 0.677 | 0.669 | 0.583 | 0.050 | 0.000 |
| vit_all | per_subtype | True | 768 | 0.668 | 0.036 | 0.674 | 0.546 | 0.706 | 0.596 | 0.504 | 0.684 | 0.484 | 0.613 | 0.522 | 0.477 | 0.453 | 0.691 | 0.579 | 0.569 | 0.047 | 0.000 |
| volume_only | per_subtype | False | 5 | 0.667 | 0.028 | 0.664 | 0.509 | 0.667 | 0.640 | 0.553 | 0.725 | 0.562 | 0.629 | 0.673 | 0.507 | 0.505 | 0.597 | 0.624 | 0.665 | 0.037 | 0.000 |

## Every feature set, image, no ComBat

| set | mode | combat | n_features | cv_auc | cv_auc_sd | oof_auc | oof_within_subtype | oof_within_cohort | val_auc | val_ci_lo | val_ci_hi | val_within_subtype | val_within_cohort | val_hrpos_her2neg | val_her2pos | val_tn | val_duke | val_ispy1 | val_ispy2 | oof_vs_lookup | oof_vs_lookup_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vit_all | image | False | 768 | 0.601 | 0.034 | 0.597 | 0.598 | 0.609 | 0.547 | 0.455 | 0.640 | 0.541 | 0.522 | 0.508 | 0.520 | 0.595 | 0.566 | 0.442 | 0.557 | -0.030 | 0.292 |
| vit_mid8 | image | False | 768 | 0.587 | 0.034 | 0.583 | 0.584 | 0.594 | 0.541 | 0.451 | 0.630 | 0.533 | 0.522 | 0.513 | 0.510 | 0.577 | 0.529 | 0.479 | 0.557 | -0.044 | 0.106 |
| combined | image | False | 1005 | 0.587 | 0.036 | 0.592 | 0.589 | 0.577 | 0.587 | 0.488 | 0.681 | 0.594 | 0.567 | 0.588 | 0.597 | 0.599 | 0.629 | 0.475 | 0.597 | -0.035 | 0.216 |
| tumour_s9norm | image | False | 79 | 0.578 | 0.029 | 0.585 | 0.583 | 0.568 | 0.572 | 0.467 | 0.665 | 0.578 | 0.542 | 0.596 | 0.523 | 0.616 | 0.634 | 0.376 | 0.615 | -0.042 | 0.136 |
| volume_only | image | False | 5 | 0.543 | 0.027 | 0.541 | 0.546 | 0.530 | 0.572 | 0.478 | 0.669 | 0.572 | 0.524 | 0.658 | 0.508 | 0.548 | 0.523 | 0.384 | 0.664 | -0.086 | 0.002 |
| radiomics2+kin16 | image | False | 237 | 0.541 | 0.032 | 0.537 | 0.536 | 0.508 | 0.611 | 0.516 | 0.703 | 0.617 | 0.621 | 0.650 | 0.603 | 0.598 | 0.717 | 0.558 | 0.588 | -0.090 | 0.002 |
| radiomics2 | image | False | 221 | 0.539 | 0.035 | 0.534 | 0.531 | 0.509 | 0.598 | 0.502 | 0.692 | 0.597 | 0.603 | 0.626 | 0.592 | 0.574 | 0.700 | 0.537 | 0.571 | -0.093 | 0.002 |
| tumour+peri | image | False | 207 | 0.534 | 0.041 | 0.523 | 0.528 | 0.496 | 0.570 | 0.473 | 0.666 | 0.567 | 0.561 | 0.544 | 0.538 | 0.620 | 0.626 | 0.488 | 0.570 | -0.104 | 0.002 |
| tumour_n4nyul | image | False | 79 | 0.532 | 0.027 | 0.532 | 0.532 | 0.487 | 0.559 | 0.459 | 0.648 | 0.550 | 0.553 | 0.567 | 0.473 | 0.610 | 0.626 | 0.459 | 0.576 | -0.095 | 0.000 |
| kin16 | image | False | 16 | 0.529 | 0.029 | 0.528 | 0.526 | 0.499 | 0.607 | 0.512 | 0.695 | 0.626 | 0.605 | 0.719 | 0.595 | 0.565 | 0.657 | 0.525 | 0.632 | -0.099 | 0.000 |

## Every feature set, +subtype, no ComBat

| set | mode | combat | n_features | cv_auc | cv_auc_sd | oof_auc | oof_within_subtype | oof_within_cohort | val_auc | val_ci_lo | val_ci_hi | val_within_subtype | val_within_cohort | val_hrpos_her2neg | val_her2pos | val_tn | val_duke | val_ispy1 | val_ispy2 | oof_vs_lookup | oof_vs_lookup_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vit_all | +subtype | False | 768 | 0.691 | 0.028 | 0.694 | 0.598 | 0.711 | 0.630 | 0.544 | 0.714 | 0.529 | 0.618 | 0.487 | 0.488 | 0.611 | 0.649 | 0.562 | 0.643 | 0.067 | 0.000 |
| vit_mid8 | +subtype | False | 768 | 0.684 | 0.026 | 0.686 | 0.586 | 0.700 | 0.634 | 0.544 | 0.718 | 0.536 | 0.625 | 0.520 | 0.493 | 0.594 | 0.631 | 0.603 | 0.639 | 0.059 | 0.000 |
| tumour_s9norm | +subtype | False | 79 | 0.679 | 0.028 | 0.684 | 0.576 | 0.683 | 0.640 | 0.546 | 0.724 | 0.583 | 0.628 | 0.620 | 0.507 | 0.622 | 0.689 | 0.545 | 0.649 | 0.057 | 0.000 |
| volume_only | +subtype | False | 5 | 0.675 | 0.027 | 0.673 | 0.537 | 0.680 | 0.659 | 0.573 | 0.742 | 0.582 | 0.651 | 0.685 | 0.508 | 0.552 | 0.640 | 0.628 | 0.686 | 0.045 | 0.000 |
| kin16 | +subtype | False | 16 | 0.670 | 0.024 | 0.671 | 0.529 | 0.675 | 0.671 | 0.584 | 0.749 | 0.634 | 0.672 | 0.766 | 0.547 | 0.589 | 0.686 | 0.645 | 0.684 | 0.044 | 0.000 |
| combined | +subtype | False | 1005 | 0.653 | 0.033 | 0.662 | 0.582 | 0.651 | 0.643 | 0.549 | 0.724 | 0.585 | 0.625 | 0.582 | 0.590 | 0.583 | 0.680 | 0.537 | 0.659 | 0.035 | 0.060 |
| tumour_n4nyul | +subtype | False | 79 | 0.653 | 0.030 | 0.656 | 0.520 | 0.633 | 0.634 | 0.541 | 0.719 | 0.539 | 0.639 | 0.572 | 0.470 | 0.574 | 0.669 | 0.624 | 0.625 | 0.029 | 0.048 |
| radiomics2 | +subtype | False | 221 | 0.636 | 0.033 | 0.643 | 0.525 | 0.624 | 0.654 | 0.565 | 0.737 | 0.602 | 0.665 | 0.658 | 0.573 | 0.574 | 0.723 | 0.645 | 0.627 | 0.016 | 0.300 |
| radiomics2+kin16 | +subtype | False | 237 | 0.634 | 0.033 | 0.641 | 0.525 | 0.619 | 0.663 | 0.572 | 0.745 | 0.621 | 0.672 | 0.678 | 0.578 | 0.605 | 0.729 | 0.649 | 0.640 | 0.014 | 0.378 |
| tumour+peri | +subtype | False | 207 | 0.633 | 0.034 | 0.641 | 0.513 | 0.620 | 0.646 | 0.558 | 0.730 | 0.591 | 0.649 | 0.623 | 0.560 | 0.590 | 0.703 | 0.624 | 0.619 | 0.014 | 0.358 |

## Every feature set, per_subtype, no ComBat

| set | mode | combat | n_features | cv_auc | cv_auc_sd | oof_auc | oof_within_subtype | oof_within_cohort | val_auc | val_ci_lo | val_ci_hi | val_within_subtype | val_within_cohort | val_hrpos_her2neg | val_her2pos | val_tn | val_duke | val_ispy1 | val_ispy2 | oof_vs_lookup | oof_vs_lookup_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kin16 | per_subtype | False | 16 | 0.678 | 0.030 | 0.680 | 0.561 | 0.695 | 0.649 | 0.562 | 0.734 | 0.546 | 0.656 | 0.497 | 0.615 | 0.527 | 0.643 | 0.678 | 0.646 | 0.053 | 0.000 |
| vit_mid8 | per_subtype | False | 768 | 0.671 | 0.034 | 0.681 | 0.572 | 0.708 | 0.575 | 0.484 | 0.665 | 0.499 | 0.594 | 0.513 | 0.465 | 0.517 | 0.617 | 0.657 | 0.508 | 0.054 | 0.000 |
| vit_all | per_subtype | False | 768 | 0.671 | 0.039 | 0.679 | 0.568 | 0.702 | 0.568 | 0.475 | 0.652 | 0.473 | 0.593 | 0.480 | 0.457 | 0.481 | 0.669 | 0.616 | 0.494 | 0.052 | 0.000 |
| tumour_s9norm | per_subtype | False | 79 | 0.668 | 0.031 | 0.681 | 0.587 | 0.685 | 0.601 | 0.511 | 0.685 | 0.530 | 0.594 | 0.574 | 0.537 | 0.480 | 0.654 | 0.529 | 0.600 | 0.054 | 0.000 |
| volume_only | per_subtype | False | 5 | 0.667 | 0.028 | 0.664 | 0.509 | 0.667 | 0.640 | 0.553 | 0.725 | 0.562 | 0.629 | 0.673 | 0.507 | 0.505 | 0.597 | 0.624 | 0.665 | 0.037 | 0.000 |
| radiomics2+kin16 | per_subtype | False | 237 | 0.653 | 0.037 | 0.666 | 0.545 | 0.667 | 0.636 | 0.546 | 0.721 | 0.545 | 0.664 | 0.419 | 0.667 | 0.549 | 0.731 | 0.661 | 0.601 | 0.039 | 0.016 |
| radiomics2 | per_subtype | False | 221 | 0.652 | 0.040 | 0.665 | 0.537 | 0.671 | 0.632 | 0.542 | 0.717 | 0.547 | 0.655 | 0.434 | 0.680 | 0.526 | 0.746 | 0.620 | 0.600 | 0.038 | 0.018 |
| tumour_n4nyul | per_subtype | False | 79 | 0.650 | 0.034 | 0.661 | 0.534 | 0.654 | 0.583 | 0.488 | 0.679 | 0.488 | 0.576 | 0.515 | 0.523 | 0.425 | 0.654 | 0.479 | 0.593 | 0.034 | 0.012 |
| tumour+peri | per_subtype | False | 207 | 0.647 | 0.040 | 0.657 | 0.528 | 0.658 | 0.637 | 0.542 | 0.725 | 0.542 | 0.651 | 0.423 | 0.680 | 0.522 | 0.734 | 0.612 | 0.608 | 0.030 | 0.054 |
| combined | per_subtype | False | 1005 | 0.646 | 0.033 | 0.666 | 0.550 | 0.670 | 0.624 | 0.533 | 0.709 | 0.546 | 0.658 | 0.503 | 0.612 | 0.523 | 0.720 | 0.686 | 0.569 | 0.039 | 0.022 |

## normalisation

b - a on the same patients (positive = the change helped); OOF on all train patients, val on 177.

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| step-9 norm -> N4 + Nyul (image) | 0.585 | 0.532 | -0.053 | -0.076 | -0.030 | 0.000 | 0.572 | 0.559 | -0.013 | 0.668 |
| step-9 norm -> N4 + Nyul (+subtype) | 0.684 | 0.656 | -0.028 | -0.045 | -0.012 | 0.000 | 0.640 | 0.634 | -0.005 | 0.810 |

## peritumoral

b - a on the same patients (positive = the change helped); OOF on all train patients, val on 177.

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| tumour -> + rings (image) | 0.532 | 0.523 | -0.009 | -0.038 | 0.020 | 0.570 | 0.559 | 0.570 | 0.011 | 0.752 |
| tumour -> + rings (+subtype) | 0.656 | 0.641 | -0.015 | -0.033 | 0.003 | 0.110 | 0.634 | 0.646 | 0.011 | 0.650 |

## habitats

b - a on the same patients (positive = the change helped); OOF on all train patients, val on 177.

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| + rings -> + habitats (image) | 0.523 | 0.534 | 0.011 | -0.007 | 0.026 | 0.200 | 0.570 | 0.598 | 0.028 | 0.168 |
| + rings -> + habitats (+subtype) | 0.641 | 0.643 | 0.002 | -0.008 | 0.012 | 0.710 | 0.646 | 0.654 | 0.008 | 0.524 |

## vs step 9

b - a on the same patients (positive = the change helped); OOF on all train patients, val on 177.

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| kin16 (step 9 best) -> radiomics2 (image) | 0.528 | 0.534 | 0.005 | -0.036 | 0.045 | 0.752 | 0.607 | 0.598 | -0.009 | 0.836 |
| kin16 (step 9 best) -> combined (image) | 0.528 | 0.592 | 0.064 | 0.024 | 0.104 | 0.000 | 0.607 | 0.587 | -0.019 | 0.722 |
| kin16 (step 9 best) -> radiomics2 (+subtype) | 0.671 | 0.643 | -0.028 | -0.054 | -0.002 | 0.042 | 0.671 | 0.654 | -0.017 | 0.578 |
| kin16 (step 9 best) -> combined (+subtype) | 0.671 | 0.662 | -0.009 | -0.039 | 0.023 | 0.612 | 0.671 | 0.643 | -0.028 | 0.526 |

## all slices

b - a on the same patients (positive = the change helped); OOF on all train patients, val on 177.

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| ViT 8 mid slices (step 10) -> all slices (image) | 0.583 | 0.597 | 0.014 | -0.000 | 0.028 | 0.060 | 0.541 | 0.547 | 0.007 | 0.638 |
| ViT 8 mid slices (step 10) -> all slices (+subtype) | 0.686 | 0.694 | 0.008 | 0.000 | 0.015 | 0.048 | 0.634 | 0.630 | -0.004 | 0.632 |

## ViT + radiomics

b - a on the same patients (positive = the change helped); OOF on all train patients, val on 177.

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| radiomics2+kin16 -> + ViT (image) | 0.537 | 0.592 | 0.055 | 0.030 | 0.080 | 0.000 | 0.611 | 0.587 | -0.023 | 0.480 |
| radiomics2+kin16 -> + ViT (+subtype) | 0.641 | 0.662 | 0.021 | -0.000 | 0.042 | 0.056 | 0.663 | 0.643 | -0.019 | 0.482 |

## ComBat

b - a on the same patients (positive = the change helped); OOF on all train patients, val on 177.

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| radiomics2: no ComBat -> ComBat (image) | 0.534 | 0.585 | 0.051 | 0.025 | 0.076 | 0.000 | 0.598 | 0.599 | 0.001 | 0.980 |
| combined: no ComBat -> ComBat (image) | 0.592 | 0.616 | 0.024 | 0.004 | 0.043 | 0.020 | 0.587 | 0.612 | 0.024 | 0.356 |
| radiomics2: no ComBat -> ComBat (+subtype) | 0.643 | 0.640 | -0.003 | -0.020 | 0.013 | 0.724 | 0.654 | 0.641 | -0.013 | 0.598 |
| combined: no ComBat -> ComBat (+subtype) | 0.662 | 0.657 | -0.005 | -0.020 | 0.009 | 0.494 | 0.643 | 0.652 | 0.009 | 0.584 |

## adds to subtype

b - a on the same patients (positive = the change helped); OOF on all train patients, val on 177.

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| subtype lookup -> kin16 (+subtype) | 0.627 | 0.671 | 0.044 | 0.020 | 0.070 | 0.000 | 0.662 | 0.671 | 0.009 | 0.782 |
| subtype lookup -> kin16 (per_subtype) | 0.627 | 0.680 | 0.053 | 0.029 | 0.079 | 0.000 | 0.662 | 0.649 | -0.012 | 0.710 |
| subtype lookup -> radiomics2 (+subtype) | 0.627 | 0.643 | 0.016 | -0.017 | 0.049 | 0.300 | 0.662 | 0.654 | -0.008 | 0.912 |
| subtype lookup -> radiomics2 (per_subtype) | 0.627 | 0.665 | 0.038 | 0.009 | 0.067 | 0.018 | 0.662 | 0.632 | -0.030 | 0.558 |
| subtype lookup -> combined (+subtype) | 0.627 | 0.662 | 0.035 | -0.001 | 0.074 | 0.060 | 0.662 | 0.643 | -0.019 | 0.696 |
| subtype lookup -> combined (per_subtype) | 0.627 | 0.666 | 0.039 | 0.007 | 0.074 | 0.022 | 0.662 | 0.624 | -0.038 | 0.390 |
| subtype lookup -> vit_all (+subtype) | 0.627 | 0.694 | 0.067 | 0.035 | 0.097 | 0.000 | 0.662 | 0.630 | -0.032 | 0.372 |
| subtype lookup -> vit_all (per_subtype) | 0.627 | 0.679 | 0.052 | 0.023 | 0.081 | 0.000 | 0.662 | 0.568 | -0.094 | 0.016 |

## subtype-aware

b - a on the same patients (positive = the change helped); OOF on all train patients, val on 177.

| comparison | oof_auc_a | oof_auc_b | oof_diff | oof_ci_lo | oof_ci_hi | oof_p | val_auc_a | val_auc_b | val_diff | val_p |
|---|---|---|---|---|---|---|---|---|---|---|
| radiomics2: +subtype -> per_subtype | 0.643 | 0.665 | 0.022 | -0.001 | 0.044 | 0.054 | 0.654 | 0.632 | -0.022 | 0.512 |
| combined: +subtype -> per_subtype | 0.662 | 0.666 | 0.004 | -0.022 | 0.031 | 0.788 | 0.643 | 0.624 | -0.019 | 0.600 |


## Best configurations vs the team's models (val, paired DeLong vs the subtype lookup)

| model | n | pcr | auc | ci_lo | ci_hi | auprc | brier | ece | sens@90spec | ppv@90spec | npv@90spec | diff_vs_ref | delong_ci_lo | delong_ci_hi | delong_p | boot_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 LR (clinical + size) | 177 | 53 | 0.653 | 0.566 | 0.740 | 0.448 | 0.196 | 0.041 | 0.245 | 0.520 | 0.737 | -0.009 | -0.077 | 0.058 | 0.787 | 0.772 |
| subtype lookup | 177 | 53 | 0.662 | 0.579 | 0.745 | 0.411 | 0.198 | 0.061 | 0.000 |  | 0.701 |  |  |  |  |  |
| F2 fusion v1 (old cache) | 177 | 53 | 0.690 | 0.603 | 0.777 | 0.516 | 0.194 | 0.080 | 0.283 | 0.556 | 0.747 | 0.028 | -0.001 | 0.057 | 0.058 | 0.068 |
| step11: best image | 177 | 53 | 0.612 | 0.522 | 0.701 | 0.401 | 0.216 | 0.109 | 0.189 | 0.455 | 0.723 | -0.050 | -0.163 | 0.062 | 0.379 | 0.395 |
| step11: best +subtype | 177 | 53 | 0.630 | 0.540 | 0.720 | 0.416 | 0.206 | 0.073 | 0.226 | 0.500 | 0.732 | -0.032 | -0.107 | 0.043 | 0.401 | 0.382 |
| step11: best per_subtype | 177 | 53 | 0.647 | 0.557 | 0.737 | 0.439 | 0.204 | 0.107 | 0.264 | 0.538 | 0.742 | -0.015 | -0.083 | 0.052 | 0.659 | 0.663 |
