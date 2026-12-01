# Step 4: frozen-feature probe (2026-10-19)

Notebook: [`kaggle/vaib/step4_probe_sweep.ipynb`](../../../kaggle/vaib/step4_probe_sweep.ipynb).
Frozen MAE and DINOv2-base features, logistic-regression probe, 74 settings
(2 backbones × 9 normalisations × 2 crops × 2 poolings). Old uint8 v1 caches.
Settings are ranked by 5-fold CV AUC on the 1098 training patients; val = 177 patients.

| setting | CV AUC (train) | val AUC (95% CI) | within-cohort val |
|---|---|---|---|
| DINOv2 + `sub` + tumour crop + gap (best by CV) | **0.609** | 0.582 (0.49–0.67) | 0.553 |
| MAE + `sub` + tumour crop + cls | 0.601 | 0.542 | 0.515 |
| cohort one-hot only (the free AUC) | 0.552 | 0.544 | 0.500 |
| hand-crafted kinetic (16 features) | 0.531 | 0.615 (0.52–0.71) | 0.611 |

The kinetic features' 0.615 on val is not backed by CV (0.531, below cohort-only 0.552).

![Best CV AUC per normalisation and crop](cv_auc_by_normalisation.png)

## Files

- `probe_results.csv`: all 74 settings (CV AUC, val AUC + CI, per-cohort val AUC)
- `probe_val_preds.csv`: per-patient validation predictions for each setting
- `cv_auc_by_normalisation.png`: the plot above
