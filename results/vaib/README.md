# Results: `vaib` (ViT image-only pipeline)

Kaggle outputs of the notebooks in [`kaggle/vaib/`](../../kaggle/vaib/), one folder per step.
Each folder's `README.md` holds the full tables. All runs use 1098 train / 177 validation patients
(I-SPY1, I-SPY2, Duke). The test split is not used anywhere here.

| step | folder | notebook | what it tests | headline (val AUC, 177 patients) |
|---|---|---|---|---|
| 4 | [`step04_frozen_probe/`](step04_frozen_probe/) | `step4_probe_sweep` | frozen MAE / DINOv2 features + logistic probe, 74 settings | best by CV: DINOv2 + `sub` + tumour crop, CV 0.609, val 0.582 |
| 5 | [`../B/vo_base_mae_kinetic_tumor_*`](../B/) | `step5_finetune_vit` | fine-tuned MAE, `kinetic` norm, tumour crop, 3 seeds | ensemble 0.574 (0.47–0.67) |
| 9 | [`step09_handcrafted_features_combat/`](step09_handcrafted_features_combat/) | `step9_features_combat_per_slice` | 2D / 3D / temporal tumour features, ComBat, per-slice normalisation | best 0.673 (kinetic16 + ComBat + subtype); no variant beats the subtype lookup (0.662) significantly |
| 10 | [`step10_per_slice_vit_deep_combat/`](step10_per_slice_vit_deep_combat/) | `step10_per_slice_vit_deep_combat` | per-slice vs volume normalisation for the ViT; ComBat on ViT embeddings | fine-tuned DINOv2 ensembles 0.606–0.611; per-slice minus volume = 0.000 (p > 0.6) |

Step 5 stays in `results/B/` because the step 7 notebook looks for it at `results/*/vo_base_mae_kinetic_tumor_s*`.

## What each file is

| file | contents |
|---|---|
| `README.md` | summary tables written by the notebook |
| `results.csv`, `probe_results.csv` | one row per setting: CV AUC on train, val AUC with 95% CI, per-cohort AUC |
| `val_preds.csv`, `probe_val_preds.csv` | per-patient predicted probability on the validation set |
| `train_preds.csv` | per-patient predictions on the training set (shows overfitting) |
| `metrics.json` | final metrics of one training run |
| `log.csv`, `train.log` | per-epoch training curve and console log |
| `config_resolved.yaml` | exact configuration of the run |
| `features_*.csv` | extracted hand-crafted features, one row per patient |
| `harmonisation_check.csv` | how strongly features separate the cohorts before and after ComBat |

Not in git (too large; they stay in the Kaggle outputs): model checkpoints (`best.pt`, about 330 MB
each) and frozen-backbone feature arrays (`features_*.npz`).
