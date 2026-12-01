# Results

Small result files of every run: metrics, per-patient predictions, training curves and the exact configuration.
Model weights are not stored here (see the main README, section 3).

Each notebook writes to `results/<name>/`; the folder name is the person or track that ran it.

| folder | contents |
|---|---|
| [`vaib/`](vaib/) | **the main pipeline**, one folder per step, each with a `README.md` summary. Start here |
| [`A/`](A/) | team baselines: clinical models (B0, B1), radiomics + ComBat, ViT sweeps (B3), attention fusion (F2) |
| [`B/`](B/) | image-only ViT runs, including the step 5 fine-tuned MAE model (3 seeds and their ensemble) |
| [`C/`](C/) | concatenation fusion (F1) |

Inside a run folder:

| file | contents |
|---|---|
| `metrics.json` | final metrics of the run (AUC with confidence interval, per cohort) |
| `val_preds.csv` | predicted probability for every validation patient |
| `log.csv`, `train.log` | training curve and console log |
| `config_resolved.yaml` | exact configuration used |
