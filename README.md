# Predicting Response to Neoadjuvant Chemotherapy from Pre-treatment Breast DCE-MRI

**Course:** Topics in AI for Healthcare (2026)  
**Problem statement:** MNJ Institute of Oncology, project #11  
**Team:** Chinta Phani Rama Vaibhav (2025201067), Rohit Rao (2025201016)  
**Guides:** Prof. Bapi Raju, Prof. Vinod

---

## Contents

1. [Summary](#1-summary)
2. [Dataset](#2-dataset)
3. [Model checkpoints](#3-model-checkpoints)
4. [Main results](#4-main-results)
5. [Repository structure](#5-repository-structure)
6. [Pipeline: the notebooks in order](#6-pipeline-the-notebooks-in-order)
7. [How to reproduce](#7-how-to-reproduce)
8. [Documentation](#8-documentation)
9. [Acknowledgements and licence](#9-acknowledgements-and-licence)

---

## 1. Summary

Only about 30% of breast cancer patients who receive chemotherapy before surgery reach **pathologic complete
response (pCR)**, and today this is known only after months of treatment. This project asks whether the
**pre-treatment dynamic contrast-enhanced MRI (DCE-MRI)**, together with routine clinical data (age, menopausal
status, HR and HER2 receptor status), can predict pCR before treatment starts, and whether the image adds anything
beyond the receptor subtype.

The approach, in brief:

- **Data:** three public cohorts (I-SPY1, I-SPY2, Duke) from the BreastDCEDL release; 1,452 patients with a pCR label.
- **Reference:** the *subtype lookup* (each patient gets the pCR rate of their HR/HER2 subtype). Every model must beat it.
- **Methods compared:** clinical models; hand-crafted radiomics with ComBat scanner harmonisation; 2D deep
  networks (ViT, DINOv2, MAE, ResNet) and a Medical Slice Transformer; a **self-supervised (SimCLR) 3D CNN** on
  the tumour's kinetic maps; and a calibrated final model with a full trust, fairness and robustness report.
- **Evaluation:** 5 x repeated 5-fold cross-validation on 1,098 training patients, confirmation on 177 validation
  patients, paired DeLong tests against the reference. The 176 test patients are held out and never used for model
  selection.

## 2. Dataset

| item | details |
|---|---|
| Name | **BreastDCEDL** (Fridman et al., *Scientific Data*, 2026) |
| Link | **https://zenodo.org/records/18114231** |
| Licence | CC BY-NC 4.0, no login required |
| Size | 23.85 GB; 2,070 patients (I-SPY1 172, I-SPY2 982, Duke 916); 1,452 with a pCR label |
| Content | three DCE-MRI phases per patient (pre-contrast, early and late post-contrast), tumour masks / boxes, clinical data |
| Split used | the authors' split, frozen in [`data/splits/split_v1.csv`](data/splits/split_v1.csv): train 1,099 / validation 177 / test 176 labelled patients |

The image data is **not** stored in this repository. It is downloaded by the step 1 notebooks (or by
[`scripts/download_breastdcedl.py`](scripts/download_breastdcedl.py)); see [`datasets/BreastDCEDL/README.md`](datasets/BreastDCEDL/README.md).
Only the small metadata table and the frozen split are committed, under [`data/`](data/).

## 3. Model checkpoints

Trained model weights are too large for GitHub (about 330 MB per run) and are shared separately:

**Model checkpoints (Google Drive):** _link to be added_

| what | where it is produced |
|---|---|
| Self-supervised 3D encoder (`encoder_ssl.pt`) | step 13 notebook output |
| Fine-tuned ViT / DINOv2 runs (`best.pt`) | steps 5, 7 and 10 notebook outputs |
| Final calibrated model | step 15 notebook output |

## 4. Main results

Area under the ROC curve (AUC) for predicting pCR. Cross-validation on 1,098 training patients; validation on 177
held-out patients (95% CI about +/- 0.08).

| model | cross-validation AUC | validation AUC |
|---|---|---|
| Subtype lookup (reference) | 0.63 | 0.66 |
| Clinical model (logistic regression) | 0.70 | 0.65 |
| MRI only, best (self-supervised 3D CNN) | 0.58 | 0.62 |
| **Clinical + 3D MRI** | 0.68 | **0.71** |
| Clinical + tumour volume + 3D MRI | **0.71** | 0.67 |

Main findings:

- Self-supervised 3D pretraining beat the same network with random weights (validation 0.62 vs 0.55).
- Adding the 3D MRI score to clinical data raised validation AUC from 0.65 to 0.71 (p = 0.047); with tumour
  volume it added +0.016 in cross-validation (p = 0.03). The largest gain was in HER2+ patients (0.61 to 0.74).
- MRI alone stayed below the receptor subtype; 2D networks overfit and were near chance on the Duke cohort.
- ComBat removed the scanner signal (site recognisable at AUC 0.93-0.99 before, about 0.5 after) but did not
  improve prediction.
- **Limitation:** the validation gain was not confirmed by cross-validation, so the true benefit of the image is
  small and uncertain (roughly 0 to 0.06).

Detailed tables: [`results/`](results/) and [`docs/04_results/`](docs/04_results/).

## 5. Repository structure

```
MRI_chemo_response/
|
|-- README.md                  this file
|-- requirements.txt           Python dependencies (local machine)
|-- requirements-kaggle.txt    extra packages installed on top of the Kaggle image
|
|-- kaggle/                    NOTEBOOKS: the pipeline, run on Kaggle GPUs
|   |-- vaib/                    main pipeline, steps 0-18 (start here)
|   `-- *.ipynb                  earlier team baseline notebooks (00-15)
|
|-- src/                       SOURCE CODE (Python package, imported by the notebooks)
|   |-- data/                    loading MRI volumes, metadata, clinical encoding, augmentation
|   |-- models/                  ViT encoder, pooling, image + clinical fusion models
|   |-- baselines/               clinical-only and radiomics baselines
|   |-- vitonly/                 main pipeline modules (steps 4-18)
|   `-- train.py, evaluation.py, stats.py, ...
|
|-- scripts/                   command-line tools: download data, build caches, freeze the split
|-- configs/                   YAML training configurations
|-- data/                      metadata table and the frozen train / validation / test split
|-- datasets/BreastDCEDL/      where the raw dataset is downloaded (not in git)
|-- notebooks/                 exploratory data analysis
|-- results/                   metrics and predictions of every run (small files only)
|-- tests/                     automated tests (pytest, run on CPU with synthetic data)
`-- docs/                      project documentation
    |-- 01_planning/             plan, decisions log, ideas, team plans
    |-- 02_data/                 dataset facts, data problems found, preprocessing explained
    |-- 03_methods/              explanation of every pipeline step
    `-- 04_results/              results logs
```

Each folder has its own `README.md` describing its contents.

## 6. Pipeline: the notebooks in order

All notebooks are in [`kaggle/vaib/`](kaggle/vaib/) and run on Kaggle (Internet ON). Detailed run instructions:
[`kaggle/vaib/README.md`](kaggle/vaib/README.md).

| step | notebook | purpose | hardware |
|---|---|---|---|
| **A. Data** | | | |
| 0 | [`step0_demo_download_check`](kaggle/vaib/step0_demo_download_check.ipynb) | optional: inspect a 7-patient sample | CPU |
| 1a-1c | [`step1a`](kaggle/vaib/step1a_download_ispy1.ipynb), [`step1b`](kaggle/vaib/step1b_download_ispy2.ipynb), [`step1c`](kaggle/vaib/step1c_download_duke.ipynb) | download the three cohorts (md5-checked) | CPU |
| 2 | [`step2_build_cache_v2`](kaggle/vaib/step2_build_cache_v2.ipynb) | crop and resample each patient around the tumour | CPU |
| 3 | [`step3_input_diagnostics`](kaggle/vaib/step3_input_diagnostics.ipynb) | check intensity saturation, tumour size, field of view | CPU |
| **B. Image models** | | | |
| 4 | [`step4_probe_sweep`](kaggle/vaib/step4_probe_sweep.ipynb) | frozen ViT features: which normalisation and crop carry signal | GPU |
| 5 | [`step5_finetune_vit`](kaggle/vaib/step5_finetune_vit.ipynb) | fine-tune the image-only ViT (3 seeds) | GPU |
| 6 | [`step6_reproduce_akula_cache_v2`](kaggle/vaib/step6_reproduce_akula_cache_v2.ipynb) | reproduce the team baseline ViT on the new cache | GPU |
| 7 | [`step7_regularisation_and_fusion`](kaggle/vaib/step7_regularisation_and_fusion.ipynb) | regularisation, and fusion of image with clinical data | GPU |
| 8 | [`step8_statistics_loco_final_test`](kaggle/vaib/step8_statistics_loco_final_test.ipynb) | DeLong tests, calibration, leave-one-cohort-out | GPU |
| **C. Harmonisation and features** | | | |
| 9 | [`step9_features_combat_per_slice`](kaggle/vaib/step9_features_combat_per_slice.ipynb) | 2D / 3D / temporal tumour features with ComBat | CPU |
| 10 | [`step10_per_slice_vit_deep_combat`](kaggle/vaib/step10_per_slice_vit_deep_combat.ipynb) | per-slice normalisation for the ViT; ComBat on ViT features | GPU |
| 11 | [`step11_radiomics2_vit_fusion`](kaggle/vaib/step11_radiomics2_vit_fusion.ipynb) | improved radiomics (N4, peritumoral rings, habitats) fused with DINOv2 | GPU |
| 12 | [`step12_medical_slice_transformer`](kaggle/vaib/step12_medical_slice_transformer.ipynb) | Medical Slice Transformer over every tumour slice | GPU |
| **D. Final model** | | | |
| 13 | [`step13_ssl3d_subtype_stacking`](kaggle/vaib/step13_ssl3d_subtype_stacking.ipynb) | self-supervised (SimCLR) 3D CNN; subtype-aware stacking | GPU |
| 14 | [`step14_residual_3d_cnn`](kaggle/vaib/step14_residual_3d_cnn.ipynb) | 3D CNN fine-tuned on what the clinical model misses | GPU |
| 15 | [`step15_final_model_trust_report`](kaggle/vaib/step15_final_model_trust_report.ipynb) | final calibrated model and trust report | CPU |
| 16 | [`step16_foundation_model_benchmark`](kaggle/vaib/step16_foundation_model_benchmark.ipynb) | the BreastDCEDL paper's model, reproduced and compared | GPU |
| **E. Trust** | | | |
| 17 | [`step17_explainability_fairness_metrics`](kaggle/vaib/step17_explainability_fairness_metrics.ipynb) | explainability, fairness across groups, clinical metrics | CPU |
| 18 | [`step18_robustness_ood_uncertainty_policy`](kaggle/vaib/step18_robustness_ood_uncertainty_policy.ipynb) | robustness, out-of-distribution, uncertainty, decision policy | GPU |

[`all_in_one_pipeline.ipynb`](kaggle/vaib/all_in_one_pipeline.ipynb) runs steps 9 and 10 in a single notebook.

## 7. How to reproduce

### 7.1 Local machine (code checks, no GPU needed)

```bash
git clone <this repository>
cd MRI_chemo_response
pip install -r requirements.txt
python -m pytest -q tests                 # automated tests on synthetic data (CPU)
python scripts/make_split.py --check      # verifies the frozen split
```

### 7.2 Full run on Kaggle

1. Run the step 1 notebooks to download the dataset, and save each output as a Kaggle Dataset.
2. Run step 2 once per cohort to build the caches.
3. Run steps 3 to 18 in order, attaching the caches and the repository code (instructions in
   [`kaggle/vaib/README.md`](kaggle/vaib/README.md)). Each notebook has a `DEBUG` switch: run with `DEBUG = True`
   first (a few minutes), then with `DEBUG = False` for the full data.
4. Each notebook writes its tables to `results/<name>/<step>/RESULTS_<step>.md`.

### 7.3 Rules that keep the evaluation honest

- The split is frozen in `data/splits/split_v1.csv`. The code refuses to load the test split except for the
  single final evaluation.
- All model selection uses cross-validation on the training set; the validation set confirms.
- Harmonisation (ComBat) and feature scaling are fitted on training data only, inside every fold.

## 8. Documentation

| folder | contents |
|---|---|
| [`docs/01_planning/`](docs/01_planning/) | implementation plan, decisions log (D-xxx), ideas log, team plans |
| [`docs/02_data/`](docs/02_data/) | verified dataset facts, data problems found and how they were fixed, preprocessing explained |
| [`docs/03_methods/`](docs/03_methods/) | what each pipeline step does and why (steps 1-18) |
| [`docs/04_results/`](docs/04_results/) | results logs of the baselines and of steps 4-10 |

Start with [`docs/README.md`](docs/README.md).

## 9. Acknowledgements and licence

- Prof. Bapi Raju and Prof. Vinod, course instructors and project guides.
- The BreastDCEDL authors and the I-SPY1, I-SPY2 and Duke breast MRI study teams (via The Cancer Imaging Archive).
- Kaggle, for GPU compute.

Code licence: see [`LICENSE`](LICENSE). The dataset is licensed separately (CC BY-NC 4.0).
