# Documentation

The documents are grouped in four numbered sections, in the order a reader needs them.

## 01_planning: what we set out to build, and why

| document | contents |
|---|---|
| [`IMPLEMENTATION_PLAN_FINAL.md`](01_planning/IMPLEMENTATION_PLAN_FINAL.md) | the original implementation plan: models, evaluation protocol, schedule |
| [`DECISIONS.md`](01_planning/DECISIONS.md) | decisions log; every design choice with its reason, cited in the code as D-xxx |
| [`ideas.md`](01_planning/ideas.md) | ideas discussed, which were tried, and the outcome of each |
| [`team/`](01_planning/team/) | the team overview and the per-person work plans from the start of the project |

## 02_data: the dataset and its preparation

| document | contents |
|---|---|
| [`data_availability.md`](02_data/data_availability.md) | verified facts about BreastDCEDL: cohorts, labels, clinical variables, files |
| [`challenges.md`](02_data/challenges.md) | problems found in the data (box offsets, missing phases, saturation) and how each was fixed |
| [`explanation.md`](02_data/explanation.md) | how the MRI is preprocessed and what the model actually receives |

## 03_methods: the pipeline, step by step

| document | steps | contents |
|---|---|---|
| [`EXPLAINED.md`](03_methods/EXPLAINED.md) | 1-8 | the dataset from A to Z, and why the first image-only model failed |
| [`EXPLAIN_STEPS_9_TO_13.md`](03_methods/EXPLAIN_STEPS_9_TO_13.md) | 9-13 | what was done in steps 9-13, why, and what was found (summary for the guides) |
| [`STEPS_11_13.md`](03_methods/STEPS_11_13.md) | 11-13 | design of radiomics 2.0, the Medical Slice Transformer, and self-supervised 3D learning |
| [`STEPS_14_15.md`](03_methods/STEPS_14_15.md) | 14-15 | the residual 3D CNN and the final calibrated model with its trust report |
| [`STEPS_17_18.md`](03_methods/STEPS_17_18.md) | 17-18 | explainability, fairness, robustness, uncertainty and the decision policy |

## 04_results: results logs

| document | contents |
|---|---|
| [`results_log.md`](04_results/results_log.md) | baselines and the first models (clinical, radiomics, ViT, fusion), up to 2026-10-28 |
| [`steps_4_to_10_results.md`](04_results/steps_4_to_10_results.md) | frozen probe, fine-tuned ViT, ComBat and per-slice normalisation (steps 4-10) |

The raw numbers behind these documents (metrics, predictions per patient) are in [`../results/`](../results/).
