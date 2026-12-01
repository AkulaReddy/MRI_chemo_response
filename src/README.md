# Source code

The Python package used by every notebook and script. Import it from the repository root, for example
`from src.vitonly import probe` or `python -m src.train --config f2_attn`.

## Package layout

| module | role |
|---|---|
| **Data** | |
| [`data/metadata.py`](data/metadata.py) | load the BreastDCEDL metadata, check its md5, apply the frozen split |
| [`data/nifti_io.py`](data/nifti_io.py) | read the NIfTI MRI volumes |
| [`data/resample.py`](data/resample.py) | resample to a fixed physical grid around the tumour |
| [`data/rgb_slices.py`](data/rgb_slices.py) | three DCE phases to RGB slices |
| [`data/clinical.py`](data/clinical.py) | encode the clinical variables (fitted on train only) |
| [`data/datasets.py`](data/datasets.py) | patient-level bags of slices for training |
| [`data/transforms.py`](data/transforms.py) | augmentation and normalisation on the GPU |
| **Models and training** | |
| [`models/vit_encoder.py`](models/vit_encoder.py) | ViT-B/16 slice encoder |
| [`models/backbones.py`](models/backbones.py) | other slice encoders (DINOv2, ResNet) and the factory |
| [`models/pooling.py`](models/pooling.py) | slice to patient aggregation (mean, attention-MIL) |
| [`models/fusion.py`](models/fusion.py) | image-only (B3), concatenation (F1) and attention fusion (F2) models |
| [`losses.py`](losses.py) | BCE + focal loss, auxiliary HR/HER2 heads |
| [`train.py`](train.py) | config-driven training and export |
| [`predict_run.py`](predict_run.py) | score a trained run on chosen cohorts and splits |
| [`config.py`](config.py) | YAML configs with inheritance |
| **Evaluation and statistics** | |
| [`evaluation.py`](evaluation.py) | DeLong test, operating points, calibration, subgroup AUCs |
| [`stats.py`](stats.py) | patient-level metrics used during training |
| [`combat.py`](combat.py) | ComBat harmonisation across scanners (fitted on train only) |
| [`radiomics.py`](radiomics.py) | hand-made tumour features from one cache file |
| [`baselines/`](baselines/) | clinical-only (B0, B1) and radiomics baselines |

## `vitonly/`: modules of the main pipeline (steps 4-18)

| module | step | role |
|---|---|---|
| `slabs.py`, `data.py`, `norms.py` | 2-5 | read the tumour region from either cache format; normalisations and crops for the ViT |
| `diagnostics.py` | 3 | input checks: saturation, tumour size in the crop |
| `backbones.py`, `probe.py` | 4 | ViT backbones behind one interface; frozen-feature probe |
| `model.py`, `finetune.py` | 5-7 | image-only and fusion models; fine-tuning |
| `kinetics.py`, `radiomics.py`, `features.py`, `combat.py` | 9-10 | kinetic, 2D, 3D and temporal features; ComBat |
| `roi.py`, `radiomics2.py`, `slice_embed.py`, `rcv.py`, `step11.py` | 11 | tumour mask rule, radiomics 2.0, slice embeddings, repeated nested cross-validation |
| `mst.py` | 12 | Medical Slice Transformer |
| `ssl3d.py`, `stacking.py` | 13 | self-supervised (SimCLR) 3D CNN; subtype-aware stacking |
| `resid3d.py` | 14 | residual 3D CNN with a protocol-adversarial head |
| `trust.py` | 15 | final calibrated model and trust report |
| `fm_zoo.py`, `fm_bench.py` | 16 | foundation-model encoders and benchmark |
| `design.py`, `imgprobe.py`, `explain17.py` | 17 | explainability, fairness, clinical metrics |
| `robust18.py` | 18 | robustness, out-of-distribution detection, uncertainty, decision policy |
