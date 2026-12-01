# Notebooks (run on Kaggle)

The experiments run as Jupyter notebooks on Kaggle GPUs. Each notebook installs the repository code, finds the
data attached as Kaggle Datasets, and writes its results to `results/<name>/`.

| folder | contents |
|---|---|
| [`vaib/`](vaib/) | **the main pipeline, steps 0-18.** Start here. Run instructions: [`vaib/README.md`](vaib/README.md) |
| this folder (`00`-`15`) | the earlier team baseline notebooks, listed below |

## Earlier team baseline notebooks

| notebook | purpose | hardware |
|---|---|---|
| `00_download_zenodo.py` | download the raw BreastDCEDL archives into Kaggle Datasets | CPU |
| `01_build_cache.ipynb` | build the slice caches for all cohorts | CPU |
| `02_radiomics.ipynb` | radiomics + ComBat + subtype baselines | CPU |
| `10_train.ipynb` | train and export one model (`python -m src.train --config <name>`) | GPU |
| `11_sweep.ipynb` | several training settings in one session | GPU |
| `12_backbones.ipynb` | DINOv2 and ResNet-18 backbones on the early post-contrast phase | GPU |
| `13_dinov2_ispy.ipynb` | DINOv2 on the I-SPY cohorts only, with regularisation | GPU |
| `14_v3_enhancement.ipynb` | native-resolution slices and relative-enhancement input | GPU |
| `15_3d.ipynb` | 3D information: slice attention, 2.5D input, 3D CNN | GPU |
| `_template.ipynb` | template for a new notebook | - |

## Generating the notebooks

The notebooks are generated from Python so that they stay consistent with each other:

```bash
python kaggle/make_notebooks.py        # the baseline notebooks in this folder
python kaggle/vaib/make_notebooks.py   # the main pipeline notebooks
```
