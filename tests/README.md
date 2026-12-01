# Automated tests

The tests run on a CPU with small synthetic MRI caches ([`synthetic_caches.py`](synthetic_caches.py)) and tiny
random networks, so no dataset download or GPU is needed.

```bash
pip install -r requirements.txt
python -m pytest -q tests
```

| test file | what it checks |
|---|---|
| `test_split_frozen.py`, `test_no_patient_leakage.py` | the split is unchanged and no patient appears in two splits |
| `test_build_cache.py`, `test_resample.py`, `test_rgb_uint8.py` | cache building, resampling, image conversion |
| `test_clinical_encoding.py`, `test_transforms.py` | clinical encoding fitted on train only; rigid augmentation |
| `test_fusion_shapes.py`, `test_backbones_input.py`, `test_3d_inputs.py` | model shapes and inputs |
| `test_train_smoke.py`, `test_cache_v2_training.py` | training end to end on a synthetic cache |
| `test_evaluation.py`, `test_baselines.py`, `test_radiomics_combat.py` | statistics, baselines, ComBat |
| `test_vitonly.py`, `test_features_combat.py` | main pipeline, steps 2-10 |
| `test_steps11_13.py`, `test_steps14_15.py`, `test_step16.py`, `test_steps17_18.py` | main pipeline, steps 11-18 |
