# Command-line scripts

Run from the repository root.

| script | purpose | example |
|---|---|---|
| [`download_breastdcedl.py`](download_breastdcedl.py) | download the full BreastDCEDL release from Zenodo, with resume and md5 checks | `python scripts/download_breastdcedl.py` |
| [`make_split.py`](make_split.py) | freeze the authors' train / validation / test split (already done; the output is committed) | `python scripts/make_split.py --check` |
| [`build_cache.py`](build_cache.py) | build the per-patient slice cache (uint8 RGB) from the raw archives | `python scripts/build_cache.py --cohort ispy1 --raw <folder> --out data/cache/cache_ispy1` |
| [`build_cache_v2.py`](build_cache_v2.py) | build the raw-intensity cache (format v2, used by the main pipeline) | see `--help` |
| [`extract_radiomics.py`](extract_radiomics.py) | compute radiomics features for every patient into one CSV | see `--help` |
