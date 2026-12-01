# Data in the repository

Only small, fixed tables are committed here. The MRI images are downloaded separately (see the main README,
section 2) and are never stored in git.

| file | contents |
|---|---|
| [`metadata/BreastDCEDL_metadata_min_crop.csv`](metadata/BreastDCEDL_metadata_min_crop.csv) | one row per patient: cohort, pCR label, age, menopause, HR, HER2, tumour box |
| [`splits/split_v1.csv`](splits/split_v1.csv) | the frozen train / validation / test split (from the dataset authors) |
| [`splits/split_v1.meta.json`](splits/split_v1.meta.json) | counts and md5 checksum of the split |

Labelled patients: train 1,099, validation 177, test 176. The code refuses to load the test split except for the
single final evaluation.
