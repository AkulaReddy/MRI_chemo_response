# Steps 11-13: three new pipelines for pCR prediction, and why each one

Branch `vaib/steps-11-13`, 2026-11-04. Data: BreastDCEDL only (I-SPY1, I-SPY2, Duke; pre-treatment DCE-MRI,
3 phases, frozen train / val split; the test split is never touched). Notebooks: `kaggle/vaib/step11_*.ipynb`,
`step12_*.ipynb`, `step13_*.ipynb`. Code: `src/vitonly/` (`roi.py`, `rcv.py`, `radiomics2.py`, `slice_embed.py`,
`step11.py`, `mst.py`, `ssl3d.py`, `stacking.py`).

| step | notebook | what it is | hardware / time (estimate) |
|---|---|---|---|
| **11** | `step11_radiomics2_vit_fusion` | **steps 9 + 10 fixed and combined**: better normalisation, cleaner tumour mask, peritumoral rings, habitats, ViT on every slice, all fused | GPU T4, ~1-1.5 h |
| **12** | `step12_medical_slice_transformer` | **Medical Slice Transformer**: a small transformer learns how to combine the frozen DINOv2 embeddings of every tumour slice | GPU T4, ~45-75 min |
| **13** | `step13_ssl3d_subtype_stacking` | **self-supervised 3D encoder** (SimCLR, uses unlabelled patients too) + **subtype-aware stacking** of clinical data, tumour volume and every image model | GPU T4, ~1-1.5 h |

All three share one evaluation (section 5), so their numbers are directly comparable.

---

## 1. Where steps 9 and 10 left us

| model | val AUC | note |
|---|---|---|
| subtype lookup (HR/HER2, 3 rows) | **0.662** | the number to beat |
| step 9 best: kinetic16 + subtype + ComBat | 0.673-0.674 | +0.011 over the lookup, p 0.70 |
| step 9 image only (any feature set) | 0.53-0.61 | |
| step 10 best: fine-tuned DINOv2 (2 seeds) | 0.611 | Duke 0.49-0.52 |
| step 10 frozen ViT probe | 0.51-0.59 | barely above the cohort one-hot (0.544) |
| team: F2 attention fusion (clinical + image) | 0.690 | |
| team: radiomics + subtype (Akula) | 0.70 | |

### Did we already try "radiomics from pre-treatment DCE-MRI" (literature range 0.57-0.79)?
Yes, twice: Akula's radiomics baseline (`results/A/radiomics_1028-1414`: 0.625-0.631 alone, 0.70 with subtype) and
step 9 (2D / 3D / temporal hand-crafted features, 64 configurations: 0.53-0.61 alone, 0.674 with subtype). Both
sit at the low end of the published range, which is what multi-centre data usually gives. The published highs
mostly come from single centres or add treatment / pathology data. The MAMA-MIA challenge (MICCAI 2025, trained
on the same three cohorts, tested in European hospitals) found pre-treatment image-only pCR prediction near
chance (balanced accuracy 0.50-0.56).

### What went wrong in steps 9 and 10 (the six problems these pipelines address)
1. **Normalisation.** Step 9 divided intensities by one number per patient. That leaves the coil's smooth
   brightness gradient (bias field) and the scanner-to-scanner histogram differences in the features.
2. **Tumour region.** The ROI was the raw PE >= 0.7 threshold inside the box. It keeps specks of enhancing
   parenchyma and vessels, and Duke only has boxes, so there was no comparable mask or volume across cohorts.
3. **Only the tumour was described.** The tissue around it (peritumoral) and the sub-regions inside it
   (heterogeneity) were ignored, although both are linked to response in the literature.
4. **The ViT saw too little and learned too little.** It got 8 central 2D slices (the tumour edge and most of the
   3D extent dropped), RGB-fused to 8 bits, with plain averaging. Fine-tuning barely learned (best epoch 1-2,
   train AUC 0.64).
5. **Fusion of ViT + hand-crafted never ran** (the step-9 output was not attached to step 10).
6. **Evaluation noise.** Ranking used one 5-fold CV, and the confirmation used 177 val patients (95% CI +-0.08),
   so most differences between settings could not be told apart. Also, the question that matters (does the image
   add anything to the subtype?) was tested on those 177 patients only.

Also tested and dropped: per-slice normalisation (no gain in step 9 or 10; worse for 3D features). Steps 11-13 use
the volume reference everywhere.

---

## 2. Step 11: steps 9 + 10, fixed and combined

**Idea.** Keep the parts of steps 9 and 10 that carried signal (kinetic features, DINOv2 with the `sub` input), and
fix each weakness. Each fix is scored against exactly what it replaces, on the same patients, so each one can be
defended on its own.

| problem | fix | why this fix (evidence) | ablation in the notebook |
|---|---|---|---|
| 1 normalisation | **N4 bias-field correction + Nyul piecewise-linear histogram standardisation** | In a breast-MRI pCR radiomics study, bias-field correction + piecewise-linear histogram normalisation reduced scanner effects more than the other methods tested (arXiv 2406.01736, Eur J Radiol 2025) | `tumour_s9norm` -> `tumour_n4nyul` (same features, same mask) |
| 2 tumour region | **one cleaned mask rule for every cohort** (PE >= 0.7, largest components, holes filled); tumour volume from it | same rule everywhere, so the mask cannot reveal the cohort; Dice with the I-SPY masks is reported as a quality check | Dice table; `volume_only` set |
| 3 peritumoral | **rings 0-3, 3-6, 6-9, 9-12 mm** around the tumour (in-plane) | Braman et al. 2017 (pre-treatment DCE-MRI): intra + peritumoral features, AUC 0.74 on an independent test set; non-pCR had more peritumoral heterogeneity in HR+/HER2- | `tumour_n4nyul` -> `tumour+peri` |
| 3 heterogeneity | **habitats**: tumour voxels split by BI-RADS curve type (persistent / plateau / washout) x enhancement (moderate / strong) + non-enhancing core; fractions, entropy, rim vs core, fragmentation | DCE habitat imaging separated pCR from non-pCR with external validation (two-centre study); thresholds are fixed, published values, so nothing is fitted and nothing can leak | `tumour+peri` -> `radiomics2` |
| 4 ViT input | **every tumour slice** (up to 32), weighted by its tumour area; `sub` input (log pre / wash-in / wash-out) | the edge slices carry the peritumoral signal; `sub` was the best CV setting of the 74-setting probe (0.609) | `vit_mid8` (step 10 style) -> `vit_all` |
| 5 fusion | **radiomics + kinetic + ViT in one model**; the ViT reduced to 32 whitened PCA components inside each fold so 768 columns cannot drown ~240 radiomics columns | the step-10 fusion never ran | `radiomics2+kin16` -> `combined` |
| 6 evaluation | repeated nested CV, OOF on all train patients (section 5) | | all rows |

Each feature set is scored in three **subtype modes** (image only, + subtype one-hot, one model per subtype) and
with / without **ComBat** (batch = acquisition protocol, fitted inside every fold; step 9 found protocol slightly
better than cohort).

**Why N4 + Nyul is done this way.** N4 estimates one smooth field per patient on the pre-contrast slab and divides
it out of all three phases. Using the same field for every phase keeps the contrast uptake, and PE / SER (ratios of
phases) are not changed at all. Nyul maps each patient's pre-contrast percentiles (1, 10, ..., 90, 99) onto a
standard scale learned on the **training** patients. The same mapping is applied to the early and late phases,
because normalising each phase separately erases the enhancement (step 10's `per_phase` / `slice_phase` rows).
N4 is applied to the radiomics only. For the ViT input we keep the `sub` normalisation, because N4 slightly hurt
deep models on BreastDCEDL in a 2025 HER2 study (arXiv 2510.13897).

**Defence if the AUC does not move.** Each row then answers a concrete question with a paired test on ~1,100
patients ("N4 + Nyul did not change the predictive value; peritumoral rings added +x"), which is a result in
itself. In particular, if harmonised, cleaner features still do not beat the subtype, the limit is the signal in
pre-treatment images, not our preprocessing. That agrees with the MAMA-MIA challenge's conclusion.

---

## 3. Step 12: Medical Slice Transformer (MST)

**Problem it addresses.** Step 10's two ViT routes both failed. The frozen probe averaged 8 slices, and end-to-end
fine-tuning of DINOv2 on 2D slices barely learned while costing ~12 GPU-minutes per run.

**Idea.** The Medical Slice Transformer (Mueller-Franzes et al., Sci Rep 2025) uses a 2D DINOv2 per slice and a
**single transformer layer** that learns which slices matter and how they relate. On 651 breast MRIs it beat a 3D
ResNet (AUC 0.94 vs 0.91, P = 0.02, diagnosis task) and gave sharper saliency maps. We keep DINOv2 **frozen**
(embeddings computed once) and train only the slice-aggregation model. It has far fewer parameters than a
fine-tuned ViT, so it is harder to overfit 1,100 patients, and fast enough to cross-validate 15 times per variant.

**Design choices and why.**
- **Every tumour slice is a token**, carrying its relative position in the tumour and its tumour area (from our
  cleaned mask): the model knows which slice is central and which is a thin edge.
- **Augmentation with a frozen backbone:** 4 augmented views per slice are embedded in advance (crop scale, flips,
  rotations, intensity), and training picks a random view per slice, drops 20% of the slices and adds token noise.
- **Auxiliary HR / HER2 heads** (multi-task, weight 0.3). Subtype is the strongest known pCR predictor, so asking
  the slice representation to also encode receptor status is a cheap regulariser. The MAMA-MIA organisers name
  multi-task learning as the most promising missing direction.
- **Early stopping on an inner 15% split** of each training fold. The outer test fold is never used to choose the
  epoch (step 10 reported the best epoch on val, which is optimistic).

**Variants (each pair isolates one choice):** `mean` (= step 10's averaging, but all slices and trainable) ->
`attn_mil` (learned slice weights, saved and plotted) -> `mst` (transformer); `mst_noaux` (no auxiliary heads);
`mst_subtype` (subtype fed to the head: a subtype-aware deep model).

**Defence if the AUC does not move.** We will have tested, against the same baseline, whether attention over
slices adds anything to averaging. A null result supports the view that the information in these pre-treatment
images is mostly captured by simple tumour statistics, not by architecture.

---

## 4. Step 13: self-supervised 3D encoder + subtype-aware stacking

### 4a. SimCLR pretraining of a 3D CNN
**Problem it addresses.** Every image model so far started from natural-image weights (ImageNet, DINOv2, MAE)
and saw 2D slices. A 3D tumour has structure those weights never saw, and ~1,100 pCR labels are too few to learn
3D filters with supervision.

**Idea.** Self-supervised learning uses the **images without labels**. SimCLR (Chen et al. 2020) trains the encoder
so that two random augmentations of the same tumour get similar embeddings and different tumours get different
ones. The pool is every cached train and val patient, **including the Duke patients that have no pCR label** (they
are part of BreastDCEDL; the test split is never used). More Duke images matter because every model so far is at
chance on Duke. The MAMA-MIA challenge winner used 3D SimCLR on lesion-centred volumes.

**Design.** Input: a 16-slice x 96 x 96 tumour-centred patch (`sub` channels). Encoder: a 4-stage 3D ResNet
(~5M parameters). Evaluation: the standard **linear probe** (frozen encoder -> logistic regression, repeated CV),
**against the same architecture with random weights**, so any gain is due to the pretraining.

### 4b. Subtype-aware stacking
**Problem it addresses.** The project's central question is whether the image adds anything to the clinical data.
Steps 9-11 answered it with each model's own way of using the subtype, on 177 val patients.

**Idea.** Stacking.
- **Level 1:** the out-of-fold score of every image model (step 11 radiomics / combined / ViT, step 12 MST,
  step 13a SSL), the step-9 kinetic score, and the tumour volume from our mask. A patient's own label never reaches
  their own score.
- **Level 2:** logistic regression on age, menopause, race, HR, HER2 + volume + the image scores. Inputs are added
  one at a time, so each paired comparison answers one question (does volume add to clinical? radiomics? the MST?
  the SSL encoder?).
- **Subtype awareness:** an image x subtype interaction lets each image score have its own slope per subtype;
  `per_subtype` fits a separate level-2 model per subtype. This matters because the image signal differs by
  subtype (Braman 2017: receptor-specific models did better; I-SPY2 subtype-specific models 0.68-0.74; ours: HER2+
  at chance in step 9).

**Why stacking over one big model.** Every multi-centre pCR model that held up externally combined imaging with
clinical data (e.g. ClinRAG-GRAPH 2026: 0.82 internal, 0.77 / 0.71 on two external sets). Our own best so far is
also a clinical + image fusion (F2, 0.690). Stacking is the cleanest version of that idea: each image model is
trained once, on its own; the combination is a small, explainable model; and every added input is tested paired.

**Defence if the AUC does not move.** "Adding pre-treatment imaging to clinical variables does not significantly
improve pCR prediction on BreastDCEDL (paired OOF test on ~1,100 patients)" is a well-founded, publishable
negative result, consistent with MAMA-MIA, and far stronger than the 177-patient tests of steps 9-10.

---

## 5. The shared evaluation (`src/vitonly/rcv.py`): why the numbers are more trustworthy

| | steps 9-10 | steps 11-13 |
|---|---|---|
| ranking | one 5-fold CV on train | **5 x repeated 5-fold CV** (3 x for the MST) |
| regularisation strength | tuned on the scoring folds (optimistic) | **tuned by an inner 3-fold CV inside each outer fold** (nested) |
| main reported number | val AUC, 177 patients, CI +-0.08 | **out-of-fold AUC on all ~1,100 train patients**, plus val |
| "does the image add to subtype?" | paired test on 177 val patients | **paired test on ~1,100 OOF patients** and on val |
| subgroups | per cohort (val) | **per subtype and per cohort**, OOF and val |
| harmonisation / scaling / PCA | fitted on all train | fitted **inside each fold** |

Columns in every `results.csv`: `cv_auc` (rank by this), `oof_auc`, `oof_within_subtype` (mean AUC within HR+/HER2-,
HER2+, TN: the image's value beyond subtype), `oof_within_cohort`, `val_auc` (+ CI), per-subtype / per-cohort val
AUCs, and `oof_vs_lookup` (paired difference to the subtype lookup on all train patients). Every `comparisons.csv`
row is a paired test (b - a) on the same patients, on OOF and val.

---

## 6. How to run on Kaggle

1. **Code:** upload the new `mnj-code-vaib.zip` (next to the repo folder) as a **new version** of the
   `mnj-code-vaib` Dataset. The new notebooks check for the steps 11-13 code and stop with a clear message if
   the attached version is older.
2. **Caches:** attach the three caches as before. Raw `mnj-cache2-*` caches are best (nothing clipped); the
   uint8 caches work, but enhancement above the 99.5th percentile is lost (this affects PE / SER and the
   habitats).
3. **Order:** run steps 11 and 12 (independent; in parallel is fine), then step 13 with their outputs attached
   (+ Add Input -> Your Work -> Notebooks). Step 13 also runs alone and then stacks what it computes itself.
4. Each notebook: first `DEBUG = True` (minutes), then `DEBUG = False` + Save Version -> Save & Run All
   (Commit). Accelerator GPU T4 x2, Internet ON.
5. **Outputs:** `results/<PERSON>/step1x/RESULTS_step1x.md` (tables ready to paste), plus `results.csv`,
   `comparisons.csv`, OOF / val predictions, plots, and `stack_inputs.csv` (the hand-over to step 13).

Checked locally (2026-11-04): all three notebooks executed cell by cell with `DEBUG = True` on synthetic caches
of all three cohorts (uint8 and raw formats), with a tiny random DINOv2. `tests/test_steps11_13.py` covers the new
modules. Not checked: the real-data run times and results.

---

## 7. What to report

1. The **step 11 ablation table** (`comparisons.csv`): one line per fix, paired on ~1,100 patients.
2. The **best model per pipeline** vs the subtype lookup, B1 and F2 (`comparison_vs_team.csv`), overall,
   within subtype and per cohort, especially Duke.
3. The **step 13 stacking ladder**: clinical -> + volume -> + each image model -> all -> subtype-aware. Whether the
   image adds to clinical data is the main finding, positive or negative.
4. Context: on these cohorts the MAMA-MIA challenge found pre-treatment image-only pCR prediction near chance in
   external hospitals, so ~0.70 with clinical data is in line with the state of the art for this setting.

## 8. Limitations
- Masks are rule-based (the I-SPY masks are themselves threshold masks; Duke has boxes), not expert outlines.
- The caches keep the tumour slices +-2, so peritumoral rings are in-plane only, and the contralateral breast
  (background parenchymal enhancement) is not available in BreastDCEDL's tumour-centred crops.
- Only 3 DCE phases are shipped, so kinetic curves are 3-point (PE, SER, wash-in / wash-out), not fitted.
- All numbers are internal (train / val of the same three cohorts). Leave-one-cohort-out (step 8) is the
  external-validity check to repeat on the final choice.

## References
- Braman et al., Intratumoral and peritumoral radiomics for the pretreatment prediction of pCR, Breast Cancer Res 2017
- Intensity normalization techniques and their effect on breast MRI radiomics (arXiv 2406.01736; Eur J Radiol 2025)
- Dual-attention ResNet vs transformers for HER2 on BreastDCEDL: normalisation benchmark (arXiv 2510.13897)
- Mueller-Franzes et al., Medical slice transformer with DINOv2, Sci Rep 2025 (arXiv 2411.15802)
- Garrucho et al., The MAMA-MIA challenge (arXiv 2603.01250) and dataset (Sci Data 2025)
- Chen et al., A simple framework for contrastive learning (SimCLR), ICML 2020
- Ilse et al., Attention-based deep multiple instance learning, ICML 2018
- Johnson et al., ComBat, Biostatistics 2007
- Nyul et al., New variants of a method of MRI scale standardization, IEEE TMI 2000
- Tustison et al., N4ITK: improved N3 bias correction, IEEE TMI 2010
- ClinRAG-GRAPH (arXiv 2607.00798); I-SPY2 subtype-specific FTV models (npj Breast Cancer 2020 and later)
- Fridman et al., BreastDCEDL (arXiv 2506.12190)
