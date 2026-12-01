# Steps 9 → 13: what we did, why, and what we found

For explaining the work to the professor. Data: BreastDCEDL only (I-SPY1, I-SPY2, Duke; pre-treatment DCE-MRI;
1,098 train / 177 val labelled patients; the test split is never used). Target: pCR.
Results below are the real Kaggle runs of 2026-11-04 (steps 11, 12 and 13).

---

## 0. The one-paragraph story

Steps 9 and 10 tried to beat the clinical baseline (subtype lookup, val AUC 0.662) with hand-crafted radiomics and
with a ViT, and neither did. Before building something bigger, we asked *why*: we found six concrete weaknesses in
how steps 9 and 10 were built and evaluated. Step 11 fixes each weakness and tests each fix against the thing it
replaces, so every choice has its own evidence. Step 12 and 13 then try two newer ideas from the literature (a
slice transformer; self-supervised 3D pretraining + stacking). The answer that comes out, consistently across all
of them: **images alone are weak (AUC ≈ 0.55–0.60); almost all predictive power is subtype + clinical data; images
add a small but statistically real +0.02 on top.** The best out-of-fold AUC is 0.712.

---

## 1. Where steps 9 and 10 stood

| model | val AUC |
|---|---|
| subtype lookup (HR/HER2, 3 rows) | 0.662 ← the number to beat |
| step 9 best (kinetic16 + subtype + ComBat) | 0.673 (p = 0.70 vs lookup: not significant) |
| step 9 image only (64 configurations) | 0.53–0.61 |
| step 10 best (fine-tuned DINOv2) | 0.611 |
| step 10 frozen ViT probe | 0.51–0.59 |
| team F2 fusion (clinical + image) | 0.690 |

### The six weaknesses we found (this is what "improvement on 9 and 10" means)

| # | weakness in step 9 / 10 | why it matters |
|---|---|---|
| 1 | **Normalisation:** one scalar per patient | leaves the coil's smooth brightness gradient (bias field) and scanner-to-scanner intensity differences inside the features |
| 2 | **Tumour mask:** raw PE ≥ 0.7 threshold | keeps specks (vessels, parenchyma); Duke only has boxes, so no comparable mask or volume across cohorts |
| 3 | **Only the tumour inside was described** | tissue around the tumour (peritumoral) and heterogeneity inside it are both linked to response in the literature |
| 4 | **ViT saw too little:** 8 central 2D slices, plain average | tumour edge slices (where the peritumoral signal is) and most of the 3D extent were discarded |
| 5 | **Fusion never ran** | step 10's ViT features and step 9's radiomics were never combined |
| 6 | **Noisy evaluation** | one 5-fold CV for ranking; 177 val patients (95% CI ±0.08) for decisions. Most differences between settings could not be told apart |

---

## 2. Step 11: steps 9 + 10, fixed and combined

**Method:** one fix per weakness, each scored *paired on the same patients* against exactly what it replaces.

### Fix 6 first, because it makes everything else trustworthy
- **5 × repeated 5-fold CV**, regularisation chosen by an **inner** CV (nested), so the main number is the
  **out-of-fold (OOF) AUC on all ~1,100 train patients**, not just 177 val patients.
- ComBat, scaling and PCA are fitted **inside each fold**; no leakage.
- Every comparison is a paired bootstrap test with a CI and p-value.
- *Why defensible:* the val set can only detect differences of ~0.08; the OOF set detects ~0.02.

### The fixes and what actually happened

| weakness | fix | the question asked | result (OOF, paired) | verdict |
|---|---|---|---|---|
| 1 | N4 bias-field correction + Nyúl histogram standardisation | does proper MRI normalisation help? | image **−0.053** (p < 0.001); +subtype −0.028 (p < 0.001) | **hurt**, so dropped |
| 2 | one cleaned mask rule for all cohorts | is it comparable to the shipped masks? | Dice with the I-SPY masks 0.486 vs 0.492 for the step-9 mask | **equivalent**, but now the same rule for Duke, and gives tumour volume |
| 3a | peritumoral rings 0–3 … 9–12 mm | do the surroundings add information? | −0.009 (p = 0.57); +subtype −0.015 (p = 0.11) | **no gain** |
| 3b | habitats (curve type × enhancement) | does intratumoral heterogeneity add? | +0.011 (p = 0.20); +subtype +0.002 (p = 0.71) | **no gain** |
| 4 | ViT on all slices, area-weighted (vs 8 mid slices) | does seeing the whole tumour help? | image +0.014 (p = 0.06); +subtype **+0.008 (p = 0.048)** | **small real gain** |
| 5 | radiomics + kinetic + ViT in one model | does fusion beat each part? | `combined` +subtype 0.662 is *below* `vit_all` +subtype 0.694 | **no gain** (too many weak columns) |
| – | ComBat (protocol batches) | does harmonisation help? | image-only **+0.024 to +0.051 (p ≤ 0.02)**; +subtype −0.003/−0.005 | helps without subtype, not with it |

### Step 11's headline numbers

| model | OOF AUC | val AUC |
|---|---|---|
| subtype lookup | 0.627 | 0.662 |
| best image-only (`vit_all`) | 0.597 | 0.547 |
| `volume_only` + subtype (5 features) | 0.686 | 0.655 |
| `vit_all` + subtype (best) | **0.694** | 0.630 |

### How to defend step 11 when the AUC did not go up
1. *"Is step 11 an improvement on 9 and 10?"* **Yes, in method and in knowledge, not in raw AUC.** Rigour: nested,
   repeated CV on 1,100 patients instead of one CV + 177. Coverage: whole tumour, one mask rule for all cohorts,
   periphery, habitats, fusion. Each of the six weaknesses is now tested and answered.
2. *"Why did N4 + Nyúl hurt?"* We only know that it did (−0.05, p < 0.001, a large and reliable effect). A
   plausible explanation (a hypothesis, not tested) is that on tumour-centred crops the signal that predicts
   response is partly in absolute scanner/protocol-linked intensity, which is itself correlated with cohort and
   subtype; standardising it removes some of that. Either way, it is a finding from a controlled comparison: the
   same features and mask, only the normalisation changed.
3. *"Why do rings and habitats not help?"* The paired tests say the information is not there in a form these
   features capture on 3-phase data. This matches the MAMA-MIA challenge (same cohorts, tested externally):
   pre-treatment image-only pCR prediction is near chance (balanced accuracy 0.50–0.56).
4. *"What is the value of a negative result?"* It stops us from claiming that harmonisation or periphery features
   help, and it tells us where the ceiling is.

---

## 3. Step 12: Medical Slice Transformer

**Problem:** step 10's two ViT routes both failed. The frozen probe averaged 8 slices; fine-tuning DINOv2 barely
learned (best epoch 1–2, train AUC 0.64) and cost ~12 GPU-minutes per run.

**Idea (Mueller-Franzes et al., Sci Rep 2025):** embed each tumour slice with a 2D DINOv2, then a *single*
transformer layer learns which slices matter and how they relate. Reported to beat a 3D ResNet on 651 breast MRIs.

**Choices and the reason for each:**

| choice | reason |
|---|---|
| DINOv2 **frozen**, embeddings computed once | far fewer trainable parameters → less overfitting on 1,100 patients; makes 15 cross-validations per variant affordable |
| every tumour slice is a token, with position and area | the model knows which slice is central and which is a thin edge |
| 4 augmented views embedded in advance; random view and 20% slice dropout in training | augmentation is otherwise impossible with a frozen backbone |
| auxiliary HR / HER2 heads (weight 0.3) | subtype is the strongest pCR predictor; asking the slice representation to also encode receptor status is a cheap regulariser; MAMA-MIA names multi-task learning as a promising direction |
| early stopping on an inner 15% of each training fold | step 10 picked the best epoch on val, which is optimistic |
| variants `mean` → `attn_mil` → `mst`, plus `mst_noaux`, `mst_subtype` | each pair isolates one choice (averaging vs attention vs transformer; with vs without auxiliary heads; with vs without subtype) |

**Result (3 × 5-fold CV, 1,098 train patients; image-only unless stated):**

| variant | OOF AUC | val AUC |
|---|---|---|
| `mean` (average of all slices) | 0.607 | 0.582 |
| `attn_mil` (learned slice weights) | 0.610 | 0.586 |
| `mst` (transformer) | 0.596 | 0.582 |
| `mst_noaux` (no HR/HER2 heads) | 0.618 | 0.580 |
| `mst_subtype` (subtype fed to the head) | 0.591 | 0.576 |
| subtype lookup (same 3 repeats) | 0.639 | 0.662 |

Paired tests: mean → attention +0.003 (p = 0.78); mean → transformer −0.011 (p = 0.25); the auxiliary HR/HER2
heads **hurt** (−0.022, p = 0.022). Every variant is below the subtype lookup, and `mst_subtype` is the worst
(−0.048 vs the lookup, p = 0.052).

**Reading:** this is a clean negative result. Learned attention and the transformer do **not** beat plain
averaging of the same embeddings, so the architecture is not the bottleneck: the slice embeddings carry only about
0.60 AUC of signal however they are combined. Three further observations:
- All variants sit at 0.59–0.62, the same level as every other image-only model (ViT 0.60, SimCLR 0.58, radiomics
  0.53–0.59). Five different methods converge on the same ceiling.
- The auxiliary subtype heads were meant to regularise, but they hurt. With ~1,100 patients the extra task
  competes with pCR rather than helping it. (A tested hypothesis would need a separate run.)
- Feeding subtype into the transformer (`mst_subtype`, 0.591) is much worse than adding subtype to a logistic
  regression (0.69). For this sample size a small deep model is a worse way to use subtype than a linear one.
  This is also why step 13 stacks outside the network.
- Note: the lookup row here is 0.639 OOF because step 12 used 3 repeats; steps 11 and 13 used 5 (0.627).

---

## 4. Step 13: self-supervised 3D encoder + subtype-aware stacking

### 13a. SimCLR on 3D tumour volumes
**Problem:** every image model so far started from natural-image weights and saw 2D slices; 1,100 labels are too
few to learn 3D filters with supervision.

**Choices:**
- **Self-supervised learning uses images without labels**, so the pool is all 1,798 usable train + val tumour
  volumes, including Duke patients with no pCR label. (More Duke images matter: every model so far is at chance
  on Duke.) The test split is never used.
- **Fair test:** a linear probe on the frozen encoder, compared with *the same architecture with random weights*,
  so any gain is due to the pretraining and nothing else.

**Result:**

| model | OOF AUC | val AUC |
|---|---|---|
| random weights, image-only | 0.528 | 0.478 |
| **SimCLR, image-only** | **0.582** | 0.577 |
| random weights, +subtype | 0.665 | 0.607 |
| SimCLR, +subtype (ComBat) | 0.691 | 0.674 |

Pretraining added **+0.054 image-only (p = 0.028)**: the encoder learned something real from unlabelled
volumes. With subtype it is about equal to the ViT (0.694): a second, independent image signal, not a breakthrough.

### 13b. Subtype-aware stacking
**Problem:** the central question is whether the image adds anything to clinical data.

**Choices:**
- Level 1: each image model's **out-of-fold** score (a patient's label never reaches their own score), plus tumour
  volume from our mask.
- Level 2: a small logistic regression on clinical variables + volume + image scores, adding inputs **one at a
  time** so every paired comparison answers one question.
- Subtype interactions / per-subtype models tried because the image signal differs by subtype.
- *Why stacking:* every multi-centre pCR model that held up externally combined imaging and clinical data; each
  image model is trained once; the final model is small and explainable.

**Result (the ladder):**

| model | OOF AUC | val AUC |
|---|---|---|
| subtype lookup | 0.627 | 0.662 |
| clinical (10 variables) | 0.688 | 0.649 |
| + tumour volume | 0.696 | 0.656 |
| **+ SSL image score (best)** | **0.712** | **0.670** |
| + all image scores | 0.712 | 0.664 |
| + image × subtype interactions | 0.711 | 0.651 |
| per-subtype models | 0.698 | 0.662 |

- clinical → + volume: +0.008 (p = 0.17), not significant.
- + SSL score on top of clinical + volume: **+0.016 (p = 0.028)** OOF, +0.014 on val (p = 0.16).
- Interactions and per-subtype models did **not** help (the per-subtype one was worse, −0.014, p = 0.006).
- Note: the level-1 scores used here were `s13_kin16` and `s13_ssl3d`; the step-12 slice-transformer score was not
  in this stack.

---

## 5. The conclusions to present

1. **Images alone are weak** (OOF 0.53–0.62 across ViT, radiomics, SimCLR and the slice transformer), in line
   with the MAMA-MIA result. Several very different architectures give the same ceiling, which points to the
   information in the data, not to our choice of model.
2. **Most of the performance is clinical:** the subtype lookup is 0.627 OOF and the 10-variable clinical model is
   0.688, which is already close to any image+subtype model (0.69).
3. **Images add a small, real amount** on top of clinical + size: +0.016 OOF (p = 0.028). The best model reaches
   OOF 0.712, +0.085 over the lookup.
4. **Methods that did not help (each tested in a paired, controlled comparison):** N4 + Nyúl (hurt), peritumoral
   rings, habitats, combining everything into one model, image × subtype interactions, learned attention or a
   transformer over slices (no better than averaging), and auxiliary HR/HER2 heads (hurt).
5. **Methods that helped a little:** whole-tumour ViT over 8 slices (+0.008), self-supervised pretraining over
   random weights (+0.054 image-only), ComBat for image-only models.

### What we should not claim
- That we beat the team's F2 fusion (0.690). On the 177 val patients our best is 0.670 (CI 0.58–0.76), and F2's
  interval (0.60–0.78) overlaps; F2 was only measured on val, so the OOF numbers are not directly comparable.
- That the 0.712 is a clean external estimate. It is an internal cross-validated number from the same three
  cohorts, and the level-2 model was evaluated on OOF scores from level 1.

## 6. Limitations (say these before the professor does)
- Masks are rule-based (I-SPY's own masks are threshold masks; Duke has boxes), not expert outlines.
- Only 3 DCE phases, and the caches hold the tumour slices ±2, so rings are in-plane only.
- All numbers are internal; leave-one-cohort-out (step 8) is the external-validity check to repeat on the final
  model.
- The 177-patient val set cannot separate AUCs closer than ~0.08; this is why we lead with OOF on 1,098 patients.
- The step-12 score was not included in the step-13 stack (its image-only OOF of 0.60 was no better than the
  scores already stacked).

## References
Braman et al., Breast Cancer Res 2017 (peritumoral radiomics) · arXiv 2406.01736 (intensity normalisation in breast
MRI radiomics) · arXiv 2510.13897 (normalisation on BreastDCEDL) · Mueller-Franzes et al., Sci Rep 2025 (Medical
Slice Transformer) · Garrucho et al., MAMA-MIA, arXiv 2603.01250 · Chen et al., SimCLR, ICML 2020 · Johnson et al.,
ComBat, Biostatistics 2007 · Nyúl et al., IEEE TMI 2000 · Tustison et al., N4ITK, IEEE TMI 2010 · Fridman et al.,
BreastDCEDL, arXiv 2506.12190
