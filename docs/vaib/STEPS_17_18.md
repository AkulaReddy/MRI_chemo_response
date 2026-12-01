# Steps 17-18: explainability, fairness, robustness, uncertainty and the decision policy

Written 2026-12-01 for the professor's list of questions. Data, split and evaluation are the same as steps 11-16
(BreastDCEDL train / val; the test split is never read; out-of-fold (OOF) predictions on ~1,100 train patients, and a
refit on train scored on the 177 val patients). Code: `src/vitonly/explain17.py`, `robust18.py`, `design.py`,
`imgprobe.py`. Notebooks: `kaggle/vaib/step17_*.ipynb`, `step18_*.ipynb`. Tests: `tests/test_steps17_18.py`
(both steps end to end on synthetic caches).

| step | notebook | answers | hardware |
|---|---|---|---|
| **17** | `step17_explainability_fairness_metrics` | sensitivity / specificity of all models; statistics; fairness across groups; demographic / ethical differences; explainability; "is it predicting for the right person?" | CPU, ~15-30 min (GPU only speeds the image occlusion) |
| **18** | `step18_robustness_ood_uncertainty_policy` | robustness to perturbation and noise; out-of-distribution; why a model is uncertain (data vs model); cohort-dependency; threshold, "how to treat", "how far is it considerable" | CPU ~20-40 min; GPU T4 makes the image part ~3 min |

Neither step trains a bigger model. They **audit** the models of steps 9-16 (whose OOF and val predictions are already
on disk) and refit only small, transparent models where an analysis needs one. The first thing a professor will ask
of a result is whether it can be trusted, so each analysis below has a stated question, a method, how to read the
table, and what we will say when the answer is unflattering.

---

## The professor's questions, one by one

### 1. "Is the model making the prediction for the right person?"
This phrase can mean three things; the notebook answers all three.

| meaning | analysis | file |
|---|---|---|
| **Who does it call 'likely pCR', and who does it miss?** | a profile (age, menopause, subtype, cohort, tumour size) of the true positives, false positives, false negatives and true negatives | `error_profile.csv` |
| **Does it use the right information for each patient?** | exact additive contributions of every input to a patient's log-odds (the logistic regression), for confident-right, confident-wrong and uncertain val patients, plus a plot; and a **plausibility check**: does each input push in the direction clinical knowledge says (HR+ lowers pCR, HER2+ raises it, bigger tumours lower it, a predictive image score raises it)? | `patient_explanations.csv`, `patient_cards.png`, `plausibility.csv` |
| **Does the image model look at the tumour, not the background or the scanner?** | **occlusion**: erase one cell of a 4 x 4 x 2 grid of the 3D tumour crop (replace by the patient's mean) and measure the change in the image score. The central 2 x 2 cells are the tumour (the crop is 1.6 x the tumour box); a model that looks at the tumour changes more when the centre is erased. Also: which MRI phase does it use (erase pre-contrast / wash-in / wash-out)? | `occlusion_*.csv`, `occlusion_map.png` |

*How to read it:* a central-to-outer ratio near 1 (central share near 25%) means the image score depends on the
surroundings as much as on the tumour, which is a warning that it may be reading scanner or anatomy instead of
tumour biology. *If the answer is unflattering:* say so; it is consistent with every image model being near chance on
Duke (a site shortcut) and is the reason step 14 added a protocol-adversarial head.

### 2. "Does it work equitably across different patient groups? How fair is your model? Demographic / ethical differences. Fairness is a must."
Groups available in BreastDCEDL: **cohort** (a hospital / protocol), **HR / HER2 subtype**, **age** (< 50 / >= 50),
**menopausal status**, **race** (white / black / other-unknown). Socio-economic status, insurance, breast density and
ethnicity beyond race are **not recorded**; this is a limitation to state.

| quantity | definition | file |
|---|---|---|
| representation | n and pCR rate per group and cohort | `representation.csv` |
| per-group performance | AUC (CI), calibration intercept / slope / ECE, observed vs mean predicted risk | `fairness_groups.csv` |
| demographic parity | share of the group flagged 'likely pCR' | `flag_rate` |
| **equalized odds** (the MAMA-MIA fairness measure) | TPR and FPR per group | `tpr`, `fpr` |
| predictive parity | PPV per group | `ppv` |
| **gap with a CI** | each group against the **largest** group of its grouping, bootstrap 95% CI. 'DISPARITY' only if the CI excludes 0 **and** the gap is large (> 0.10 for rates, > 0.05 for AUC) | `fairness_gaps.csv` |
| **does the score mean the same thing in every group?** | likelihood-ratio tests of y ~ logit(p) against + group (different baseline risk at the same score) and + group x logit(p) (different slope) | `calibration_test.csv` |
| **is blindness enough?** | refit without age / menopause / race and compare the subgroup gaps with the model that has them | `blind_vs_aware.csv` |

Why these choices:
- **A gap against a reference group with a CI**, not "max minus min": with small groups, max - min is always
  positive from noise. And "no significant gap" is **not proof of fairness** (a small group has a wide CI); the CI is
  always shown so the reader sees how big a gap could hide.
- **Calibration across groups** is the fairness criterion that matters for a risk score used for decisions: if the
  model says 30% for two groups but one has 15% observed, the same score means different risk. It is the criterion
  that can hold together with a fair threshold decision (equalized odds and calibration cannot both hold exactly when
  base rates differ: Kleinberg et al. 2017, Chouldechova 2017; so we report both and say which one we prioritise).
- **Subtype and cohort gaps are expected** (pCR rate differs ~3x between subtypes, and by cohort through protocol
  and population); the questionable gaps are age, menopause and race.
- **Fairness through unawareness is tested, not assumed**: removing the demographic columns usually does not remove a
  disparity because other inputs are proxies, and it can lower accuracy for the groups it was meant to protect.

### 3. "Sensitivity, specificity and other measuring parameters from all the models we worked out"
`zoo_summary.csv` / `zoo_metrics.csv`: for the best three models of every earlier step (+ the final model, the clinical
models and the subtype lookup): **AUC (CI), AUPRC, Brier, ECE; sensitivity, specificity, PPV, NPV, balanced accuracy,
F1, MCC, positive / negative likelihood ratios** at **three operating points chosen on OOF only**: balanced (Youden),
rule-out (sensitivity >= 90%: few responders missed) and rule-in (specificity >= 90%: a 'likely pCR' call is rarely
wrong). Sensitivity and specificity carry Wilson 95% CIs. Thresholds are never tuned on val.

### 4. "Statistical point of view"
- **Paired bootstrap** of AUC differences on the same patients, **Holm-corrected** across all the models compared
  (a model that wins only because 30 were tried is not a win).
- A **power table** (`power.csv`): with 177 val patients two models must differ by ~0.08 AUC before the difference
  can be detected; +0.02 would need roughly 2,000-3,000 patients. This is why the headline numbers are OOF on ~1,100
  patients and why val-only differences are not interpreted.
- Confidence intervals everywhere (bootstrap for AUC, Wilson for proportions, Hanley-McNeil for the meta-analysis).

### 5. "Explainability is important"
`grouped_importance.csv`: **what each kind of input is worth** (subtype, demographics, tumour size, image scores): AUC
with the group removed and with only that group, paired against the full model. This is a cleaner statement than
feature-level permutation importance for correlated inputs, and it answers "how much is the image worth once the
clinical data are known?" with a p-value. Plus the plausibility check and the patient-level explanations above. The
EBM shape functions of step 15 give the non-linear effect of every input.

### 6. "Is it robust under perturbation? By inducing noise, can it withstand the disturbance?" (step 18)
**Held-out patients are perturbed and re-scored; the model is not retrained** (so this measures what happens when the
deployed model meets worse data than it was trained on). Cross-fitted: a patient is perturbed only in the fold that
holds them out, so the numbers cover all ~1,100 train patients.

| family | perturbation (strengths) | real-world cause |
|---|---|---|
| input noise | age error sd 2 / 5 / 10 years | data entry, rounding |
| input noise | tumour-size error sd 0.1 / 0.25 / 0.5 on the log scale (10 / 28 / 65%) | inter-reader measurement variability |
| receptor error | HR / HER2 misclassified in 5 / 10 / 20% | IHC / FISH discordance, borderline HER2-low |
| score noise | image-score noise 0.25 / 0.5 / 1 SD | different scanner or segmentation |
| missing data | image scores missing; age / menopause / race missing | incomplete records |
| combined | size 28%, age 5 y, receptors 5%, image 0.5 SD | a realistic bad day |
| image (frozen 3D encoder + probe) | Gaussian noise (sd 0.02 / 0.05 / 0.10), gain x0.8 / x1.2, gamma 0.8 / 1.25, blur (1 / 2 px), coil bias field 20 / 40%, phase misregistration 1 / 3 px, 25% slices missing, half resolution, tumour off-centre 8 px, late phase missing, **combined scanner shift** | the variation between scanners, protocols and operators that the cohorts already show |

Reported: AUC before and after (with a paired CI), **the share of patients whose call flips**, and the rank
correlation with the clean score. *How to read it:* a model is robust to a perturbation when the AUC change is
within about 0.01 and few calls flip. *Why a frozen encoder + probe for the images:* the step-13 / step-14 scores come
out of cross-validated pipelines (ComBat, PCA, subtype modes) that cannot be re-applied to a modified image, so the
analysis uses the simplest faithful stand-in (`imgprobe.py`), trained on train only and cross-fitted.

### 7. "Does it remain reliable under real-world variation? The OOD problem." (step 18)
| question | analysis | file |
|---|---|---|
| what happens at a site the model has not seen? | **leave-one-cohort-out**: train on two cohorts, score the third; AUC, calibration, and the calibration after a **quick local recalibration** on 25% of the new site | `loco.csv` |
| can we tell a new site is different? | **Mahalanobis distance** (Ledoit-Wolf shrunk covariance) fitted on the known cohorts; AUC of the distance for 'is from the held-out cohort' | `ood_detection.csv` |
| does being far from the training data predict errors? | Spearman distance vs |label - p|; AUC and Brier in the near and far halves | `ood_vs_error.csv` |
| how recognisable is each cohort? | a classifier's AUC for 'this cohort vs the others' from the model inputs and from the image embedding: high = easy site shortcut | `domain_shift.csv` |

Caveat (stated in the report): the level-1 image scores were produced by models that saw the held-out cohort's other
patients, so leave-one-cohort-out tests the level-2 model's transfer, not a full external validation. A true external
test needs a fourth cohort, which BreastDCEDL does not have; the MAMA-MIA challenge (tested in European hospitals)
found image-only pCR prediction near chance there.

### 8. "Why might a model be uncertain? Data vulnerability and model vulnerability." (step 18)
Total predictive uncertainty is split with the **BALD decomposition** (Houlsby 2011) over the bagged models:
- **aleatoric (data) uncertainty** = mean binary entropy of the members: what is still uncertain if the model were
  known exactly. It is the noise in the labels and the information the inputs do not contain.
- **epistemic (model) uncertainty** = entropy of the mean - mean entropy (mutual information): the members disagree
  because they were fitted to resampled data. This is the part more or better data can shrink.

Evidence for each kind of vulnerability:
- *Data vulnerability*: `uncertainty_drivers.csv` regresses the models' disagreement on patient properties (tumour
  size, unusual input pattern = OOD distance, age or race missing, cohort, subtype): which patients are fragile?
- *Model vulnerability*: `learning_curve.csv`: AUC against 25 / 50 / 75 / 100% of the training data. Still rising =
  more data would help; flat = the limit is the information, not the sample size.
- `uncertainty_vs_error.csv`: does the uncertainty actually flag mistakes (error rate by uncertainty quintile, AUROC
  of the uncertainty for predicting an error)? An uncertainty that does not predict errors cannot be used to defer.

### 9. "Cohort-dependency uncertainty" (step 18)
`cohort_heterogeneity.csv`: AUC per cohort (Hanley-McNeil SE) and a **random-effects meta-analysis** (DerSimonian-Laird):
pooled AUC, **tau^2** (between-cohort variance), **I^2** (share of the variation that is real, not noise), and the
**95% prediction interval for a new site**. With only three cohorts the interval is very wide; that is the honest
statement of how little can be promised about a fourth hospital. Together with the recalibration result above it
says whether a site needs a local calibration before use.

### 10. "Threshold? How to treat it? How far is it considerable?" (step 18)
| question | analysis | file |
|---|---|---|
| which threshold? | sensitivity, specificity, PPV, NPV, flagged % and **net benefit** (Vickers & Elkin 2006) across thresholds, on OOF and val | `thresholds.csv` |
| which threshold for which use? | **cost-weighted**: if missing a responder costs r times a false alarm, the Bayes-optimal threshold on a calibrated probability is 1 / (1 + r); the table gives the cost actually paid on OOF and val for r = 0.25 ... 4, against 'flag nobody' and 'flag everybody' | `cost_thresholds.csv` |
| **how to treat uncertain patients?** | a **three-zone policy**: *unlikely pCR* (below the sensitivity-90% threshold), *likely pCR* (above the specificity-90% threshold), and **uncertain: defer to standard clinical judgement or further tests** in between. Reported: size of each zone and the observed pCR rate with Wilson CI, overall and per cohort | `zones.csv` |
| **how far is it considerable?** | a **coverage curve**: answer only the patients with the lowest model uncertainty; AUC, sensitivity, specificity on the answered patients and the CI of the gain over answering everyone. The deferral rate at which the gain first becomes distinguishable from zero is the answer; deferring more than the curve supports only throws information away | `coverage_curve.csv` |
| when is the model's output usable at all? | a **safe operating envelope**: input looks like the training data (OOD distance <= its 95th percentile), inputs complete (age and image scores present), model disagreement low (<= its 75th percentile). Performance inside vs outside, per cohort | `envelope.csv` |

The thresholds and the zone cut-offs are chosen on OOF only; val only confirms them.

---

## Choices a professor may challenge

| choice | reason |
|---|---|
| Audit existing models instead of training a new one | steps 9-16 showed the limit is the information, not the architecture (five architectures at ~0.60 image-only); a new model could not change the answer to any of these questions |
| Bagged logistic regression + gradient boosting for step 18 | transparent and fast enough to refit hundreds of times; bagging gives each patient a spread of predictions (the model's own disagreement) which is what epistemic uncertainty means |
| Calibrate (Platt) before everything about thresholds | thresholds, net benefit, cost rules and the entropy decomposition are only meaningful if 0.3 means 30% |
| Cross-fitted perturbation | a perturbed patient is scored by a model that never saw them |
| Gaps against the largest group with CIs | avoids the upward bias of max - min and shows how big a gap could hide |
| OOF is the primary number | 1,098 patients; the 177-patient val set can only detect ~0.08 AUC |
| Holm correction across the model zoo | the zoo has many models; uncorrected p-values would overstate |
| Occlusion on a frozen encoder + probe | the stacked image scores cannot be re-applied to an edited image; the probe is the faithful, auditable stand-in |

## What to expect (honest)
- The image-free part of the model is probably well calibrated and fair within noise; the **small groups** (black
  patients, HER2+ in some cohorts) will have wide CIs, so the report will mostly say "no evidence of a gap, but
  we could not exclude one of size X".
- Most uncertainty will be **aleatoric**: the pCR label is not predictable from pre-treatment information beyond what
  the subtype says. The learning curve is expected to be nearly flat at 100%.
- Perturbations of the **clinical** inputs (subtype misclassification) will cost more than perturbations of the image
  score, because the model leans on the clinical inputs (step 13: clinical alone 0.688 vs the stack 0.712).
- At an unseen site the **calibration** (not the ranking) is expected to degrade first; a quick local recalibration
  should repair most of it.

## How to run on Kaggle
1. Upload the new `mnj-code-vaib.zip` (made 2026-12-01) as a **new version** of the `mnj-code-vaib` Dataset; the setup
   cell stops with a clear message if the attached code is older.
2. **Step 17:** attach the outputs of steps 11-15 (and 16) (+ Add Input -> Your Work -> Notebooks), the step-13 output
   (for `encoder_ssl.pt`) and the caches. Accelerator None. `DEBUG = True` first, then `DEBUG = False` + Save & Run All.
3. **Step 18:** the same inputs; GPU T4 recommended for the image perturbations (they also run on the CPU, slowly).
4. Outputs: `results/<PERSON>/step17/RESULTS_step17.md` and `.../step18/RESULTS_step18.md`, each starting with
   plain-language verdicts, then every table, plus the CSV / PNG files.
5. Without the step 11-15 outputs the notebooks still run: they fit a calibrated lr + gbm model on the clinical
   variables and the kinetic score, and the 'all models' tables then have 2-3 rows.

## Limitations
- Race and demographic groups are small (see `representation.csv`) and partly confounded with cohort; the
  analysis stratifies and reports CIs but cannot remove the confounding.
- No socio-economic, insurance or treatment-arm variables; fairness is assessed only for what BreastDCEDL records.
- The image perturbations and occlusion use the frozen step-13 encoder + a linear probe, not the exact stacked
  image scores.
- Leave-one-cohort-out is not an independent external validation (see above).
- Real-data results are not yet produced: this document describes the analyses, which were run end to end on
  synthetic caches only.

## References
- Kleinberg et al., Inherent trade-offs in the fair determination of risk scores, ITCS 2017; Chouldechova, Fair prediction with disparate impact, Big Data 2017
- Hardt et al., Equality of opportunity in supervised learning, NeurIPS 2016 (equalized odds)
- Garrucho et al., The MAMA-MIA challenge, arXiv 2603.01250 (fairness and robustness evaluation of pCR models)
- Houlsby et al., BALD: Bayesian active learning by disagreement, 2011; Kendall & Gal, What uncertainties do we need in Bayesian deep learning?, NeurIPS 2017 (aleatoric vs epistemic)
- Van Calster et al., Calibration: the Achilles heel of predictive analytics, BMC Med 2019; Collins et al., TRIPOD+AI, BMJ 2024
- Vickers & Elkin, Decision curve analysis, Med Decis Making 2006
- Hanley & McNeil, The meaning and use of the area under an ROC curve, Radiology 1982; DerSimonian & Laird, Meta-analysis in clinical trials, Control Clin Trials 1986; Higgins et al., Prediction intervals for random-effects meta-analysis, JRSS-A 2009
- Lee et al., A simple unified framework for detecting out-of-distribution samples (Mahalanobis), NeurIPS 2018
- Hendrycks & Dietterich, Benchmarking neural network robustness to common corruptions and perturbations, ICLR 2019
- Holm, A simple sequentially rejective multiple test procedure, Scand J Stat 1979; Wilson, Probable inference, JASA 1927
