# Steps 14-15: residual 3D CNN, and the final calibrated model with its trust report

Branch `vaib/steps-11-13` working tree, 2026-11-18. Data, split and evaluation are the same as in steps 11-13
(BreastDCEDL train / val; the test split is never read; repeated 5-fold CV on train gives out-of-fold (OOF)
predictions on ~1,100 patients, and a refit on train is scored on val).

| step | notebook | what it is | hardware / time (estimate) |
|---|---|---|---|
| **14** | `step14_residual_3d_cnn` | the step-13 SimCLR 3D encoder, **fine-tuned to predict only what the clinical model misses** (clinical offset + image residual), with a protocol-adversarial head | GPU T4, ~1.5-2.5 h (+1.5 h if no step-13 encoder is attached) |
| **15** | `step15_final_model_trust_report` | the **final model**: clinical + tumour size + every image model's OOF score, three learners (logistic regression, Explainable Boosting Machine, monotone gradient boosting; TabPFN optional), averaged and Platt-calibrated, with a **full trust and explainability report** | CPU, ~20-40 min |

Code: `src/vitonly/resid3d.py`, `src/vitonly/trust.py`. Tests: `tests/test_steps14_15.py` (both end to end on
synthetic caches). Both notebooks were executed cell by cell with `DEBUG = True` in a simulated `/kaggle` folder
(code zip + synthetic caches + a step-13 output). Not checked: real-data run times and results.

## Why these two (evidence from steps 9-13)

1. **The image signal is small and is not where the networks looked for it.** Five different image-only methods
   (fine-tuned ViT, frozen DINOv2 + slice transformer, radiomics, SimCLR 3D) all give OOF AUC 0.53-0.62. With
   clinical data the stack reaches 0.712, and the image's own share is +0.016 (p 0.028).
2. **Networks waste capacity on subtype.** Auxiliary HR/HER2 heads hurt the slice transformer (-0.022, p 0.022), and
   feeding subtype into it gave 0.591 vs 0.69 for a logistic regression. Step 14 removes that job from the network:
   the clinical model is a fixed offset, so the network only learns the residual.
3. **The best image signal was never fine-tuned.** SimCLR beat random weights by +0.054 (p 0.028) as a frozen linear
   probe. Step 14 fine-tunes its last two stages, starting from a zero-initialised head (= the clinical model).
4. **Every image model is at chance on Duke.** Step 14 adds a protocol-adversarial head (gradient reversal) so the
   embedding is pushed away from scanner / protocol appearance.
5. **The level-2 model was linear, and nothing measured trust.** Step 15 adds non-linear but explainable learners,
   calibration, operating points, subgroup and fairness metrics, uncertainty and leave-one-cohort-out.

## Expected gains (honest)

- Re-analysis of the metadata alone (2026-11-18, same folds as rcv.py): clinical + box volume, logistic regression
  OOF 0.703 / val 0.656; EBM 0.707 / 0.662; the three-learner ensemble 0.709 / 0.662. Adding the cohort as an input
  gives about +0.006 OOF (a site shortcut, reported separately, never the final model).
- So the learner change alone is worth ~+0.005. The step-15 final model should land near or slightly above the
  step-13 stack (0.712 OOF), plus whatever step 14 adds. A realistic target is **OOF 0.72-0.73**; **0.75 is unlikely
  without stronger clinical predictors** (grade, Ki-67, T/N stage, treatment arm), which BreastDCEDL does not ship.

## How to run on Kaggle

1. Upload the new `mnj-code-vaib.zip` (made 2026-11-18, in `claude_work/`) as a **new version** of the
   `mnj-code-vaib` Dataset. The setup cell checks for `src/vitonly/trust.py` and stops with a clear message if the
   attached version is older.
2. **Step 14:** attach the caches (as before) and your **step-13 notebook output** (for `encoder_ssl.pt`). GPU T4 x2,
   Internet ON. `DEBUG = True` first, then `DEBUG = False` + Save & Run All (Commit).
3. **Step 15:** attach the outputs of steps 11, 12, 13 and 14 (their `stack_inputs.csv` are found automatically);
   the caches are optional. Accelerator None is enough. For TabPFN, add an `HF_TOKEN` Kaggle secret after accepting
   the model licence on Hugging Face; without it TabPFN is skipped and reported.
4. Outputs: `results/<PERSON>/step14/RESULTS_step14.md`, `results/<PERSON>/step15/RESULTS_step15.md` (the full
   trust report) and the CSV / PNG files next to them.

## References
- Ganin et al., Domain-adversarial training of neural networks, JMLR 2016
- Chen et al., SimCLR, ICML 2020
- Nori et al., InterpretML (Explainable Boosting Machine), 2019; Lou et al., KDD 2013
- Hollmann et al., TabPFN, Nature 2025
- Collins et al., TRIPOD+AI, BMJ 2024; Van Calster et al., Calibration: the Achilles heel of predictive analytics, BMC Med 2019
- Vickers & Elkin, Decision curve analysis, Med Decis Making 2006
- Angelopoulos & Bates, A gentle introduction to conformal prediction, 2021
- Garrucho et al., The MAMA-MIA challenge (arXiv 2603.01250)
- Nishizawa et al., J Transl Med 2025 (attention fusion; clinical-only = fused externally, 0.71)
