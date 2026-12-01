"""Step 15: the final, trustworthy pCR model: calibrated glass-box ensemble + a full trust / explainability report.

    python -m src.vitonly.trust --inputs <step 11-14 output folders> --out runs/s15

Why (what steps 9-14 showed, and what the professor asked for):
  * The information is mostly clinical (HR/HER2 subtype, age, menopause, tumour size); the image adds a small,
    real increment (+0.016 OOF in the step-13 stack). So the final model is a small model on clinical data + the
    out-of-fold image scores of the earlier steps (stacking), not a bigger network.
  * The step-13 level-2 model was one logistic regression: linear and additive. Non-linear effects (age, tumour
    size, an image score that matters only in one subtype) were only tried as hand-made interactions. Here three
    learners with different inductive biases see the same inputs, and their average is the final model:
      lr      L2 logistic regression (C by inner CV): the transparent baseline (step 13)
      ebm     Explainable Boosting Machine (InterpretML; Nori et al. 2019; Lou et al. 2013): a GAM with pairwise
              interactions learned by boosting; as accurate as gradient boosting on tabular data, and every
              feature's effect is an exact, plottable shape function (glass box). Fallback: sklearn GBM.
      gbm     shallow gradient boosting (LightGBM), image scores constrained to be monotone (+): a higher image
              score may never lower the predicted pCR, which keeps the model clinically plausible.
      tabpfn  (optional) TabPFN v2 (Hollmann et al., Nature 2025), a tabular foundation model that is strong at
              n ~ 1,000; used only if the package and its weights load.
    The ensemble is fixed in advance (plain mean of the learners), so no selection is done on the scored folds.
  * Trust: a model is trustworthy when it is (1) discriminative overall AND in every subgroup that matters,
    (2) calibrated (a predicted 30% means 30% of such patients reach pCR), (3) useful at a clinically meaningful
    threshold (net benefit), (4) stable (the same patient gets the same score when the training data change),
    (5) robust to a site it has not seen (leave-one-cohort-out), (6) honest about uncertainty (it abstains when
    unsure: conformal prediction), and (7) explainable (which inputs move a prediction, and how). Each has a table
    here, following TRIPOD+AI (Collins et al. 2024) and calibration guidance (Van Calster et al. 2019). Where the
    model is NOT trustworthy, the report says so, with the number that shows it.

Scoring is the same as steps 11-14 (rcv.py): repeated stratified 5-fold CV on the train split -> out-of-fold (OOF)
predictions on ~1,100 patients; refit on all train -> val (177). Thresholds and calibration are fitted on OOF only
and then applied to val. The test split is never read.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import src

src.hide_broken_torchaudio()
from src import stats  # noqa: E402

from . import rcv  # noqa: E402
from .stacking import clinical_block, logit  # noqa: E402

T0 = time.time()
DEFAULT_SCORES = ["s13_ssl3d", "s14_resid3d", "s11_vit_all", "s12_attn_mil", "s12_mean", "s11_radiomics2_kin16"]
SCORE_RE = re.compile(r"^s1\d_")


def log(msg):
    print(f"[trust {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


# --------------------------------------------------------------------------------------------- learners
def available_learners(want):
    out = []
    for name in want:
        if name == "ebm":
            try:
                import interpret.glassbox  # noqa: F401
                out.append("ebm")
            except Exception as e:
                log(f"  ebm: InterpretML not available ({type(e).__name__}); sklearn gradient boosting used instead")
                out.append("ebm_fallback")
        elif name == "gbm":
            try:
                import lightgbm  # noqa: F401
                out.append("gbm")
            except Exception:
                log("  gbm: LightGBM not available: skipped")
        elif name == "tabpfn":
            try:
                from tabpfn import TabPFNClassifier
                X = np.random.default_rng(0).normal(size=(40, 3))
                TabPFNClassifier(n_estimators=1).fit(X, (X[:, 0] > 0).astype(int)).predict_proba(X)
                out.append("tabpfn")
            except Exception as e:
                log(f"  tabpfn: not usable here ({type(e).__name__}: {str(e)[:150]}): skipped")
        else:
            out.append(name)
    return out


def fit_predict(learner, Xa, ya, Xb, mono=None, seed=0, return_model=False):
    """Fit one learner on (Xa, ya) and return P(pCR) for Xb. Imputation and scaling are fitted on Xa only."""
    med = np.nanmedian(Xa, 0)
    med = np.where(np.isnan(med), 0.0, med)
    Xa, Xb = np.where(np.isnan(Xa), med, Xa), np.where(np.isnan(Xb), med, Xb)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    Za, Zb = (Xa - mu) / sd, np.clip((Xb - mu) / sd, -8, 8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if learner == "lr":
            from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
            from sklearn.model_selection import StratifiedKFold
            if min((ya == 0).sum(), (ya == 1).sum()) >= 6:
                m = LogisticRegressionCV(Cs=list(rcv.CS) + [3.0], scoring="roc_auc", max_iter=5000,
                                         cv=StratifiedKFold(3, shuffle=True, random_state=seed)).fit(Za, ya)
            else:
                m = LogisticRegression(C=0.1, max_iter=5000).fit(Za, ya)
            p = m.predict_proba(Zb)[:, 1]
        elif learner == "ebm":
            from interpret.glassbox import ExplainableBoostingClassifier
            m = ExplainableBoostingClassifier(interactions=5, outer_bags=8, inner_bags=0, learning_rate=0.02,
                                              max_bins=64, min_samples_leaf=20, max_rounds=2000,
                                              random_state=seed, n_jobs=1).fit(Xa, ya)
            p = m.predict_proba(Xb)[:, 1]
        elif learner == "ebm_fallback":
            from sklearn.ensemble import HistGradientBoostingClassifier
            m = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=300, min_samples_leaf=30,
                                               l2_regularization=1.0, random_state=seed).fit(Xa, ya)
            p = m.predict_proba(Xb)[:, 1]
        elif learner == "gbm":
            import lightgbm as lgb
            m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=4, max_depth=2,
                                   min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                   reg_lambda=5.0, monotone_constraints=list(mono) if mono is not None else None,
                                   random_state=seed, verbose=-1, n_jobs=1).fit(Xa, ya)
            p = m.predict_proba(Xb)[:, 1]
        elif learner == "tabpfn":
            from tabpfn import TabPFNClassifier
            m = TabPFNClassifier(random_state=seed).fit(Za, ya)
            p = m.predict_proba(Zb)[:, 1]
        else:
            raise ValueError(learner)
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return (p, m, (med, mu, sd)) if return_model else p


def cv_learner(learner, X, d, repeats, folds, mono, seed=0):
    """OOF (mean over repeats), the per-patient SD across repeats (stability), fold AUCs, val from a full refit."""
    tr = np.flatnonzero(d.is_train)
    pos = {r: i for i, r in enumerate(tr)}
    P = np.full((repeats, len(tr)), np.nan)
    fold_aucs = []
    for k, (A, B) in enumerate(rcv.outer_folds(d, repeats, folds, seed)):
        p = fit_predict(learner, X[A], d.y[A], X[B], mono, seed + k)
        fold_aucs.append(stats.auc(d.y[B], p))
        P[k // folds, [pos[i] for i in B]] = p
    va = np.flatnonzero(~d.is_train)
    val = fit_predict(learner, X[tr], d.y[tr], X[va], mono, seed) if len(va) else np.zeros(0)
    return np.nanmean(P, 0), np.nanstd(P, 0), np.array(fold_aucs), val


# ------------------------------------------------------------------------------------------ calibration
def platt_fit(p, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1e4, max_iter=5000).fit(logit(p)[:, None], y)


def calibrate(oof, y, val, seed=0):
    """Platt scaling: cross-fitted on OOF (so the calibrated OOF is honest), refit on all OOF -> val."""
    from sklearn.model_selection import StratifiedKFold
    out = np.zeros(len(oof))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(oof, y):
        out[b] = platt_fit(oof[a], y[a]).predict_proba(logit(oof[b])[:, None])[:, 1]
    v = platt_fit(oof, y).predict_proba(logit(val)[:, None])[:, 1] if len(val) else val
    return out, v


def cal_slope_intercept(y, p):
    """Calibration intercept (calibration-in-the-large, slope fixed at 1) and slope (logistic recalibration).
    Ideal: intercept 0, slope 1. Slope < 1 = predictions too extreme (overfitted); > 1 = too timid."""
    import statsmodels.api as sm
    y, lp = np.asarray(y, float), logit(p)
    if len(np.unique(y)) < 2 or len(y) < 10:
        return np.nan, np.nan
    warnings.simplefilter("ignore")
    try:
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
        icpt = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
        return float(icpt), float(slope)
    except Exception:
        return np.nan, np.nan


# --------------------------------------------------------------------------------- thresholds, subgroups
def thresholds_on(y, p):
    """Operating points chosen on the OOF predictions (never on val): Youden (balanced), rule-out (sensitivity >=
    0.90: few pCR patients are missed), rule-in (specificity >= 0.90: a 'likely pCR' call is rarely wrong)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    j = np.argmax(tpr - fpr)
    i_out = np.flatnonzero(tpr >= 0.90)[0]
    ok = np.flatnonzero(1 - fpr >= 0.90)
    i_in = ok[-1] if len(ok) else 0
    return {"youden": float(thr[j]), "rule_out_sens90": float(thr[i_out]), "rule_in_spec90": float(min(thr[i_in], 1.0))}


def confusion(y, p, t):
    y, yhat = np.asarray(y, int), (np.asarray(p) >= t).astype(int)
    tp, fp = int(((yhat == 1) & (y == 1)).sum()), int(((yhat == 1) & (y == 0)).sum())
    tn, fn = int(((yhat == 0) & (y == 0)).sum()), int(((yhat == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else np.nan  # noqa: E731
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "PPV": div(tp, tp + fp), "NPV": div(tn, tn + fn), "flagged_pct": div(tp + fp, len(y))}


def group_columns(table):
    age = pd.to_numeric(table.age, errors="coerce")
    meno = table.menopause.map({0.0: "pre", 1.0: "post"}).fillna("unknown") if "menopause" in table else "unknown"
    race = np.where(table.race_black == 1, "black", np.where(table.race_white == 1, "white", "other/unknown"))
    return {"cohort": table.cohort.to_numpy(str),
            "subtype": table.HR_HER2_STATUS.map(rcv.SUBTYPE_OF).fillna("unknown").to_numpy(str),
            "age": np.where(age < 50, "<50", np.where(age >= 50, ">=50", "unknown")),
            "menopause": np.asarray(meno, str), "race": np.asarray(race, str)}


def subgroup_table(y, p, groups, thr, where, n_boot=500):
    rows = []
    for gname, g in groups.items():
        for level in sorted(set(g)):
            m = g == level
            if m.sum() < 5:
                continue
            a = stats.auc(y[m], p[m])
            lo, hi = stats.bootstrap_auc_ci(y[m], p[m], n=n_boot) if a == a else (np.nan, np.nan)
            ci, sl = cal_slope_intercept(y[m], p[m])
            rows.append({"set": where, "grouping": gname, "group": level, "n": int(m.sum()), "pCR+": int(y[m].sum()),
                         "auc": a, "auc_ci_lo": lo, "auc_ci_hi": hi, "observed_rate": float(y[m].mean()),
                         "mean_predicted": float(p[m].mean()), "cal_intercept": ci, "cal_slope": sl,
                         **{k: v for k, v in confusion(y[m], p[m], thr).items()}})
    return pd.DataFrame(rows)


def equalized_odds(sub):
    """Per grouping: the largest between-group gap in sensitivity (TPR) and in false-positive rate (1 - spec), the
    MAMA-MIA fairness measure (equalized odds). Groups with < 10 patients or < 3 pCR+ are left out."""
    rows = []
    for (where, gname), t in sub.groupby(["set", "grouping"]):
        t = t[(t.n >= 10) & (t["pCR+"] >= 3)]
        if len(t) < 2:
            continue
        fpr = 1 - t.specificity
        rows.append({"set": where, "grouping": gname, "groups": len(t),
                     "tpr_gap": float(t.sensitivity.max() - t.sensitivity.min()),
                     "fpr_gap": float(fpr.max() - fpr.min()),
                     "auc_gap": float(t.auc.max() - t.auc.min()),
                     "worst_auc_group": str(t.sort_values("auc").group.iloc[0])})
    return pd.DataFrame(rows)


def decision_curve(y, p, ts=np.arange(0.05, 0.71, 0.05)):
    """Net benefit (Vickers & Elkin 2006) of acting on the model at threshold t vs acting on everyone / no one."""
    y, n, prev = np.asarray(y, int), len(y), float(np.mean(y))
    rows = []
    for t in ts:
        yhat = p >= t
        tp, fp = ((yhat == 1) & (y == 1)).sum(), ((yhat == 1) & (y == 0)).sum()
        w = t / (1 - t)
        rows.append({"threshold": round(float(t), 2), "net_benefit_model": tp / n - fp / n * w,
                     "net_benefit_all": prev - (1 - prev) * w, "net_benefit_none": 0.0})
    return pd.DataFrame(rows)


def conformal(y_cal, p_cal, p_new, y_new, alphas=(0.1, 0.2)):
    """Class-conditional (Mondrian) split conformal prediction: calibrated on OOF, applied to val. A patient gets
    the set of labels whose score is not too unusual; {0} or {1} = a confident call, {0,1} = 'uncertain'. Coverage
    is guaranteed per class at 1 - alpha (if val is exchangeable with train)."""
    rows = []
    for al in alphas:
        q = {}
        for c in (0, 1):
            s = 1 - np.where(y_cal == c, np.where(c == 1, p_cal, 1 - p_cal), np.nan)
            s = np.sort(s[~np.isnan(s)])
            k = int(np.ceil((len(s) + 1) * (1 - al))) - 1
            q[c] = s[min(max(k, 0), len(s) - 1)]
        in1, in0 = (1 - p_new) <= q[1], p_new <= q[0]
        single = in1 ^ in0
        cover = np.where(y_new == 1, in1, in0)
        rows.append({"alpha": al, "coverage": float(cover.mean()), "coverage_pCR": float(cover[y_new == 1].mean()),
                     "coverage_no_pCR": float(cover[y_new == 0].mean()), "confident_pct": float(single.mean()),
                     "uncertain_pct": float((in1 & in0).mean()), "empty_pct": float((~in1 & ~in0).mean()),
                     "accuracy_when_confident": float(((in1 & single) == (y_new == 1))[single].mean())
                     if single.any() else np.nan})
    return pd.DataFrame(rows)


def selective(y, p, sd, thr, coverages=(1.0, 0.8, 0.6)):
    """Risk-coverage: accuracy / sensitivity / specificity at the Youden threshold when the model only answers for
    the patients it is most sure about (largest distance from the threshold), plus stability: the share of patients
    whose predicted class could flip between CV repeats (|p - threshold| < 2 x their SD across repeats)."""
    rows = []
    conf = np.abs(p - thr)
    order = np.argsort(-conf)
    unstable = float(np.mean(conf < 2 * sd))
    for c in coverages:
        keep = order[: max(10, int(round(c * len(y))))]
        cm = confusion(y[keep], p[keep], thr)
        rows.append({"coverage": c, "n": len(keep), "accuracy": (cm["TP"] + cm["TN"]) / len(keep),
                     "sensitivity": cm["sensitivity"], "specificity": cm["specificity"], "PPV": cm["PPV"],
                     "NPV": cm["NPV"], "unstable_class_pct_all": unstable, "mean_sd_across_repeats": float(np.mean(sd))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- inputs
def find_inputs(dirs):
    files = []
    for d in dirs:
        if os.path.isfile(d):
            files.append(d)
        elif os.path.isdir(d):
            files += sorted(glob.glob(os.path.join(d, "**", "stack_inputs.csv"), recursive=True))
    return sorted(set(files))


def load_patients(cache_root, prefer, cohorts, limit):
    """Patients with a cache entry when caches are attached (the same rows as steps 11-14), else all labelled
    train / val patients from the metadata (scores missing for a patient are imputed)."""
    from .radiomics2 import load_table
    try:
        table, caches, _ = load_table(cache_root, prefer, cohorts, limit)
        return table, caches
    except SystemExit:
        from src.data.metadata import patient_table
        parts = [patient_table([sp], cohorts) for sp in ("train", "val")]
        if limit:
            parts = [t.sample(min(limit, len(t)), random_state=0) for t in parts]
        return pd.concat(parts).reset_index(drop=True), None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", default=[], help="folders / files with stack_inputs.csv (steps 11-14)")
    ap.add_argument("--out", default="runs/trust")
    ap.add_argument("--scores", nargs="*", default=DEFAULT_SCORES,
                    help="level-1 image scores to use ('all' = every s1x_ column found)")
    ap.add_argument("--learners", nargs="*", default=["lr", "ebm", "gbm", "tabpfn"])
    ap.add_argument("--site", action="store_true", help="also score models with the cohort as an input")
    ap.add_argument("--no-kinetic", action="store_true", help="skip the kinetic16 score / mask volume (no caches)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--cohorts", nargs="*", default=["ispy1", "ispy2", "duke"])
    ap.add_argument("--cache-root", nargs="*", default=None)
    ap.add_argument("--prefer", default="v2", choices=["v1", "v2", "raw", "uint8"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log(f"step 1/6: patients, clinical variables, level-1 image scores | args {vars(a)}")
    table, caches = load_patients(a.cache_root, a.prefer, a.cohorts, a.limit)
    d = rcv.Data(table, (table.split == "train").to_numpy(), "protocol")
    tr, va = d.is_train, ~d.is_train
    y = d.y
    clin = clinical_block(table)
    clin_names = _clin_names(table, clin.shape[1])
    blocks, names, mono = [clin, table.log_bbox_vol.to_numpy(float)[:, None]], clin_names + ["log_bbox_volume"], \
        [0] * (clin.shape[1] + 1)
    scores = {}
    if caches is not None and not a.no_kinetic:
        from .stacking import image_basics
        vol, kin = image_basics(table, caches, a.jobs)
        r, o, v = rcv.evaluate([kin], d, "image", False, a.repeats, a.folds)
        scores["s13_kin16"] = (o, v)
        blocks.append(vol[:, None])
        names.append("log_mask_volume")
        mono.append(0)
        log(f"  kinetic16 score: oof {r['oof_auc']:.3f} | val {r.get('val_auc', np.nan):.3f}; mask volume added")
    for f in find_inputs(a.inputs):
        df = pd.read_csv(f, dtype={"pid": str})
        cols = [c for c in df.columns if SCORE_RE.match(c)]
        m = pd.DataFrame({"pid": d.pid, "split": np.where(tr, "train", "val")}).merge(
            df[["pid", "split"] + cols], on="pid", how="left", suffixes=("", "_in"))
        if (m.split_in.notna() & (m.split_in != m.split)).sum():
            log(f"  WARNING {f}: patients with a different split: file skipped")
            continue
        for c in cols:
            if c in scores:                         # the same score in two attached files: keep the first
                continue
            x = m[c].to_numpy(float)
            if np.isnan(x).mean() > 0.2:
                log(f"  {f}: {c} missing for {np.isnan(x).mean():.0%}: skipped")
                continue
            scores[c] = (x[tr], x[va])
            log(f"  {f}: {c} (missing {np.isnan(x).mean():.0%})")
    use = sorted(scores) if a.scores == ["all"] else [s for s in ["s13_kin16"] + list(a.scores) if s in scores]
    S = np.full((len(y), len(use)), np.nan)
    for j, s in enumerate(use):
        S[tr, j], S[va, j] = scores[s]
    Xc = np.hstack(blocks)
    Xi = np.hstack([Xc, logit(S)]) if use else Xc
    names_i, mono_i = names + [f"logit({s})" for s in use], mono + [1] * len(use)
    log(f"  train {int(tr.sum())} | val {int(va.sum())} | clinical inputs {Xc.shape[1]} | image scores used: "
        f"{use if use else 'none (attach step 11-14 outputs)'}")
    variants = [("clinical", Xc, names, mono)]
    if use:
        variants.append(("clinical+images", Xi, names_i, mono_i))
    if a.site:
        site = np.stack([(d.cohort == c).astype(float) for c in ("ispy1", "ispy2")], 1)
        Xs = np.hstack([variants[-1][1], site])
        variants.append((variants[-1][0] + "+site", Xs, variants[-1][2] + ["cohort_ispy1", "cohort_ispy2"],
                         variants[-1][3] + [0, 0]))

    log("step 2/6: learners x input sets, repeated CV")
    learners = available_learners(a.learners)
    log(f"  learners: {learners}")
    from joblib import Parallel, delayed
    jobs = [(vn, ln) for vn, *_ in variants for ln in learners]
    vmap = {vn: (X, nm, mo) for vn, X, nm, mo in variants}
    res_cv = Parallel(n_jobs=min(a.jobs, len(jobs)))(
        delayed(cv_learner)(ln, vmap[vn][0], d, a.repeats, a.folds, vmap[vn][2]) for vn, ln in jobs)
    rl, ol, vl = rcv.lookup(d, a.repeats, a.folds)
    preds, sds, rows = {"subtype_lookup": (ol, vl)}, {}, [{"model": "subtype_lookup", **rl}]
    for (vn, ln), (o, sd, fa, v) in zip(jobs, res_cv):
        k = f"{vn}|{ln}"
        preds[k], sds[k] = (o, v), sd
        rows.append({"model": k, **rcv.metrics(d, o, v, fa)})
        log(f"  {k}: cv {rows[-1]['cv_auc']:.3f} | oof {rows[-1]['oof_auc']:.3f} | val {rows[-1].get('val_auc', np.nan):.3f}")
    for vn, *_ in variants:                                    # the pre-specified ensemble: mean of the learners
        ks = [f"{vn}|{ln}" for ln in learners]
        o = np.mean([preds[k][0] for k in ks], 0)
        v = np.mean([preds[k][1] for k in ks], 0) if va.any() else np.zeros(0)
        preds[f"{vn}|ensemble"], sds[f"{vn}|ensemble"] = (o, v), np.mean([sds[k] for k in ks], 0)
        rows.append({"model": f"{vn}|ensemble", **rcv.metrics(d, o, v)})
        log(f"  {vn}|ensemble: oof {rows[-1]['oof_auc']:.3f} | val {rows[-1].get('val_auc', np.nan):.3f}")
    res = pd.DataFrame(rows)
    main_v = "clinical+images" if use else "clinical"
    FINAL, REF = f"{main_v}|ensemble", "clinical|lr"
    pairs = [("clinical baseline", "subtype lookup -> clinical LR", "subtype_lookup", "clinical|lr"),
             ("learner", "clinical LR -> clinical ensemble", "clinical|lr", "clinical|ensemble")]
    if use:
        pairs += [("image adds to clinical", "clinical LR -> clinical+images LR (= step-13 style stack)",
                   "clinical|lr", "clinical+images|lr"),
                  ("learner", "clinical+images LR -> clinical+images ensemble", "clinical+images|lr", FINAL),
                  ("final vs clinical", "clinical ensemble -> final", "clinical|ensemble", FINAL)]
    pairs += [("final vs lookup", "subtype lookup -> final", "subtype_lookup", FINAL)]
    if a.site:
        sv = variants[-1][0]
        pairs.append(("site shortcut", f"final -> {sv} ensemble", FINAL, f"{sv}|ensemble"))
    cmp = rcv.compare(pairs, d, preds)

    log("step 3/6: calibration, thresholds, subgroups, fairness, decision curve, conformal")
    p_oof, p_val = calibrate(preds[FINAL][0], y[tr], preds[FINAL][1])
    thr = thresholds_on(y[tr], p_oof)
    groups = group_columns(table)
    g_tr, g_va = {k: v[tr] for k, v in groups.items()}, {k: v[va] for k, v in groups.items()}
    sub = pd.concat([subgroup_table(y[tr], p_oof, g_tr, thr["youden"], "oof"),
                     subgroup_table(y[va], p_val, g_va, thr["youden"], "val") if va.any() else pd.DataFrame()])
    eo = equalized_odds(sub)
    conf_rows = []
    for where, yy, pp in (("oof", y[tr], p_oof), ("val", y[va], p_val)):
        if not len(yy):
            continue
        for tn, t in thr.items():
            conf_rows.append({"set": where, "operating_point": tn, "threshold": t, **confusion(yy, pp, t)})
    conf = pd.DataFrame(conf_rows)
    cal_rows = []
    for where, yy, pp, coh in (("oof", y[tr], p_oof, d.cohort[tr]), ("val", y[va], p_val, d.cohort[va])):
        for c in ["all"] + d.cohorts:
            m = np.ones(len(yy), bool) if c == "all" else coh == c
            if m.sum() < 10:
                continue
            ci, sl = cal_slope_intercept(yy[m], pp[m])
            cal_rows.append({"set": where, "cohort": c, "n": int(m.sum()), "observed": float(yy[m].mean()),
                             "predicted": float(pp[m].mean()), "cal_intercept": ci, "cal_slope": sl,
                             "brier": stats.brier(yy[m], pp[m]), "ece": stats.ece(yy[m], pp[m])})
    cal = pd.DataFrame(cal_rows)
    dca = decision_curve(y[tr], p_oof)
    cp = conformal(y[tr].astype(int), p_oof, p_val, y[va].astype(int)) if va.any() else pd.DataFrame()
    sel = selective(y[tr], p_oof, sds[FINAL], thr["youden"])

    log("step 4/6: explanations (coefficients, permutation importance, EBM shape functions)")
    Xf, nf, mf = vmap[main_v]
    imp = explain(Xf, nf, mf, d, learners, out, plt, preds[FINAL][1] if va.any() else None)

    log("step 5/6: leave-one-cohort-out (train on two cohorts, score the third)")
    loco = loco_table(variants, learners, d, vmap)

    log("step 6/6: write the outputs and the trust report")
    res.to_csv(out / "results.csv", index=False)
    cmp.to_csv(out / "comparisons.csv", index=False)
    sub.to_csv(out / "subgroups.csv", index=False)
    eo.to_csv(out / "equalized_odds.csv", index=False)
    conf.to_csv(out / "confusion.csv", index=False)
    cal.to_csv(out / "calibration.csv", index=False)
    dca.to_csv(out / "decision_curve.csv", index=False)
    cp.to_csv(out / "conformal.csv", index=False)
    sel.to_csv(out / "selective.csv", index=False)
    imp.to_csv(out / "importance.csv", index=False)
    loco.to_csv(out / "loco.csv", index=False)
    preds["final_calibrated"] = (p_oof, p_val)
    o_df, v_df = rcv.preds_frames(d, preds)
    o_df.assign(final_sd_across_repeats=sds[FINAL]).to_csv(out / "oof_preds.csv", index=False)
    v_df.to_csv(out / "val_preds.csv", index=False)
    plots(y, tr, va, d, p_oof, p_val, dca, out, plt)
    report(out, a, d, res, cmp, sub, eo, conf, cal, dca, cp, sel, imp, loco, thr, use, learners, FINAL, REF)
    log(f"done -> {out}")
    return res


def _clin_names(table, n):
    names = []
    for c in ("age", "menopause", "race_white", "race_black"):
        names += [c, c + "_missing"]
    names += ["HR", "HER2"]
    v = {}
    for c in ("age", "menopause", "race_white", "race_black"):
        x = pd.to_numeric(table[c], errors="coerce") if c in table else pd.Series(np.nan, index=table.index)
        v[c], v[c + "_missing"] = x.to_numpy(float), x.isna().to_numpy(float)
    v["HR"], v["HER2"] = table.HR.astype(float).fillna(0.5).to_numpy(), table.HER2.astype(float).fillna(0.5).to_numpy()
    kept = [k for k in names if np.nanstd(v[k]) > 0]       # clinical_block drops constant columns the same way
    return kept if len(kept) == n else [f"clin_{i}" for i in range(n)]


def explain(X, names, mono, d, learners, out, plt, val_final):
    """Standardised LR coefficients with bootstrap CIs; permutation importance (AUC drop on val) of the final
    ensemble; EBM term importances and the shape plots of the 6 most important terms."""
    tr, va = np.flatnonzero(d.is_train), np.flatnonzero(~d.is_train)
    y = d.y
    rows = []
    rng = np.random.default_rng(0)
    coefs = []
    for b in range(200):
        i = rng.choice(tr, len(tr))
        _, m, _ = fit_predict("lr", X[i], y[i], X[va[:1]] if len(va) else X[i[:1]], return_model=True)
        coefs.append(np.ravel(m.coef_))
    coefs = np.array(coefs)
    _, m_lr, _ = fit_predict("lr", X[tr], y[tr], X[tr[:1]], return_model=True)
    for j, n in enumerate(names):
        rows.append({"method": "lr_std_coef", "feature": n, "value": float(np.ravel(m_lr.coef_)[j]),
                     "ci_lo": float(np.quantile(coefs[:, j], 0.025)), "ci_hi": float(np.quantile(coefs[:, j], 0.975))})
    if len(va) and val_final is not None:
        models = {ln: fit_predict(ln, X[tr], y[tr], X[va], mono, return_model=True) for ln in learners}

        def ens(Xv):
            ps = []
            for ln, (_, m, (med, mu, sd)) in models.items():
                Xi = np.where(np.isnan(Xv), med, Xv)
                Zi = np.clip((Xi - mu) / sd, -8, 8)
                ps.append(m.predict_proba(Zi if ln in ("lr", "tabpfn") else Xi)[:, 1])
            return np.mean(ps, 0)
        base = stats.auc(y[va], ens(X[va]))
        for j, n in enumerate(names):
            drops = []
            for r in range(10):
                Xp = X[va].copy()
                Xp[:, j] = Xp[rng.permutation(len(va)), j]
                drops.append(base - stats.auc(y[va], ens(Xp)))
            rows.append({"method": "permutation_auc_drop_val", "feature": n, "value": float(np.mean(drops)),
                         "ci_lo": float(np.quantile(drops, 0.05)), "ci_hi": float(np.quantile(drops, 0.95))})
        if "ebm" in models:
            m = models["ebm"][1]
            try:
                imps = m.term_importances()
                tn = [t.replace("feature_", "") for t in m.term_names_]

                def nice(t):
                    return " x ".join(names[int(k)] if k.isdigit() and int(k) < len(names) else k
                                      for k in t.split(" & "))
                for t, v in zip(tn, imps):
                    rows.append({"method": "ebm_term_importance", "feature": nice(t), "value": float(v),
                                 "ci_lo": np.nan, "ci_hi": np.nan})
                top = np.argsort(imps)[::-1][:6]
                fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
                for ax, k in zip(axes.ravel(), top):
                    g = m.explain_global().data(int(k))
                    if g is None or "scores" not in g or np.ndim(g["scores"]) != 1:
                        ax.set_title(nice(tn[k]) + " (interaction)", fontsize=8)
                        ax.axis("off")
                        continue
                    xs = g["names"]
                    sc = np.asarray(g["scores"])
                    if len(xs) == len(sc) + 1:
                        ax.step(np.asarray(xs[:-1], float), sc, where="post")
                    else:
                        ax.bar(range(len(sc)), sc)
                        ax.set_xticks(range(len(sc)), [str(x) for x in xs[:len(sc)]], fontsize=7)
                    ax.axhline(0, color="grey", lw=0.6)
                    ax.set_title(nice(tn[k]), fontsize=9)
                    ax.set_ylabel("log-odds of pCR", fontsize=8)
                fig.suptitle("EBM shape functions: how each input moves the predicted log-odds of pCR")
                plt.tight_layout()
                plt.savefig(out / "ebm_shapes.png", dpi=120)
                plt.close(fig)
            except Exception as e:
                log(f"  EBM explanation skipped: {type(e).__name__}: {e}")
    return pd.DataFrame(rows)


def loco_table(variants, learners, d, vmap):
    """Train on the train-split patients of two cohorts; score every labelled train + val patient of the third.
    Caveat: the level-1 image scores came from models that saw the held-out cohort's other patients, so this is a
    test of the level-2 model's transfer, not a full external validation of the image models."""
    rows = []
    for vn, *_ in variants:
        if vn.endswith("+site"):                    # the held-out cohort's site column would be all zeros
            continue
        X = vmap[vn][0]
        for c in d.cohorts:
            A = np.flatnonzero(d.is_train & (d.cohort != c))
            B = np.flatnonzero(d.cohort == c)
            if len(set(d.y[B])) < 2 or len(A) < 50:
                continue
            ps = [fit_predict(ln, X[A], d.y[A], X[B], vmap[vn][2]) for ln in learners]
            p = np.mean(ps, 0)
            ci, sl = cal_slope_intercept(d.y[B], p)
            rows.append({"inputs": vn, "held_out": c, "n": len(B), "pCR+": int(d.y[B].sum()),
                         "auc": stats.auc(d.y[B], p), "observed": float(d.y[B].mean()), "predicted": float(p.mean()),
                         "cal_intercept": ci, "cal_slope": sl})
    return pd.DataFrame(rows)


def plots(y, tr, va, d, p_oof, p_val, dca, out, plt):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for where, yy, pp, coh in (("OOF", y[tr], p_oof, d.cohort[tr]), ("val", y[va], p_val, d.cohort[va])):
        if not len(yy):
            continue
        ax = axes[0] if where == "OOF" else axes[1]
        for c in ["all"] + d.cohorts:
            m = np.ones(len(yy), bool) if c == "all" else coh == c
            if m.sum() < 20:
                continue
            q = np.unique(np.quantile(pp[m], np.linspace(0, 1, 6 if c != "all" else 11)))
            idx = np.clip(np.digitize(pp[m], q[1:-1]), 0, len(q) - 2)
            xs = [pp[m][idx == b].mean() for b in range(len(q) - 1) if (idx == b).any()]
            ys = [yy[m][idx == b].mean() for b in range(len(q) - 1) if (idx == b).any()]
            ax.plot(xs, ys, "o-", lw=2.2 if c == "all" else 1, label=c)
        ax.plot([0, 1], [0, 1], "k--", lw=0.7)
        ax.set(xlim=(0, 0.8), ylim=(0, 0.8), xlabel="predicted P(pCR)", ylabel="observed pCR rate",
               title=f"calibration ({where})")
        ax.legend(fontsize=8)
    axes[2].plot(dca.threshold, dca.net_benefit_model, label="final model")
    axes[2].plot(dca.threshold, dca.net_benefit_all, label="treat all as pCR")
    axes[2].plot(dca.threshold, dca.net_benefit_none, label="treat none")
    axes[2].set(ylim=(-0.05, max(0.35, float(dca.net_benefit_model.max()) + 0.02)), xlabel="threshold probability",
                ylabel="net benefit", title="decision curve (OOF)")
    axes[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "calibration_decision_curve.png", dpi=120)
    plt.close(fig)


def verdicts(res, cmp, sub, eo, cal, loco, cp, sel, FINAL):
    """Plain-language trust statements, each with the number behind it."""
    v = []
    r = res.set_index("model")
    if FINAL in r.index:
        f = r.loc[FINAL]
        v.append(f"Overall discrimination: OOF AUC {f.oof_auc:.3f} (95% CI {f.oof_ci_lo:.2f}-{f.oof_ci_hi:.2f}), "
                 f"val AUC {f.get('val_auc', np.nan):.3f} ({f.get('val_ci_lo', np.nan):.2f}-{f.get('val_ci_hi', np.nan):.2f}).")
    for _, c in cmp.iterrows():
        sig = "significant" if c.oof_p < 0.05 else "not significant"
        v.append(f"{c.comparison}: {c.oof_diff:+.3f} OOF (p {c.oof_p:.3f}, {sig}); val {c.val_diff:+.3f} (p {c.val_p:.2f}).")
    s = sub[(sub.set == "oof")]
    for _, t in s.iterrows():
        if t.grouping in ("cohort", "subtype") and t.auc == t.auc:
            flag = "TRUSTWORTHY ranking" if t.auc_ci_lo > 0.55 else ("WEAK: not reliably better than chance"
                                                                       if t.auc_ci_lo <= 0.5 else "MODEST")
            v.append(f"{t.grouping} = {t.group} (n {t.n}, pCR+ {t['pCR+']}): AUC {t.auc:.3f} "
                     f"({t.auc_ci_lo:.2f}-{t.auc_ci_hi:.2f}) -> {flag}.")
    for _, c in cal[cal.set == "oof"].iterrows():
        if c.cal_slope == c.cal_slope:
            state = ("well calibrated" if abs(c.cal_slope - 1) < 0.2 and abs(c.cal_intercept) < 0.2 else
                     "OVER-CONFIDENT (too extreme)" if c.cal_slope < 0.8 else
                     "UNDER-CONFIDENT (too timid)" if c.cal_slope > 1.2 else "MIS-CALIBRATED IN THE LARGE")
            v.append(f"calibration, {c.cohort}: slope {c.cal_slope:.2f}, intercept {c.cal_intercept:+.2f}, observed "
                     f"{c.observed:.2f} vs predicted {c.predicted:.2f} -> {state}.")
    for _, e in eo[eo.set == "oof"].iterrows():
        v.append(f"fairness by {e.grouping}: sensitivity gap {e.tpr_gap:.2f}, false-positive-rate gap "
                 f"{e.fpr_gap:.2f}, worst group {e.worst_auc_group} (AUC gap {e.auc_gap:.2f}).")
    for _, l in loco.iterrows():
        v.append(f"unseen site, {l.inputs}, held-out {l.held_out}: AUC {l.auc:.3f}, observed {l.observed:.2f} vs "
                 f"predicted {l.predicted:.2f} (calibration slope {l.cal_slope:.2f}).")
    for _, c in cp.iterrows():
        v.append(f"conformal (alpha {c.alpha}): coverage {c.coverage:.2f}; the model can make a confident single "
                 f"call for {c.confident_pct:.0%} of val patients and must say 'uncertain' for {c.uncertain_pct:.0%}.")
    if len(sel):
        v.append(f"stability: {sel.unstable_class_pct_all.iloc[0]:.0%} of patients sit so close to the threshold that "
                 f"their class could flip when the training data change (mean SD across repeats "
                 f"{sel.mean_sd_across_repeats.iloc[0]:.3f}); answering only for the most certain 60% gives accuracy "
                 f"{sel.accuracy.iloc[-1]:.2f} vs {sel.accuracy.iloc[0]:.2f} for everyone.")
    return v


def report(out, a, d, res, cmp, sub, eo, conf, cal, dca, cp, sel, imp, loco, thr, use, learners, FINAL, REF):
    show = ["model"] + rcv.key_cols(d)
    lines = [f"# Step 15: the final model and its trust report ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Train {int(d.is_train.sum())} (OOF, {a.repeats} x {a.folds}-fold CV) / val {int((~d.is_train).sum())}. "
             f"Learners: {', '.join(learners)} (final = their plain mean, then Platt-calibrated on OOF). Image scores: "
             f"{', '.join(['s13_kin16'] + [u for u in use if u != 's13_kin16']) if use else 'none'}. "
             f"Final model: `{FINAL}`. Thresholds (chosen on OOF): " +
             ", ".join(f"{k} {v:.3f}" for k, v in thr.items()) + ".", "",
             "## Trust verdicts (plain language)", ""] + [f"- {s}" for s in verdicts(res, cmp, sub, eo, cal, loco, cp,
                                                                                    sel, FINAL)] + [
             "", "## 1. Discrimination: every model", "", rcv.md_table(res[[c for c in show if c in res]]), "",
             "## 2. Paired comparisons (b - a, same patients)", "",
             rcv.md_table(cmp.drop(columns=["question", "a", "b"])) if len(cmp) else "(none)", "",
             "## 3. Confusion matrices at the OOF-chosen operating points", "", rcv.md_table(conf), "",
             "## 4. Subgroups (Youden threshold): AUC, calibration, TP / FP / TN / FN", "", rcv.md_table(sub), "",
             "## 5. Fairness: equalized-odds gaps", "",
             "Gaps by subtype are expected (pCR rates differ ~3x between subtypes, so one threshold flags HER2+ / TN far "
             "more often); the gaps that question fairness are those by age, menopause, race and cohort.", "", rcv.md_table(eo) if len(eo) else "(too few groups)", "",
             "## 6. Calibration by cohort", "", rcv.md_table(cal), "",
             "## 7. Decision curve (OOF): net benefit vs treat-all / treat-none", "", rcv.md_table(dca), "",
             "## 8. Uncertainty: conformal prediction sets (val) and selective prediction (OOF)", "",
             rcv.md_table(cp) if len(cp) else "(no val)", "", rcv.md_table(sel), "",
             "## 9. Explanations", "", rcv.md_table(imp), "",
             "## 10. Leave-one-cohort-out", "", rcv.md_table(loco) if len(loco) else "(not enough data)", ""]
    (out / "TRUST_REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]), flush=True)


if __name__ == "__main__":
    main()
