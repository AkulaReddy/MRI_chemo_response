"""Step 18: does the model survive real-world variation, and what do we do when it is unsure?

    python -m src.vitonly.robust18 --inputs <step 11-15 output folders> --out runs/s18

The professor's questions, and the table that answers each:
  * "is it robust under perturbation? can it withstand noise?"         -> perturbation_tabular.csv, perturbation_image.csv
  * "does it remain reliable under real-world variation? OOD problem"  -> loco.csv (unseen site), domain_shift.csv,
                                                                          ood_detection.csv, ood_vs_error.csv
  * "why might a model be uncertain? data vs model vulnerability"      -> uncertainty_groups.csv (aleatoric vs epistemic),
                                                                          uncertainty_drivers.csv, learning_curve.csv
  * "cohort-dependency uncertainty"                                    -> cohort_heterogeneity.csv
  * "threshold? how to treat? how far is it considerable?"             -> thresholds.csv, cost_thresholds.csv, zones.csv,
                                                                          coverage_curve.csv, envelope.csv

The model analysed is the step-15 kind: clinical + tumour size + the out-of-fold image scores (design.py), logistic
regression + gradient boosting, bootstrap-bagged (so every patient gets a spread of predictions = the model's own
disagreement), Platt-calibrated on OOF. All predictions are out-of-fold (5-fold CV on train) or from a refit on all
train (val); perturbations are applied to the HELD-OUT patients only, the model is never re-trained on perturbed data.
Test split never read.

Definitions used throughout
  aleatoric (data) uncertainty    mean over the bagged models of the binary entropy of their calibrated P(pCR): what
                                  stays uncertain even if the model were known exactly (noisy labels, missing information).
  epistemic (model) uncertainty   mutual information = entropy of the mean prediction - mean entropy (BALD; Houlsby 2011):
                                  disagreement between equally plausible models fitted to resampled training data.
                                  It is the part more / better data can shrink; a learning curve shows how much is left.
"""
from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import src

src.hide_broken_torchaudio()
from src import stats  # noqa: E402

from . import design as dz  # noqa: E402
from . import rcv, trust  # noqa: E402
from .explain17 import hm_se, op_row, wilson  # noqa: E402
from .stacking import logit  # noqa: E402

T0 = time.time()


def log(msg):
    print(f"[robust18 {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


def H(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


# ------------------------------------------------------------------------------------- bagged, calibrated model
def _members(Xa, ya, Xb, learners, mono, B, rng, seed):
    """B bootstrap fits of every learner on (Xa, ya); predictions for each row set in Xb (a list) -> list of (B*L, n)."""
    outs = [[] for _ in Xb]
    for b in range(B):
        i = rng.choice(len(Xa), len(Xa))
        if len(set(ya[i])) < 2:
            continue
        for ln in learners:
            stacked = np.vstack(Xb)
            p = trust.fit_predict(ln, Xa[i], ya[i], stacked, mono, seed + b)
            s = 0
            for k, xb in enumerate(Xb):
                outs[k].append(p[s:s + len(xb)])
                s += len(xb)
    return [np.array(o) for o in outs]


def bagged_predictions(Xd, learners, B_oof=8, B_val=24, folds=5, seed=0):
    """(P_oof (members, n_train), P_val (members, n_val)): out-of-fold bootstrap-ensemble predictions."""
    d, X = Xd.d, Xd.X
    tr, va = np.flatnonzero(d.is_train), np.flatnonzero(~d.is_train)
    pos = {r: i for i, r in enumerate(tr)}
    rng = np.random.default_rng(seed)
    P = np.full((B_oof * len(learners), len(tr)), np.nan)
    for k, (A, Bt) in enumerate(rcv.outer_folds(d, 1, folds, seed)):
        (m,) = _members(X[A], d.y[A], [X[Bt]], learners, Xd.mono, B_oof, rng, seed + 100 * k)
        cols = [pos[i] for i in Bt]
        P[:len(m)][:, cols] = m
    Pv = np.zeros((0, len(va)))
    if len(va):
        (Pv,) = _members(X[tr], d.y[tr], [X[va]], learners, Xd.mono, B_val, rng, seed + 999)
    return P, Pv


def calibrated(P_oof, P_val, y_tr):
    """Platt calibration fitted on the OOF mean; applied to every member (monotone, so ranks are unchanged)."""
    mean_o = np.nanmean(P_oof, 0)
    pl = trust.platt_fit(mean_o, y_tr)
    def f(p):
        out = np.full(p.shape, np.nan)
        ok = ~np.isnan(p)
        out[ok] = pl.predict_proba(logit(p[ok]).reshape(-1, 1))[:, 1]
        return out
    co, cv_ = f(P_oof), (f(P_val) if len(P_val) else P_val)
    mean_cal_oof, mean_cal_val = trust.calibrate(mean_o, y_tr, np.nanmean(P_val, 0) if len(P_val) else np.zeros(0))
    return co, cv_, mean_cal_oof, mean_cal_val


def uncertainty_parts(M):
    """Members (m, n) of calibrated probabilities -> total, aleatoric, epistemic (mutual information, bits) and SD."""
    mean = np.nanmean(M, 0)
    total = H(mean)
    alea = np.nanmean(H(M), 0)
    return total, alea, np.maximum(total - alea, 0), np.nanstd(M, 0)


# ----------------------------------------------------------------------------------------- tabular perturbation
def _col(names, key):
    return [i for i, n in enumerate(names) if n == key or n.startswith(key)]


def perturbation_specs(names):
    """name -> function(X, rng, sd) returning a perturbed copy. Strengths are in the names."""
    age, vol = _col(names, "age"), [i for i, n in enumerate(names) if n.startswith("log_")]
    age = [i for i in age if names[i] == "age"]
    img = [i for i, n in enumerate(names) if n.startswith("logit(")]
    hr, her2 = [i for i, n in enumerate(names) if n == "HR"], [i for i, n in enumerate(names) if n == "HER2"]
    dem = [i for i, n in enumerate(names) if n.startswith(("age", "race", "menopause")) and not n.endswith("_missing")]
    specs = {}

    def add_noise(cols, scale, per_sd):
        def f(X, rng, sd):
            Y = X.copy()
            for c in cols:
                Y[:, c] = Y[:, c] + rng.normal(0, scale * (sd[c] if per_sd else 1.0), len(Y))
            return Y
        return f

    def flip(cols, frac):
        def f(X, rng, sd):
            Y = X.copy()
            m = rng.random(len(Y)) < frac
            for c in cols:
                v = Y[:, c]
                Y[m, c] = np.where((v == 0) | (v == 1), 1 - v, v)[m]
            return Y
        return f

    def missing(cols):
        def f(X, rng, sd):
            Y = X.copy()
            Y[:, cols] = np.nan
            return Y
        return f
    if age:
        for s in (2, 5, 10):
            specs[f"age error sd {s} years"] = ("input noise", add_noise(age, s, False))
    for s in (0.1, 0.25, 0.5):
        if vol:
            specs[f"tumour-size error sd {s} (log; {int(round(100 * (np.exp(s) - 1)))}%)"] = ("input noise", add_noise(vol, s, False))
    if img:
        for s in (0.25, 0.5, 1.0):
            specs[f"image-score noise {s} SD"] = ("score noise", add_noise(img, s, True))
        specs["image scores missing"] = ("missing data", missing(img))
    if hr:
        for fr in (0.05, 0.10, 0.20):
            specs[f"HR / HER2 misclassified in {int(fr * 100)}%"] = ("receptor error", flip(hr + her2, fr))
    if dem:
        specs["age / menopause / race missing"] = ("missing data", missing(dem))

    def combined(X, rng, sd):
        Y = X.copy()
        for f in (add_noise(vol, 0.25, False) if vol else None, add_noise(age, 5, False) if age else None,
                  flip(hr + her2, 0.05) if hr else None, add_noise(img, 0.5, True) if img else None):
            if f is not None:
                Y = f(Y, rng, sd)
        return Y
    specs["realistic mix: size 28%, age 5y, receptors 5%, image 0.5 SD"] = ("combined", combined)
    return specs


def tabular_perturbations(Xd, learners, folds=5, draws=4, seed=0):
    """Cross-fitted robustness: fit on the training folds, score the held-out fold clean and perturbed (the same
    patients, `draws` random draws), pool the folds -> AUC on all ~1,100 train patients; the same on val."""
    d, X = Xd.d, Xd.X
    tr, va = np.flatnonzero(d.is_train), np.flatnonzero(~d.is_train)
    specs = perturbation_specs(Xd.names)
    rng = np.random.default_rng(seed)
    sd = np.nanstd(X[tr], 0)
    keys = [(n, k) for n in specs for k in range(draws)]
    pos = {r: i for i, r in enumerate(tr)}
    oof = {"clean": np.full(len(tr), np.nan)}
    oof.update({kk: np.full(len(tr), np.nan) for kk in keys})

    def predict(Xa, ya, tests):
        stacked = np.vstack(tests)
        ps = np.mean([trust.fit_predict(ln, Xa, ya, stacked, Xd.mono, seed) for ln in learners], 0)
        out, s = [], 0
        for t in tests:
            out.append(ps[s:s + len(t)])
            s += len(t)
        return out
    for k, (A, B) in enumerate(rcv.outer_folds(d, 1, folds, seed)):
        tests = [X[B]] + [specs[n][1](X[B], rng, sd) for n, _ in keys]
        res = predict(X[A], d.y[A], tests)
        cols = [pos[i] for i in B]
        oof["clean"][cols] = res[0]
        for kk, r in zip(keys, res[1:]):
            oof[kk][cols] = r
    val = {}
    if len(va):
        tests = [X[va]] + [specs[n][1](X[va], rng, sd) for n, _ in keys]
        res = predict(X[tr], d.y[tr], tests)
        val["clean"] = res[0]
        val.update({kk: r for kk, r in zip(keys, res[1:])})
    y_tr, y_va = d.y[tr], d.y[va]
    thr = trust.thresholds_on(y_tr, oof["clean"])["youden"]
    rows = []
    for where, P, y in (("oof", oof, y_tr), ("val", val, y_va)):
        if not len(y):
            continue
        clean = P["clean"]
        a0 = stats.auc(y, clean)
        for n, (fam, _) in specs.items():
            aucs, dels, flips, rhos = [], [], [], []
            for k in range(draws):
                pp = P[(n, k)]
                aucs.append(stats.auc(y, pp))
                dels.append(np.mean(np.abs(pp - clean)))
                flips.append(np.mean((pp >= thr) != (clean >= thr)))
                rhos.append(pd.Series(pp).corr(pd.Series(clean), method="spearman"))
            dd = rcv.paired(y, clean, P[(n, 0)], 500)
            rows.append({"set": where, "family": fam, "perturbation": n, "auc_clean": a0, "auc_perturbed": float(np.mean(aucs)),
                         "auc_change": float(np.mean(aucs) - a0), "auc_change_sd_over_draws": float(np.std(aucs)),
                         "paired_ci_lo": dd[1], "paired_ci_hi": dd[2], "paired_p": dd[3],
                         "mean_abs_change_in_probability": float(np.mean(dels)), "class_flips_pct": float(np.mean(flips)),
                         "rank_correlation_with_clean": float(np.mean(rhos))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ image perturbation
def image_context(Xd, a):
    """Volumes, frozen-encoder embeddings and the cross-fitted probe (None if no caches / encoder)."""
    import torch

    from . import imgprobe as ip
    from . import resid3d
    path = resid3d.find_ssl_weights(a.encoder)
    if Xd.caches is None or path is None:
        log("  image analyses skipped: " + ("no caches attached" if Xd.caches is None else
                                             "no encoder_ssl.pt found (attach the step-13 output)"))
        return None
    dev = torch.device("cuda:0" if torch.cuda.is_available() and not a.cpu else "cpu")
    enc = ip.load_encoder(path, dev)
    X8, ok = ip.volumes(Xd.table, Xd.caches, a.workers, os.path.join(a.out, "volumes.npz") if a.cache_volumes else None)
    d = Xd.d
    E = ip.embed_float(enc, X8.float() / 255.0, dev)
    probes = ip.ProbeSet(E, d.y, d.is_train, np.char.add(d.cohort, d.y.astype(int).astype(str)))
    return {"ip": ip, "enc": enc, "dev": dev, "X8": X8, "ok": ok, "E": E, "probes": probes}


def image_perturbations(Xd, ctx, n_patients, seed=0):
    ip, d = ctx["ip"], Xd.d
    rng = np.random.default_rng(seed)
    va = np.flatnonzero(~d.is_train & ctx["ok"])
    trn = np.flatnonzero(d.is_train & ctx["ok"])
    sel = np.sort(np.r_[va, rng.choice(trn, min(max(n_patients - len(va), 0), len(trn)), replace=False)])
    y = d.y[sel]
    clean = ctx["probes"].score(ctx["E"][sel], sel)
    tr_all = np.flatnonzero(d.is_train & ctx["ok"])
    thr = trust.thresholds_on(d.y[tr_all], ctx["probes"].score(ctx["E"][tr_all], tr_all))["youden"]
    sd_clean = float(np.std(clean)) or 1.0
    a0 = stats.auc(y, clean)
    rows = []
    for name, (fam, _) in ip.PERTURBATIONS.items():
        xs = []
        for s in range(0, len(sel), 32):
            xs.append(ip.perturb(ctx["X8"][sel[s:s + 32]], name, seed=seed + s))
        import torch
        Ep = ip.embed_float(ctx["enc"], torch.cat(xs), ctx["dev"])
        sc = ctx["probes"].score(Ep, sel)
        dd = rcv.paired(y, clean, sc, 500)
        rows.append({"family": fam, "perturbation": name, "n_patients": len(sel), "auc_clean": a0, "auc_perturbed": stats.auc(y, sc),
                     "auc_change": stats.auc(y, sc) - a0, "paired_ci_lo": dd[1], "paired_ci_hi": dd[2], "paired_p": dd[3],
                     "mean_abs_change_in_logit_per_SD": float(np.mean(np.abs(sc - clean)) / sd_clean),
                     "class_flips_pct": float(np.mean((sc >= thr) != (clean >= thr))),
                     "rank_correlation_with_clean": float(pd.Series(sc).corr(pd.Series(clean), method="spearman"))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------- OOD
def _numeric_cols(X):
    return [j for j in range(X.shape[1]) if len(np.unique(X[~np.isnan(X[:, j]), j])) >= 5]


def _maha_fit(Z):
    from sklearn.covariance import LedoitWolf
    return LedoitWolf().fit(Z)


def _prep(X, cols, fit_rows):
    med = np.nanmedian(X[fit_rows][:, cols], 0)
    Z = np.where(np.isnan(X[:, cols]), med, X[:, cols])
    mu, sd = Z[fit_rows].mean(0), Z[fit_rows].std(0) + 1e-9
    return (Z - mu) / sd


def mahalanobis_scores(F, fit_rows):
    """Distance of every row of F to the distribution of the fit rows (Ledoit-Wolf shrunk covariance)."""
    Z = _prep(F, list(range(F.shape[1])), fit_rows)
    return np.sqrt(_maha_fit(Z[fit_rows]).mahalanobis(Z))


def domain_shift(Xd, E=None, seed=0):
    """How easily can a classifier tell the cohorts apart from the model inputs (and the image embedding)? AUC of
    'this cohort vs the others' (5-fold CV). High = a large covariate shift, so an easy shortcut for any model."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    d = Xd.d
    rows = []
    sets = {"model inputs (clinical, size, scores)": Xd.X}
    if E is not None:
        sets["image embedding (3D encoder)"] = E
    for nm, F in sets.items():
        cols = _numeric_cols(F)
        Z = _prep(F, cols, np.flatnonzero(d.is_train))
        for c in d.cohorts:
            yy = (d.cohort == c).astype(int)
            if yy.sum() < 10 or (1 - yy).sum() < 10:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = cross_val_predict(LogisticRegression(C=0.1, max_iter=2000), Z, yy,
                                      cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
            rows.append({"features": nm, "cohort": c, "n": int(yy.sum()), "auc_cohort_vs_rest": stats.auc(yy, p)})
    return pd.DataFrame(rows)


def loco(Xd, learners, seed=0):
    """Train on the train patients of two cohorts, score every labelled patient of the third; also OOD detection."""
    d, X = Xd.d, Xd.X
    cols = _numeric_cols(X)
    rng = np.random.default_rng(seed)
    rows, det, err = [], [], []
    for c in d.cohorts:
        A = np.flatnonzero(d.is_train & (d.cohort != c))
        B = np.flatnonzero(d.cohort == c)
        if len(set(d.y[B])) < 2 or len(A) < 50:
            continue
        p = np.mean([trust.fit_predict(ln, X[A], d.y[A], X[B], Xd.mono, seed) for ln in learners], 0)
        ci, sl = trust.cal_slope_intercept(d.y[B], p)
        # local recalibration: intercept-only update on a random 25% of the new site, scored on the other 75%
        m = rng.random(len(B)) < 0.25
        recal = p.copy()
        if m.sum() >= 15 and len(set(d.y[B][m])) == 2 and (~m).sum() >= 15:
            from sklearn.linear_model import LogisticRegression
            lr = LogisticRegression(C=1e4, max_iter=2000).fit(logit(p[m]).reshape(-1, 1), d.y[B][m])
            recal = lr.predict_proba(logit(p).reshape(-1, 1))[:, 1]
        rows.append({"held_out": c, "n": len(B), "pCR+": int(d.y[B].sum()), "auc": stats.auc(d.y[B], p), "observed": float(d.y[B].mean()),
                     "predicted": float(p.mean()), "cal_intercept": ci, "cal_slope": sl, "brier": stats.brier(d.y[B], p),
                     "ece": stats.ece(d.y[B], p), "ece_after_local_recalibration": stats.ece(d.y[B][~m], recal[~m]),
                     "brier_after_local_recalibration": stats.brier(d.y[B][~m], recal[~m])})
        # OOD detection: fit the distance on the other cohorts' train patients (80%), hold out 20% as in-distribution
        fit = A[rng.random(len(A)) < 0.8]
        idr = np.setdiff1d(A, fit)
        dist = mahalanobis_scores(X[:, cols], fit)
        if len(idr) >= 10:
            lab = np.r_[np.zeros(len(idr)), np.ones(len(B))]
            det.append({"held_out": c, "n_in_distribution": len(idr), "n_ood": len(B),
                        "auc_detect_ood": stats.auc(lab, np.r_[dist[idr], dist[B]]),
                        "median_distance_in": float(np.median(dist[idr])), "median_distance_ood": float(np.median(dist[B]))})
        e = np.abs(d.y[B] - p)
        far = dist[B] >= np.median(dist[B])
        err.append({"held_out": c, "spearman_distance_vs_error": float(pd.Series(dist[B]).corr(pd.Series(e), method="spearman")),
                    "auc_near_half": stats.auc(d.y[B][~far], p[~far]) if len(set(d.y[B][~far])) == 2 else np.nan,
                    "auc_far_half": stats.auc(d.y[B][far], p[far]) if len(set(d.y[B][far])) == 2 else np.nan,
                    "brier_near_half": stats.brier(d.y[B][~far], p[~far]), "brier_far_half": stats.brier(d.y[B][far], p[far])})
    return pd.DataFrame(rows), pd.DataFrame(det), pd.DataFrame(err)


# ------------------------------------------------------------------------------------------------ uncertainty
def uncertainty_groups(table, tot, ale, epi, sd, where):
    g = trust.group_columns(table)
    rows = []
    for gname, v in g.items():
        for level in sorted(set(v)):
            m = v == level
            if m.sum() >= 10:
                rows.append({"set": where, "grouping": gname, "group": level, "n": int(m.sum()),
                             "total_bits": float(np.mean(tot[m])), "aleatoric_bits": float(np.mean(ale[m])),
                             "epistemic_bits": float(np.mean(epi[m])), "member_sd": float(np.mean(sd[m]))})
    rows.append({"set": where, "grouping": "ALL", "group": "all", "n": len(tot), "total_bits": float(np.mean(tot)),
                 "aleatoric_bits": float(np.mean(ale)), "epistemic_bits": float(np.mean(epi)), "member_sd": float(np.mean(sd))})
    return pd.DataFrame(rows)


def uncertainty_drivers(Xd, rows, sd, dist):
    """What kind of patient is model-uncertain? OLS of the bagged models' SD on standardised patient properties."""
    import statsmodels.api as sm
    t = Xd.table.loc[rows].reset_index(drop=True)
    X = pd.DataFrame({"tumour size (log volume), +1 SD": (t.log_bbox_vol - t.log_bbox_vol.mean()) / (t.log_bbox_vol.std() + 1e-9),
                      "unusual input pattern (OOD distance), +1 SD": (dist - dist.mean()) / (dist.std() + 1e-9),
                      "age missing": pd.to_numeric(t.age, errors="coerce").isna().astype(float).to_numpy(),
                      "race missing": ((t.race_white != 1) & (t.race_black != 1)).astype(float).to_numpy()})
    for c in sorted(set(t.cohort))[1:]:
        X[f"cohort = {c} (vs {sorted(set(t.cohort))[0]})"] = (t.cohort == c).astype(float).to_numpy()
    for s in sorted(set(Xd.d.sub[rows]))[1:]:
        X[f"subtype = {s}"] = (Xd.d.sub[rows] == s).astype(float)
    X = X.loc[:, X.std() > 0]
    try:
        f = sm.OLS((sd - sd.mean()) / (sd.std() + 1e-9), sm.add_constant(X.astype(float))).fit()
    except Exception as e:
        log(f"  uncertainty drivers skipped: {type(e).__name__}")
        return pd.DataFrame()
    ci = f.conf_int()
    df = pd.DataFrame({"patient_property": f.params.index, "effect_on_model_SD_in_SDs": f.params.values, "ci_lo": ci[0].values,
                       "ci_hi": ci[1].values, "p": f.pvalues.values})
    return df[df.patient_property != "const"].reset_index(drop=True)


def learning_curve(Xd, learners, fracs=(0.25, 0.5, 0.75, 1.0), reps=3, folds=5, seed=0):
    """Model vulnerability: held-out AUC against the amount of training data (same folds, random sub-samples)."""
    d, X = Xd.d, Xd.X
    rng = np.random.default_rng(seed)
    rows = []
    split = rcv.outer_folds(d, 1, folds, seed)
    for f in fracs:
        aucs = []
        for r in range(reps if f < 1 else 1):
            pr = np.full(len(d.y), np.nan)
            for A, B in split:
                sub = A
                for _ in range(20):                       # a sub-sample needs both classes (tiny debug runs)
                    sub = rng.choice(A, int(round(len(A) * f)), replace=False) if f < 1 else A
                    if len(set(d.y[sub])) == 2:
                        break
                else:
                    continue
                pr[B] = np.mean([trust.fit_predict(ln, X[sub], d.y[sub], X[B], Xd.mono, seed + r) for ln in learners], 0)
            m = ~np.isnan(pr)
            aucs.append(stats.auc(d.y[m], pr[m]))
        rows.append({"training_fraction": f, "n_train_per_fold": int(round(len(split[0][0]) * f)), "auc_mean": float(np.mean(aucs)),
                     "auc_sd_over_subsamples": float(np.std(aucs)) if len(aucs) > 1 else np.nan})
    return pd.DataFrame(rows)


def cohort_heterogeneity(cohort, cohorts, p, y, where):
    """AUC per cohort + a random-effects meta-analysis (DerSimonian-Laird): how much does performance depend on the
    cohort (tau^2, I^2) and what AUC to expect at a NEW site (95% prediction interval)."""
    est, se, rr = [], [], []
    for c in cohorts:
        m = cohort == c
        if m.sum() < 20 or len(set(y[m])) < 2:
            continue
        a = stats.auc(y[m], p[m])
        s = hm_se(a, int(y[m].sum()), int((1 - y[m]).sum()))
        lo, hi = stats.bootstrap_auc_ci(y[m], p[m], n=500)
        est.append(a)
        se.append(s)
        rr.append({"set": where, "cohort": c, "n": int(m.sum()), "pCR+": int(y[m].sum()), "auc": a, "se_hanley_mcneil": s,
                   "ci_lo": lo, "ci_hi": hi})
    out = pd.DataFrame(rr)
    if len(est) >= 2:
        est, se = np.array(est), np.array(se)
        w = 1 / se ** 2
        mu_f = (w * est).sum() / w.sum()
        Q = (w * (est - mu_f) ** 2).sum()
        k = len(est)
        C = w.sum() - (w ** 2).sum() / w.sum()
        tau2 = max(0.0, (Q - (k - 1)) / C)
        wr = 1 / (se ** 2 + tau2)
        mu = (wr * est).sum() / wr.sum()
        se_mu = np.sqrt(1 / wr.sum())
        from scipy import stats as sps
        t = sps.t.ppf(0.975, k - 2) if k > 2 else np.nan
        out = pd.concat([out, pd.DataFrame([{"set": where, "cohort": "POOLED (random effects)", "n": int(sum(out.n)), "auc": mu,
                                             "se_hanley_mcneil": se_mu, "ci_lo": mu - 1.96 * se_mu, "ci_hi": mu + 1.96 * se_mu,
                                             "tau2": tau2, "I2_pct": 100 * max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0,
                                             "Q": Q,
                                             "prediction_interval_new_site_lo": max(0.0, mu - t * np.sqrt(tau2 + se_mu ** 2)) if k > 2 else np.nan,
                                             "prediction_interval_new_site_hi": min(1.0, mu + t * np.sqrt(tau2 + se_mu ** 2)) if k > 2 else np.nan}])])
    return out


# --------------------------------------------------------------------------------------- thresholds and policy
def threshold_grid(y, p, where, ts=np.arange(0.10, 0.61, 0.05)):
    rows = []
    prev = float(np.mean(y))
    for t in ts:
        r = op_row(y, p, t)
        w = t / (1 - t)
        rows.append({"set": where, "threshold": round(float(t), 2), "sensitivity": r["sensitivity"], "specificity": r["specificity"],
                     "PPV": r["PPV"], "NPV": r["NPV"], "flagged_pct": r["flagged_pct"],
                     "net_benefit": r["TP"] / len(y) - r["FP"] / len(y) * w, "net_benefit_treat_all": prev - (1 - prev) * w})
    return pd.DataFrame(rows)


def cost_thresholds(y_tr, p_tr, y_va, p_va, ratios=(0.25, 0.5, 1, 2, 4)):
    """Bayes-optimal threshold when a missed responder (FN) costs `r` times a wrongly flagged non-responder (FP):
    flag when p > 1 / (1 + r) (valid for calibrated p). Reported with the cost actually paid on OOF and val."""
    rows = []
    for r in ratios:
        t = 1 / (1 + r)
        row = {"cost_FN_over_cost_FP": r, "threshold": t}
        for where, y, p in (("oof", y_tr, p_tr), ("val", y_va, p_va)):
            if not len(y):
                continue
            c = op_row(y, p, t)
            row.update({f"{where}_sensitivity": c["sensitivity"], f"{where}_specificity": c["specificity"], f"{where}_PPV": c["PPV"],
                        f"{where}_flagged_pct": c["flagged_pct"],
                        f"{where}_mean_cost_per_patient": (c["FN"] * r + c["FP"] * 1.0) / len(y),
                        f"{where}_mean_cost_if_flag_nobody": float(np.sum(y) * r / len(y)),
                        f"{where}_mean_cost_if_flag_everybody": float(np.sum(1 - y) / len(y))})
        rows.append(row)
    return pd.DataFrame(rows)


def zone_table(y_tr, p_tr, y_va, p_va, groups_tr, groups_va, t_lo, t_hi):
    """Three zones: 'unlikely pCR' (p < t_lo, sensitivity >= 90% on OOF), 'uncertain: defer' (between) and 'likely pCR'
    (p >= t_hi, specificity >= 90% on OOF). Observed pCR rate (Wilson CI) per zone, overall and per cohort."""
    rows = []
    for where, y, p, g in (("oof", y_tr, p_tr, groups_tr), ("val", y_va, p_va, groups_va)):
        if not len(y):
            continue
        zone = np.where(p < t_lo, "unlikely pCR (low risk)", np.where(p >= t_hi, "likely pCR (high)", "uncertain: defer"))
        for scope, mask in [("all", np.ones(len(y), bool))] + [(c, g["cohort"] == c) for c in sorted(set(g["cohort"]))]:
            for z in ("unlikely pCR (low risk)", "uncertain: defer", "likely pCR (high)"):
                m = mask & (zone == z)
                if m.sum() == 0:
                    continue
                lo, hi = wilson(int(y[m].sum()), int(m.sum()))
                rows.append({"set": where, "scope": scope, "zone": z, "n": int(m.sum()), "share_of_patients": float(m.sum() / mask.sum()),
                             "observed_pCR_rate": float(y[m].mean()), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def coverage_curve(y, p, unc, thr, where, coverages=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4), n_boot=300, seed=0):
    """Answer only for the patients with the LOWEST model uncertainty: AUC, balanced accuracy, sensitivity, specificity
    on the kept patients. 'How far is considerable' = where deferring more stops paying (CI of the AUC gain)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(unc)
    a_all = stats.auc(y, p)
    rows = []
    for c in coverages:
        keep = order[: max(20, int(round(c * len(y))))]
        a = stats.auc(y[keep], p[keep]) if len(set(y[keep])) == 2 else np.nan
        gains = []
        for _ in range(n_boot):
            b = rng.integers(0, len(y), len(y))
            ob = np.argsort(unc[b])
            kb = ob[: max(20, int(round(c * len(y))))]
            if len(set(y[kb])) == 2 and len(set(y[b])) == 2:
                gains.append(stats.auc(y[b][kb], p[b][kb]) - stats.auc(y[b], p[b]))
        r = op_row(y[keep], p[keep], thr)
        rows.append({"set": where, "coverage_answered": c, "deferred_pct": 1 - c, "n_answered": len(keep), "auc": a,
                     "auc_gain_vs_everyone": a - a_all if a == a else np.nan,
                     "gain_ci_lo": float(np.quantile(gains, 0.025)) if len(gains) > 20 else np.nan,
                     "gain_ci_hi": float(np.quantile(gains, 0.975)) if len(gains) > 20 else np.nan,
                     "balanced_accuracy": r["balanced_accuracy"], "sensitivity": r["sensitivity"], "specificity": r["specificity"],
                     "PPV": r["PPV"], "NPV": r["NPV"]})
    return pd.DataFrame(rows)


def envelope_table(y, p, inside, thr, where, cohort):
    rows = []
    for scope, mask in [("all", np.ones(len(y), bool))] + [(c, cohort == c) for c in sorted(set(cohort))]:
        for tag, m in (("inside the safe envelope", mask & inside), ("outside the envelope", mask & ~inside)):
            if m.sum() < 10:
                continue
            r = op_row(y[m], p[m], thr)
            rows.append({"set": where, "scope": scope, "region": tag, "n": int(m.sum()), "share": float(m.sum() / mask.sum()),
                         "auc": stats.auc(y[m], p[m]) if len(set(y[m])) == 2 else np.nan, "brier": stats.brier(y[m], p[m]),
                         "observed_rate": float(y[m].mean()), "mean_predicted": float(p[m].mean()),
                         "sensitivity": r["sensitivity"], "specificity": r["specificity"], "PPV": r["PPV"], "NPV": r["NPV"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------ report
def verdicts(pt, pi, lo, det, err, dsh, ug, drv, lc, ch, cost, zones, cov, env, tg):
    v = []
    if len(pt):
        o = pt[pt.set == "oof"]
        w = o.sort_values("auc_change").iloc[0]
        v.append(f"Noise / input errors (OOF, every train patient perturbed once per fold): the most damaging single perturbation is '{w.perturbation}' "
                 f"(AUC {w.auc_clean:.3f} -> {w.auc_perturbed:.3f}, {w.auc_change:+.3f}; {w.class_flips_pct:.0%} of patients change class).")
        tol = o[(o.auc_change > -0.01) & (o.family != "combined")]
        v.append(f"{len(tol)} of {int((o.family != 'combined').sum())} single perturbations cost less than 0.01 AUC: the model is "
                 "robust to those; the rest (see perturbation_tabular.csv) are where data quality matters.")
        rec = o[o.family == "combined"]
        if len(rec):
            r = rec.iloc[0]
            v.append(f"A realistic mix of errors (size 28%, age 5 y, receptors misread in 5%, image score noise 0.5 SD) changes AUC "
                     f"{r.auc_change:+.3f} and flips {r.class_flips_pct:.0%} of the calls.")
    if len(pi):
        w = pi.sort_values("auc_change").iloc[0]
        v.append(f"Image perturbations: the image score is most fragile to '{w.perturbation}' (AUC {w.auc_clean:.3f} -> {w.auc_perturbed:.3f}); "
                 f"{int((pi.auc_change > -0.02).sum())} of {len(pi)} perturbations change it by less than 0.02 AUC.")
    if len(lo):
        for _, r in lo.iterrows():
            v.append(f"Unseen site '{r.held_out}': AUC {r.auc:.3f}; observed pCR {r.observed:.2f} vs predicted {r.predicted:.2f}; "
                     f"ECE {r.ece:.3f} -> {r.ece_after_local_recalibration:.3f} after a quick local recalibration.")
    if len(det):
        for _, r in det.iterrows():
            v.append(f"OOD detection for '{r.held_out}': the input-distance score separates the new site from the known ones with AUC "
                     f"{r.auc_detect_ood:.2f} (0.5 = cannot tell).")
    if len(dsh):
        top = dsh.sort_values("auc_cohort_vs_rest", ascending=False).iloc[0]
        v.append(f"Site shortcut risk: a classifier recognises cohort '{top.cohort}' from the {top.features} with AUC {top.auc_cohort_vs_rest:.2f}.")
    if len(ug):
        a = ug[ug.grouping == "ALL"].iloc[0]
        share = a.epistemic_bits / max(a.total_bits, 1e-9)
        v.append(f"Why uncertain? Of the total predictive uncertainty ({a.total_bits:.3f} bits) only {share:.1%} is model disagreement "
                 f"(epistemic); {1 - share:.1%} is data-level (aleatoric): that part stays even for a perfectly known model, because the "
                 "inputs do not contain the information. More training data can only shrink the epistemic part (see the learning curve).")
    if len(lc):
        a, b = lc.iloc[0], lc.iloc[-1]
        v.append(f"Model vulnerability: AUC with {a.training_fraction:.0%} of the training data {a.auc_mean:.3f}, with 100% {b.auc_mean:.3f} "
                 f"({b.auc_mean - a.auc_mean:+.3f}); "
                 + ("still rising: more data would help." if b.auc_mean - lc.iloc[-2].auc_mean > 0.01 else "flat at the end: more data of this kind will not help."))
    if len(drv):
        d = drv[drv.p < 0.05]
        d = d.reindex(d.effect_on_model_SD_in_SDs.abs().sort_values(ascending=False).index).head(3)
        if len(d):
            v.append("Model-uncertain patients (data vulnerability): " + "; ".join(
                f"{r.patient_property} ({r.effect_on_model_SD_in_SDs:+.2f} SD of uncertainty)" for r in d.itertuples()) + ".")
        else:
            v.append("No patient property (size, unusual inputs, missing data, cohort, subtype) significantly predicts which "
                     "patients the models disagree on: the model uncertainty is spread evenly.")
    if len(ch):
        p = ch[ch.cohort.astype(str).str.startswith("POOLED") & (ch.set == "oof")]
        if len(p):
            r = p.iloc[0]
            v.append(f"Cohort dependency: pooled AUC {r.auc:.3f}, between-cohort variance tau^2 = {r.tau2:.4f}, I^2 = {r.I2_pct:.0f}%"
                     + (f"; the 95% prediction interval for a NEW site is {r.prediction_interval_new_site_lo:.2f}-{r.prediction_interval_new_site_hi:.2f}"
                        " (very wide: only 3 cohorts)." if r.prediction_interval_new_site_lo == r.prediction_interval_new_site_lo else
                        "; with 3 cohorts a prediction interval is not estimable."))
    if len(zones):
        z = zones[(zones.set == "val") & (zones.scope == "all")]
        for r in z.itertuples():
            v.append(f"Decision policy (val): {r.zone}: {r.n} patients ({r.share_of_patients:.0%}), observed pCR {r.observed_pCR_rate:.0%} "
                     f"(95% CI {r.ci_lo:.0%}-{r.ci_hi:.0%}).")
    if len(cov):
        c = cov[cov.set == "oof"]
        best = c.sort_values("auc", ascending=False).iloc[0]
        sig = c[(c.gain_ci_lo > 0) & (c.deferred_pct > 0)]
        v.append(f"How far to defer: answering only the {best.coverage_answered:.0%} most certain patients raises OOF AUC to {best.auc:.3f} "
                 f"({best.auc_gain_vs_everyone:+.3f}); a gain whose CI excludes 0 appears "
                 + (f"from {sig.deferred_pct.min():.0%} deferred." if len(sig) else "at no coverage tested (deferral does not demonstrably help)."))
    if len(env):
        e = env[(env.set == "oof") & (env.scope == "all")]
        i, o = e[e.region.str.startswith("inside")], e[e.region.str.startswith("outside")]
        if len(i) and len(o):
            v.append(f"Safe operating envelope: inside it AUC {i.auc.iloc[0]:.3f} ({i.share.iloc[0]:.0%} of patients); outside {o.auc.iloc[0]:.3f} "
                     f"({o.share.iloc[0]:.0%}).")
    return v


def write_report(out, a, d, parts, thr, verdict_list):
    L = [f"# Step 18: robustness, out-of-distribution behaviour, uncertainty and the decision policy ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Train {int(d.is_train.sum())} (out-of-fold) / val {int((~d.is_train).sum())}. Bagged logistic regression + gradient boosting on "
         f"clinical + size + image scores, Platt-calibrated. Policy thresholds (on OOF): rule-out {thr['lo']:.3f}, rule-in {thr['hi']:.3f}, "
         f"balanced {thr['youden']:.3f}. Test split never read.", "", "## Verdicts (plain language)", ""] + [f"- {x}" for x in verdict_list]
    sections = [("1. Robustness to noise and input errors (tabular inputs; held-out patients perturbed, model not retrained)", "pt",
                 "Each row perturbs the held-out patients' inputs and re-scores them. `class_flips_pct` = share of patients whose call changes."),
                ("2. Robustness of the image score to image perturbations (frozen 3D encoder + probe)", "pi", ""),
                ("3. Unseen site (leave-one-cohort-out) and local recalibration", "lo", "Train on two cohorts, score the third."),
                ("4. Can we tell a new site is different? (OOD detection and domain shift)", "det",
                 "AUC of the distance score for 'this patient is from the held-out cohort' (0.5 = no signal)."),
                ("   Does distance predict error?", "err", ""), ("   Domain shift: how recognisable is each cohort?", "dsh", ""),
                ("5. Why is the model uncertain? Data (aleatoric) vs model (epistemic), by group", "ug", ""),
                ("   Which patients are model-uncertain?", "drv", ""), ("   Learning curve (does more data help?)", "lc", ""),
                ("   Does the uncertainty flag errors?", "unc_err", "Error rate by model-uncertainty quintile (0 = most certain)."),
                ("6. Cohort-dependency of performance (random-effects meta-analysis)", "ch", ""),
                ("7. Thresholds: sensitivity / specificity / net benefit across thresholds", "tg", ""),
                ("   Cost-weighted thresholds", "cost", "A missed responder costs r times a wrongly flagged non-responder."),
                ("8. Decision policy: three zones", "zones", ""), ("   How far to defer: coverage vs performance", "cov", ""),
                ("   Safe operating envelope", "env", "Inside = looks like the training data, inputs complete, low model disagreement.")]
    for title, key, note in sections:
        t = parts.get(key)
        L += ["", f"### {title}", ""] + ([note, ""] if note else []) + [rcv.md_table(t) if t is not None and len(t) else "(not available)"]
    (out / "ROBUSTNESS_UNCERTAINTY_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:30]), flush=True)


# ------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", default=[], help="folders with stack_inputs.csv (steps 11-14)")
    ap.add_argument("--out", default="runs/robust18")
    ap.add_argument("--learners", nargs="*", default=["lr", "gbm"])
    ap.add_argument("--draws", type=int, default=4, help="random draws per perturbation")
    ap.add_argument("--bag-oof", type=int, default=8)
    ap.add_argument("--bag-val", type=int, default=24)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--encoder", default="")
    ap.add_argument("--image-n", type=int, default=400, help="patients used for the image perturbations")
    ap.add_argument("--cache-volumes", action="store_true")
    ap.add_argument("--cohorts", nargs="*", default=["ispy1", "ispy2", "duke"])
    ap.add_argument("--cache-root", nargs="*", default=None)
    ap.add_argument("--prefer", default="v2", choices=["v1", "v2", "raw", "uint8"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log(f"step 1/7: model inputs | args {vars(a)}")
    Xd = dz.build(a.inputs, a.cache_root, a.prefer, a.cohorts, a.limit, repeats=a.repeats, folds=a.folds, jobs=a.jobs, log=log)
    d = Xd.d
    tr, va = np.flatnonzero(d.is_train), np.flatnonzero(~d.is_train)
    learners = trust.available_learners(a.learners)
    log(f"  learners: {learners}")

    log("step 2/7: bagged, calibrated predictions (out-of-fold and val)")
    P_oof, P_val = bagged_predictions(Xd, learners, a.bag_oof, a.bag_val, a.folds)
    M_oof, M_val, p_oof, p_val = calibrated(P_oof, P_val, d.y[tr])
    thr = trust.thresholds_on(d.y[tr], p_oof)
    t_lo, t_hi = thr["rule_out_sens90"], thr["rule_in_spec90"]
    if t_lo > t_hi:
        t_lo, t_hi = t_hi, t_lo
    tot_o, ale_o, epi_o, sd_o = uncertainty_parts(M_oof)
    tot_v, ale_v, epi_v, sd_v = uncertainty_parts(M_val) if len(va) else (np.zeros(0),) * 4
    log(f"  bagged OOF AUC {stats.auc(d.y[tr], p_oof):.3f}"
        + (f" | val AUC {stats.auc(d.y[va], p_val):.3f}" if len(va) else "") + f" | policy thresholds {t_lo:.3f} / {t_hi:.3f}")

    log("step 3/7: robustness to noise and input errors")
    pt = tabular_perturbations(Xd, learners, a.folds, a.draws)
    ctx = None if a.no_image else image_context(Xd, a)
    pi = image_perturbations(Xd, ctx, a.image_n) if ctx is not None else pd.DataFrame()

    log("step 4/7: out-of-distribution behaviour (unseen site, domain shift)")
    lo, det, err = loco(Xd, learners)
    dsh = domain_shift(Xd, ctx["E"] if ctx is not None else None)

    log("step 5/7: why is the model uncertain? (data vs model; cohort dependency)")
    table_tr = Xd.table.loc[tr].reset_index(drop=True)
    table_va = Xd.table.loc[va].reset_index(drop=True)
    cols = _numeric_cols(Xd.X)
    dist = mahalanobis_scores(Xd.X[:, cols], tr)
    ug = pd.concat([uncertainty_groups(table_tr, tot_o, ale_o, epi_o, sd_o, "oof")] +
                   ([uncertainty_groups(table_va, tot_v, ale_v, epi_v, sd_v, "val")] if len(va) else []))
    drv = uncertainty_drivers(Xd, tr, sd_o, dist[tr])
    lc = learning_curve(Xd, learners, folds=a.folds)
    ch = pd.concat([cohort_heterogeneity(d.cohort[r], d.cohorts, p, d.y[r], w)
                    for w, r, p in (("oof", tr, p_oof), ("val", va, p_val)) if len(r)], ignore_index=True)
    unc_err = []
    for where, rows_idx, p, ee in (("oof", tr, p_oof, epi_o), ("val", va, p_val, epi_v)):
        if not len(rows_idx):
            continue
        wrong = ((p >= thr["youden"]) != (d.y[rows_idx] == 1)).astype(int)
        q = pd.qcut(pd.Series(ee).rank(method="first"), 5, labels=False)
        for k in range(5):
            m = (q == k).to_numpy()
            unc_err.append({"set": where, "uncertainty_quintile(0=lowest)": k, "n": int(m.sum()), "error_rate": float(wrong[m].mean()),
                            "mean_epistemic_bits": float(ee[m].mean())})
        unc_err.append({"set": where, "uncertainty_quintile(0=lowest)": "AUROC of uncertainty for predicting an error", "n": len(wrong),
                        "error_rate": stats.auc(wrong, ee) if len(set(wrong)) == 2 else np.nan, "mean_epistemic_bits": np.nan})
    unc_err = pd.DataFrame(unc_err)

    log("step 6/7: thresholds and the decision policy")
    G_tr, G_va = trust.group_columns(table_tr), trust.group_columns(table_va)
    tg = pd.concat([threshold_grid(d.y[tr], p_oof, "oof")] + ([threshold_grid(d.y[va], p_val, "val")] if len(va) else []))
    cost = cost_thresholds(d.y[tr], p_oof, d.y[va], p_val)
    zones = zone_table(d.y[tr], p_oof, d.y[va], p_val, G_tr, G_va, t_lo, t_hi)
    cov = pd.concat([coverage_curve(d.y[tr], p_oof, epi_o, thr["youden"], "oof")] +
                    ([coverage_curve(d.y[va], p_val, epi_v, thr["youden"], "val")] if len(va) >= 40 else []))
    img_cols = [i for i, n in enumerate(Xd.names) if n.startswith("logit(")]
    miss = np.isnan(pd.to_numeric(Xd.table.age, errors="coerce").to_numpy(float))        # age or any image score missing
    if img_cols:
        miss = miss | np.isnan(Xd.X[:, img_cols]).any(1)
    q_in = np.quantile(dist[tr], 0.95)
    q_sd = np.quantile(sd_o, 0.75)
    inside_o = (dist[tr] <= q_in) & (~miss[tr]) & (sd_o <= q_sd)
    env = envelope_table(d.y[tr], p_oof, inside_o, thr["youden"], "oof", d.cohort[tr])
    if len(va):
        inside_v = (dist[va] <= q_in) & (~miss[va]) & (sd_v <= q_sd)
        env = pd.concat([env, envelope_table(d.y[va], p_val, inside_v, thr["youden"], "val", d.cohort[va])])
    env_rule = f"distance <= {q_in:.2f} (train 95th percentile), age and image scores present, model SD <= {q_sd:.3f} (train 75th percentile)"

    log("step 7/7: write the outputs and the report")
    parts = {"pt": pt, "pi": pi, "lo": lo, "det": det, "err": err, "dsh": dsh, "ug": ug, "drv": drv, "lc": lc, "ch": ch, "tg": tg,
             "cost": cost, "zones": zones, "cov": cov, "env": env}
    files = {"pt": "perturbation_tabular", "pi": "perturbation_image", "lo": "loco", "det": "ood_detection", "err": "ood_vs_error",
             "dsh": "domain_shift", "ug": "uncertainty_groups", "drv": "uncertainty_drivers", "lc": "learning_curve",
             "ch": "cohort_heterogeneity", "tg": "thresholds", "cost": "cost_thresholds", "zones": "zones", "cov": "coverage_curve",
             "env": "envelope"}
    for k, f in files.items():
        parts[k].to_csv(out / f"{f}.csv", index=False)
    unc_err.to_csv(out / "uncertainty_vs_error.csv", index=False)
    parts["unc_err"] = unc_err
    pd.DataFrame({"pid": d.pid[tr], "cohort": d.cohort[tr], "label": d.y[tr], "p_cal": p_oof, "member_sd": sd_o, "epistemic_bits": epi_o,
                  "aleatoric_bits": ale_o, "ood_distance": dist[tr]}).to_csv(out / "oof_uncertainty.csv", index=False)
    if len(va):
        pd.DataFrame({"pid": d.pid[va], "cohort": d.cohort[va], "label": d.y[va], "p_cal": p_val, "member_sd": sd_v, "epistemic_bits": epi_v,
                      "aleatoric_bits": ale_v, "ood_distance": dist[va]}).to_csv(out / "val_uncertainty.csv", index=False)
    if len(pt):
        fig, ax = plt.subplots(figsize=(8.5, 0.32 * pt[pt.set == "oof"].shape[0] + 1.5))
        o = pt[pt.set == "oof"].sort_values("auc_change")
        ax.barh(o.perturbation, o.auc_change, color="tab:red")
        ax.axvline(0, color="grey", lw=0.6)
        ax.set(xlabel="change in OOF AUC", title="Robustness: AUC change under input perturbations")
        ax.tick_params(labelsize=7)
        plt.tight_layout()
        plt.savefig(out / "perturbation_tabular.png", dpi=120)
        plt.close(fig)
    if len(cov):
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for where, g in cov.groupby("set"):
            ax[0].plot(g.deferred_pct * 100, g.auc, "o-", label=where)
        ax[0].set(xlabel="% of patients deferred (most uncertain first)", ylabel="AUC on the answered patients", title="How far to defer")
        ax[0].legend()
        c = tg[tg.set == "oof"]
        ax[1].plot(c.threshold, c.sensitivity, label="sensitivity")
        ax[1].plot(c.threshold, c.specificity, label="specificity")
        ax[1].plot(c.threshold, c.PPV, label="PPV")
        ax[1].plot(c.threshold, c.NPV, label="NPV")
        ax[1].axvline(t_lo, ls="--", c="grey")
        ax[1].axvline(t_hi, ls="--", c="grey")
        ax[1].set(xlabel="threshold on calibrated P(pCR)", title="Operating characteristics (OOF); dashed = policy thresholds")
        ax[1].legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(out / "policy.png", dpi=120)
        plt.close(fig)
    parts["thr"] = None
    vl = verdicts(pt, pi, lo, det, err, dsh, ug, drv, lc, ch, cost, zones, cov, env, tg)
    vl.append(f"Safe-envelope rule used: {env_rule}.")
    write_report(out, a, d, parts, {"lo": t_lo, "hi": t_hi, "youden": thr["youden"]}, vl)
    log(f"done -> {out}")
    return pt


if __name__ == "__main__":
    main()
