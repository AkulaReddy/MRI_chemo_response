"""Step 17: is the model right, fair and explainable, and how well does EVERY model measure up?

    python -m src.vitonly.explain17 --inputs <step 11-15 output folders> --out runs/s17

The professor's questions, and the table that answers each (all in the report, numbers first):
  * "sensitivity, specificity and the other measures for all the models we worked out"   -> zoo_summary.csv, zoo_metrics.csv
  * "statistical point of view" (is a difference real? could we even see one with n = 177?) -> zoo_vs_ref.csv, power.csv
  * "does it work equitably across patient groups? how fair is the model?"                 -> fairness_*.csv, calibration_test.csv
  * "demographic / ethical differences"                                                    -> representation.csv, blind_vs_aware.csv
  * "explainability is important; is it predicting for the right person?"                  -> grouped_importance.csv,
        plausibility.csv, patient_explanations.csv, error_profile.csv, occlusion_*.csv (image: where does it look?)
Every model comes from the out-of-fold (OOF) and val predictions the earlier steps already wrote (oof_preds.csv /
val_preds.csv), so nothing is re-trained for the first four blocks. Operating points (thresholds) are chosen on OOF
only and then applied to val. The test split is never read.
"""
from __future__ import annotations

import argparse
import glob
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
from .stacking import logit  # noqa: E402

T0 = time.time()
META = {"pid", "cohort", "label", "subtype", "split"}
ALWAYS = ("final_calibrated", "clinical+images|ensemble", "clinical|ensemble", "clinical|lr", "subtype_lookup")


def log(msg):
    print(f"[explain17 {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ small statistics
def wilson(k, n, z=1.96):
    """95% Wilson score interval of a proportion k / n (sensitivity, specificity, PPV, NPV)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def hm_se(auc, n1, n0):
    """Hanley & McNeil (1982) standard error of an AUC with n1 positives and n0 negatives."""
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    v = (auc * (1 - auc) + (n1 - 1) * (q1 - auc * auc) + (n0 - 1) * (q2 - auc * auc)) / (n1 * n0)
    return float(np.sqrt(max(v, 1e-12)))


def holm(p):
    """Holm-Bonferroni adjusted p-values (controls the chance of ANY false positive among the comparisons)."""
    p = np.asarray(p, float)
    order = np.argsort(np.where(np.isnan(p), 2, p))
    out = np.full(len(p), np.nan)
    run, m = 0.0, int((~np.isnan(p)).sum())
    for rank, i in enumerate(order[:m]):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def op_row(y, p, t):
    """Every standard measure of a yes / no call at threshold t."""
    y, yh = np.asarray(y, int), (np.asarray(p) >= t).astype(int)
    tp, fp = int(((yh == 1) & (y == 1)).sum()), int(((yh == 1) & (y == 0)).sum())
    tn, fn = int(((yh == 0) & (y == 0)).sum()), int(((yh == 0) & (y == 1)).sum())
    dv = lambda a, b: a / b if b else np.nan  # noqa: E731
    sens, spec = dv(tp, tp + fn), dv(tn, tn + fp)
    ppv, npv = dv(tp, tp + fp), dv(tn, tn + fn)
    f1 = dv(2 * tp, 2 * tp + fp + fn)
    mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    row = {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "sensitivity": sens, "specificity": spec, "PPV": ppv, "NPV": npv,
           "balanced_accuracy": np.nanmean([sens, spec]), "accuracy": (tp + tn) / max(len(y), 1), "F1": f1,
           "MCC": (tp * tn - fp * fn) / mcc_den if mcc_den > 0 else np.nan,
           "LR_plus": dv(sens, 1 - spec) if spec == spec and spec < 1 else np.nan,
           "LR_minus": dv(1 - sens, spec) if spec else np.nan, "flagged_pct": dv(tp + fp, len(y))}
    row["sens_ci_lo"], row["sens_ci_hi"] = wilson(tp, tp + fn)
    row["spec_ci_lo"], row["spec_ci_hi"] = wilson(tn, tn + fp)
    return row


# --------------------------------------------------------------------------------------------------- the model zoo
def discover(dirs):
    out = []
    for d in dirs:
        base = d if os.path.isdir(d) else os.path.dirname(d)
        for f in glob.glob(os.path.join(base, "**", "oof_preds.csv"), recursive=True):
            v = os.path.join(os.path.dirname(f), "val_preds.csv")
            if os.path.exists(v):
                out.append((f, v))
    return sorted(set(out))


def collect_zoo(pairs, top=3):
    """{name: (oof frame [pid, cohort, label, subtype, score], val frame)}: the `top` best columns (by OOF AUC) of
    every predictions file, plus the always-wanted ones (final model, clinical models, subtype lookup)."""
    zoo, seen = {}, set()
    for f, v in pairs:
        o = pd.read_csv(f, dtype={"pid": str})
        va = pd.read_csv(v, dtype={"pid": str})
        tag = "/".join(Path(f).parent.parts[-2:])
        cols = [c for c in o.columns if c not in META and c in va.columns and o[c].dtype.kind == "f"
                and not c.endswith("_sd_across_repeats") and o[c].notna().all()]
        y = o.label.to_numpy(float)
        auc = {c: stats.auc(y, o[c].to_numpy(float)) for c in cols}
        keep = sorted(cols, key=lambda c: -(auc[c] if auc[c] == auc[c] else 0))[:top]
        keep += [c for c in cols if c in ALWAYS and c not in keep]
        for c in keep:
            if c == "subtype_lookup" and "subtype_lookup" in seen:
                continue
            name = c if c == "subtype_lookup" else f"{tag}:{c}"
            seen.add(c if c == "subtype_lookup" else name)
            zoo[name] = (o[["pid", "cohort", "label", "subtype"]].assign(score=o[c].to_numpy(float)),
                         va[["pid", "cohort", "label", "subtype"]].assign(score=va[c].to_numpy(float)))
    return zoo


def zoo_tables(zoo, n_boot=500):
    rows, summ = [], []
    for name, (o, v) in zoo.items():
        yo, po, yv, pv = o.label.to_numpy(float), o.score.to_numpy(float), v.label.to_numpy(float), v.score.to_numpy(float)
        thr = trust.thresholds_on(yo, po)
        a_lo, a_hi = stats.bootstrap_auc_ci(yv, pv, n=n_boot)
        s = {"model": name, "oof_auc": stats.auc(yo, po), "val_auc": stats.auc(yv, pv), "val_auc_ci_lo": a_lo,
             "val_auc_ci_hi": a_hi, "val_auprc": stats.auprc(yv, pv), "val_brier": stats.brier(yv, pv),
             "val_ece": stats.ece(yv, pv), "prevalence_val": float(yv.mean())}
        for opn, t in thr.items():
            for where, yy, pp in (("oof", yo, po), ("val", yv, pv)):
                r = op_row(yy, pp, t)
                rows.append({"model": name, "set": where, "operating_point": opn, "threshold": t, **r})
                if where == "val" and opn == "youden":
                    s.update({f"youden_{k}": r[k] for k in ("sensitivity", "specificity", "PPV", "NPV", "balanced_accuracy", "F1", "MCC")})
        summ.append(s)
    return pd.DataFrame(rows), pd.DataFrame(summ).sort_values("oof_auc", ascending=False)


def zoo_vs_ref(zoo, ref, final):
    """Paired AUC differences of every model against the reference and the final model, with Holm-adjusted p."""
    rows = []
    for rname in (ref, final):
        if rname not in zoo:
            continue
        r_o, r_v = zoo[rname]
        part = []
        for name, (o, v) in zoo.items():
            if name == rname:
                continue
            mo = o.merge(r_o[["pid", "score"]], on="pid", suffixes=("", "_ref"))
            mv = v.merge(r_v[["pid", "score"]], on="pid", suffixes=("", "_ref"))
            d_o = rcv.paired(mo.label.to_numpy(float), mo.score_ref.to_numpy(float), mo.score.to_numpy(float), 1000)
            d_v = rcv.paired(mv.label.to_numpy(float), mv.score_ref.to_numpy(float), mv.score.to_numpy(float), 1000) \
                if len(mv) else (np.nan,) * 4
            part.append({"reference": rname, "model": name, "n_oof": len(mo), "oof_diff": d_o[0], "oof_ci_lo": d_o[1],
                         "oof_ci_hi": d_o[2], "oof_p": d_o[3], "val_diff": d_v[0], "val_ci_lo": d_v[1],
                         "val_ci_hi": d_v[2], "val_p": d_v[3]})
        df = pd.DataFrame(part)
        if len(df):
            df["oof_p_holm"], df["val_p_holm"] = holm(df.oof_p), holm(df.val_p)
            rows.append(df)
    return pd.concat(rows) if rows else pd.DataFrame()


def power_table(zoo, final):
    """What can the data detect? Hanley-McNeil SE for the final model, minimum detectable AUC gap between two models
    scored on the same patients (paired, correlation 0.6) at 80% power / 5% two-sided, and the patients needed."""
    rows = []
    o, v = zoo[final]
    for where, fr in (("oof (train)", o), ("val", v)):
        y = fr.label.to_numpy(float)
        n1, n0 = int(y.sum()), int((1 - y).sum())
        auc = max(stats.auc(y, fr.score.to_numpy(float)), 0.6)
        se = hm_se(auc, n1, n0)
        se_d = np.sqrt(2 * se * se * (1 - 0.6))
        z = 1.96 + 0.84
        row = {"set": where, "n": len(y), "pCR+": n1, "auc_used": auc, "se_auc": se, "ci_halfwidth": 1.96 * se,
               "min_detectable_auc_gap": z * se_d}
        for gap in (0.02, 0.03, 0.05):
            row[f"patients_needed_for_gap_{gap}"] = int(np.ceil(len(y) * (z * se_d / gap) ** 2))
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------- fairness
GROUP_COLS = ["set", "grouping", "group", "n", "pCR+", "observed_rate", "mean_predicted", "tpr", "fpr", "ppv", "flag_rate", "auc",
              "auc_ci_lo", "auc_ci_hi", "cal_intercept", "cal_slope", "ece"]
GAP_COLS = ["set", "grouping", "group", "reference_group", "metric", "group_value", "reference_value", "gap", "ci_lo", "ci_hi", "verdict"]
CALTEST_COLS = ["set", "grouping", "groups", "n", "p_baseline_risk_differs", "p_slope_differs"]


def _grp_metrics(y, p, thr):
    yh = p >= thr
    pos, neg = y == 1, y == 0
    return {"tpr": float(yh[pos].mean()) if pos.any() else np.nan, "fpr": float(yh[neg].mean()) if neg.any() else np.nan,
            "ppv": float(y[yh].mean()) if yh.any() else np.nan, "flag_rate": float(yh.mean()),
            "auc": stats.auc(y, p) if pos.any() and neg.any() else np.nan}


def group_table(y, p, groups, thr, where, min_n=10):
    """Per group: size, pCR rate, flag rate (demographic parity), TPR, FPR (equalized odds), PPV (predictive parity),
    AUC, and calibration (intercept, slope, ECE, observed vs mean predicted)."""
    rows = []
    for gname, g in groups.items():
        for level in sorted(set(g)):
            m = g == level
            if m.sum() < min_n:
                continue
            gm = _grp_metrics(y[m], p[m], thr)
            ci, sl = trust.cal_slope_intercept(y[m], p[m])
            lo, hi = stats.bootstrap_auc_ci(y[m], p[m], n=300) if gm["auc"] == gm["auc"] else (np.nan, np.nan)
            rows.append({"set": where, "grouping": gname, "group": level, "n": int(m.sum()), "pCR+": int(y[m].sum()),
                         "observed_rate": float(y[m].mean()), "mean_predicted": float(p[m].mean()), **gm,
                         "auc_ci_lo": lo, "auc_ci_hi": hi, "cal_intercept": ci, "cal_slope": sl,
                         "ece": stats.ece(y[m], p[m])})
    return pd.DataFrame(rows, columns=GROUP_COLS)


def gap_table(y, p, groups, thr, where, n_boot=400, min_n=20, seed=0):
    """Each group against the LARGEST group of its grouping (the reference): difference in TPR, FPR, flag rate, PPV
    and AUC with a bootstrap 95% CI. A gap is only called a disparity when its CI excludes 0 AND it is large
    (> 0.10 for rates, > 0.05 for AUC): small samples give noisy gaps, and 'no significant gap' is not proof of
    fairness, so the CI is always shown."""
    rng = np.random.default_rng(seed)
    rows = []
    for gname, g in groups.items():
        levels = [l for l in sorted(set(g)) if (g == l).sum() >= min_n and 3 <= y[g == l].sum() <= (g == l).sum() - 3]
        if len(levels) < 2:
            continue
        ref = max(levels, key=lambda l: (g == l).sum())
        idx = {l: np.flatnonzero(g == l) for l in levels}
        point = {l: _grp_metrics(y[idx[l]], p[idx[l]], thr) for l in levels}
        draws = {l: [] for l in levels}
        for _ in range(n_boot):
            for l in levels:
                b = rng.choice(idx[l], len(idx[l]))
                draws[l].append(_grp_metrics(y[b], p[b], thr))
        for l in levels:
            if l == ref:
                continue
            for k, big in (("tpr", 0.10), ("fpr", 0.10), ("flag_rate", 0.10), ("ppv", 0.10), ("auc", 0.05)):
                dif = np.array([a[k] - b[k] for a, b in zip(draws[l], draws[ref])], float)
                dif = dif[~np.isnan(dif)]
                if len(dif) < 20:
                    continue
                lo, hi = np.quantile(dif, [0.025, 0.975])
                pt = point[l][k] - point[ref][k]
                verdict = ("DISPARITY" if (lo > 0 or hi < 0) and abs(pt) > big else
                           "difference, below the size threshold" if (lo > 0 or hi < 0) else
                           "no evidence of a gap (CI includes 0)")
                rows.append({"set": where, "grouping": gname, "group": l, "reference_group": ref, "metric": k,
                             "group_value": point[l][k], "reference_value": point[ref][k], "gap": pt, "ci_lo": float(lo),
                             "ci_hi": float(hi), "verdict": verdict})
    return pd.DataFrame(rows, columns=GAP_COLS)


def calibration_tests(y, p, groups, where):
    """Does a predicted 30% mean 30% in every group? Likelihood-ratio tests of y ~ logit(p) against + group (a
    different baseline risk at the same score) and against + group x logit(p) (a different slope)."""
    import statsmodels.api as sm
    from scipy import stats as sps
    rows = []
    lp = logit(p)
    for gname, g in groups.items():
        keep = np.array([(g == l).sum() >= 15 and l not in ("unknown", "other/unknown") for l in g])
        levels = sorted(set(g[keep]))
        if len(levels) < 2 or len(set(y[keep])) < 2:
            continue
        D = pd.get_dummies(pd.Series(g[keep]), drop_first=True).astype(float).to_numpy()
        base = np.column_stack([np.ones(keep.sum()), lp[keep]])
        m0 = sm.GLM(y[keep], base, family=sm.families.Binomial())
        m1 = sm.GLM(y[keep], np.column_stack([base, D]), family=sm.families.Binomial())
        m2 = sm.GLM(y[keep], np.column_stack([base, D, D * lp[keep][:, None]]), family=sm.families.Binomial())
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f0, f1, f2 = m0.fit(), m1.fit(), m2.fit()
            rows.append({"set": where, "grouping": gname, "groups": len(levels), "n": int(keep.sum()),
                         "p_baseline_risk_differs": float(sps.chi2.sf(2 * (f1.llf - f0.llf), D.shape[1])),
                         "p_slope_differs": float(sps.chi2.sf(2 * (f2.llf - f1.llf), D.shape[1]))})
        except Exception as e:
            log(f"  calibration test {gname} skipped: {type(e).__name__}")
    return pd.DataFrame(rows, columns=CALTEST_COLS)


def representation(table):
    g = trust.group_columns(table)
    df = pd.DataFrame(g)
    df["pCR"] = table.pCR.to_numpy(float)
    rows = []
    for gname in ("subtype", "age", "menopause", "race"):
        for (c, l), t in df.groupby(["cohort", gname]):
            rows.append({"grouping": gname, "group": l, "cohort": c, "n": len(t), "pCR_rate": float(t.pCR.mean())})
        for l, t in df.groupby(gname):
            rows.append({"grouping": gname, "group": l, "cohort": "ALL", "n": len(t), "pCR_rate": float(t.pCR.mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- explainability
EXPECTED = {   # input -> (expected sign of its effect on P(pCR), why): clinical literature, used to sanity-check the model
    "HR": (-1, "hormone-receptor-positive tumours respond less often to chemotherapy"),
    "HER2": (+1, "HER2-positive tumours respond well to HER2-directed chemotherapy regimens"),
    "log_bbox_volume": (-1, "larger tumours reach pCR less often"),
    "log_mask_volume": (-1, "larger tumours reach pCR less often"),
    "age": (-1, "younger patients reach pCR slightly more often (weak prior)"),
}


def plausibility(X, names, d, n_boot=100, seed=0):
    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(d.is_train)
    _, m, _ = trust.fit_predict("lr", X[tr], d.y[tr], X[tr[:1]], return_model=True)
    coef = np.ravel(m.coef_)
    boots = []
    for _ in range(n_boot):
        i = rng.choice(tr, len(tr))
        _, mb, _ = trust.fit_predict("lr", X[i], d.y[i], X[tr[:1]], return_model=True)
        boots.append(np.ravel(mb.coef_))
    boots = np.array(boots)
    rows = []
    for j, n in enumerate(names):
        exp = EXPECTED.get(n, (0, ""))
        if n.startswith("logit("):
            exp = (+1, "an image score that predicts pCR should raise the prediction when it is high")
        lo, hi = np.quantile(boots[:, j], [0.025, 0.975])
        if exp[0] == 0:
            verdict = "no clinical expectation"
        elif lo > 0 or hi < 0:
            verdict = "agrees with clinical knowledge" if np.sign(coef[j]) == exp[0] else "DISAGREES with clinical knowledge"
        else:
            verdict = "not distinguishable from zero (CI includes 0)"
        rows.append({"input": n, "expected_sign": exp[0], "why": exp[1], "std_coefficient": float(coef[j]),
                     "ci_lo": float(lo), "ci_hi": float(hi), "verdict": verdict})
    return pd.DataFrame(rows)


def grouped_importance(Xd, learners, repeats, folds):
    """What is each KIND of input worth? AUC (OOF, mean of the learners) with that group removed, and with only that
    group, against the full model; paired bootstrap on the same patients."""
    X, d = Xd.X, Xd.d
    tr = d.is_train

    def oof(cols):
        if not len(cols):
            return None
        ps = [trust.cv_learner(ln, X[:, cols], d, repeats, folds, [Xd.mono[c] for c in cols])[0] for ln in learners]
        return np.mean(ps, 0)
    allc = list(range(X.shape[1]))
    full = oof(allc)
    y = d.y[tr]
    rows = [{"group": "ALL inputs", "n_inputs": len(allc), "auc_with_all": stats.auc(y, full)}]
    for g, idx in Xd.groups.items():
        without = [c for c in allc if c not in idx]
        pw, po = oof(without), oof(idx)
        dw = rcv.paired(y, full, pw, 500) if pw is not None else (np.nan,) * 4
        rows.append({"group": g, "n_inputs": len(idx), "auc_without_group": stats.auc(y, pw) if pw is not None else np.nan,
                     "auc_drop_when_removed": -dw[0] if dw[0] == dw[0] else np.nan, "drop_ci_lo": -dw[2], "drop_ci_hi": -dw[1],
                     "drop_p": dw[3], "auc_only_this_group": stats.auc(y, po)})
    return pd.DataFrame(rows), full


def patient_cards(Xd, k=4, seed=0):
    """Why did the model say that for THIS patient? Exact additive contributions of the logistic regression (fitted on
    train) for val patients: confident-right, confident-wrong and uncertain ones."""
    X, d, names = Xd.X, Xd.d, Xd.names
    tr, va = np.flatnonzero(d.is_train), np.flatnonzero(~d.is_train)
    if len(va) < 10:
        return pd.DataFrame(), None
    p, m, (med, mu, sd) = trust.fit_predict("lr", X[tr], d.y[tr], X[va], return_model=True)
    Z = np.clip((np.where(np.isnan(X[va]), med, X[va]) - mu) / sd, -8, 8)
    C = Z * np.ravel(m.coef_)[None, :]
    y = d.y[va]
    thr = float(np.mean(d.y[tr]))                      # a calibrated model calls "pCR" above the training pCR rate
    right = (p >= thr) == (y == 1)
    conf = np.abs(p - thr)
    pick = []
    for label, mask, order in (("confident and right", right, -conf), ("confident and WRONG", ~right, -conf),
                               ("uncertain (near the threshold)", np.ones(len(va), bool), conf)):
        cand = np.flatnonzero(mask)
        for i in cand[np.argsort(order[cand])][:k]:
            pick.append((label, i))
    rows = []
    for label, i in pick:
        top = np.argsort(-np.abs(C[i]))[:4]
        text = "; ".join(f"{names[j]} {'raises' if C[i, j] > 0 else 'lowers'} the odds ({C[i, j]:+.2f})" for j in top)
        rows.append({"case": label, "pid": d.pid[va[i]], "cohort": d.cohort[va[i]], "subtype": d.sub[va[i]],
                     "predicted_pCR": float(p[i]), "true_pCR": int(y[i]), "top_drivers": text})
    return pd.DataFrame(rows), (pick, C, names, p, y)


def error_profile(table, p, y, thr, where):
    """Who does the model flag as 'likely pCR', and who does it get wrong? Profile of TP / FP / FN / TN."""
    g = trust.group_columns(table)
    yh = (p >= thr).astype(int)
    kind = np.where((yh == 1) & (y == 1), "TP: flagged, responded", np.where((yh == 1) & (y == 0), "FP: flagged, did not respond",
                                                                              np.where((yh == 0) & (y == 1), "FN: missed responder", "TN: not flagged, no pCR")))
    rows = []
    for k in sorted(set(kind)):
        m = kind == k
        age = pd.to_numeric(table.age, errors="coerce").to_numpy(float)
        rows.append({"set": where, "outcome": k, "n": int(m.sum()), "mean_age": float(np.nanmean(age[m])) if m.any() else np.nan,
                     "pct_post_menopausal": float((g["menopause"][m] == "post").mean()),
                     "pct_HR+/HER2-": float((g["subtype"][m] == "HR+/HER2-").mean()),
                     "pct_HER2+": float((g["subtype"][m] == "HER2+").mean()), "pct_TN": float((g["subtype"][m] == "TN").mean()),
                     "pct_duke": float((g["cohort"][m] == "duke").mean()), "pct_ispy2": float((g["cohort"][m] == "ispy2").mean()),
                     "mean_log_tumour_volume": float(np.nanmean(table.log_bbox_vol.to_numpy(float)[m])) if m.any() else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- image explanation
def image_explanations(Xd, a, out, plt):
    """Where does the image model look? Frozen SimCLR 3D encoder + probe (imgprobe.py); the central 2 x 2 cells of
    the 4 x 4 in-plane grid cover the tumour (the crop is 1.6x the tumour box), the 12 outer cells are the
    surroundings. Occluding a cell (replacing it by the patient's mean) changes the score by an amount that is its
    importance. A model that looks at the tumour changes most when the centre is erased."""
    import torch

    from . import imgprobe as ip
    from . import resid3d
    path = resid3d.find_ssl_weights(a.encoder)
    if Xd.caches is None or path is None:
        log("  image explanations skipped: " + ("no caches attached" if Xd.caches is None else
                                                  "no encoder_ssl.pt found (attach the step-13 output)"))
        return None, None
    dev = torch.device("cuda:0" if torch.cuda.is_available() and not a.cpu else "cpu")
    enc = ip.load_encoder(path, dev)
    X8, ok = ip.volumes(Xd.table, Xd.caches, a.workers, os.path.join(a.out, "volumes.npz") if a.cache_volumes else None)
    d = Xd.d
    E = ip.embed_float(enc, X8.float() / 255.0, dev)
    strata = np.char.add(d.cohort, d.y.astype(int).astype(str))
    probes = ip.ProbeSet(E, d.y, d.is_train, strata)
    clean = probes.score(E, np.arange(len(d.y)))
    va = np.flatnonzero(~d.is_train & ok)
    rng = np.random.default_rng(0)
    sel = rng.choice(va, min(a.occlusion_n, len(va)), replace=False)
    cells = ip.occlusion_cells()
    rows, maps = [], np.zeros((len(sel), 4, 4))
    for n, i in enumerate(sel):
        x = X8[i:i + 1].float() / 255.0
        mean = x.mean((2, 3, 4), keepdim=True)
        batch = x.repeat(len(cells), 1, 1, 1, 1)
        for c, (_, (z0, z1), (y0, y1), (x0, x1)) in enumerate(cells):
            batch[c, :, z0:z1, y0:y1, x0:x1] = mean[0]
        sc = probes.score(ip.embed_float(enc, batch, dev), np.full(len(cells), i))
        delta = np.abs(sc - clean[i])
        for c, cell in enumerate(cells):
            _, yi, xi = cell[0]
            maps[n, yi, xi] += delta[c]
        cen = np.array([ip.is_central(cl) for cl in cells])
        rows.append({"pid": d.pid[i], "label": int(d.y[i]), "central_mean_abs_change": float(delta[cen].mean()),
                     "outer_mean_abs_change": float(delta[~cen].mean()),
                     "central_share_of_total": float(delta[cen].sum() / max(delta.sum(), 1e-9))})
    occ = pd.DataFrame(rows)
    occ["central_to_outer_ratio"] = occ.central_mean_abs_change / occ.outer_mean_abs_change.clip(lower=1e-9)
    chan = []
    base_sel = probes.score(E[sel], sel)
    for c, nm in enumerate(ip.CHANNELS):
        x = X8[sel].float() / 255.0
        x[:, c] = x[:, c].mean((1, 2, 3), keepdim=True)
        s = probes.score(ip.embed_float(enc, x, dev), sel)
        yy = d.y[sel]
        chan.append({"channel_erased": nm, "mean_abs_score_change": float(np.mean(np.abs(s - base_sel))),
                     "auc_clean": stats.auc(yy, base_sel), "auc_after_erasing": stats.auc(yy, s)})
    chan = pd.DataFrame(chan)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    m = maps.mean(0)
    im = axes[0].imshow(m, cmap="magma")
    axes[0].set(title="mean |change in image score| when this cell is erased\n(centre 2x2 = tumour, outer ring = surroundings)")
    plt.colorbar(im, ax=axes[0])
    axes[1].bar(["central 4 cells", "outer 12 cells"], [occ.central_mean_abs_change.mean(), occ.outer_mean_abs_change.mean()])
    axes[1].set(ylabel="mean |change in logit score| per cell", title=f"{len(occ)} val patients")
    plt.tight_layout()
    plt.savefig(out / "occlusion_map.png", dpi=120)
    plt.close(fig)
    return occ, chan


# ------------------------------------------------------------------------------------------------------ report
def verdicts(summ, vs, fair_gaps, caltest, plaus, gi, pw, occ, chan, final):
    v = []
    s = summ.set_index("model")
    if final in s.index:
        f = s.loc[final]
        v.append(f"Final model `{final}`: OOF AUC {f.oof_auc:.3f}; val AUC {f.val_auc:.3f} "
                 f"(95% CI {f.val_auc_ci_lo:.2f}-{f.val_auc_ci_hi:.2f}); at the balanced (Youden) threshold on val: "
                 f"sensitivity {f.get('youden_sensitivity', np.nan):.2f}, specificity {f.get('youden_specificity', np.nan):.2f}, "
                 f"PPV {f.get('youden_PPV', np.nan):.2f}, NPV {f.get('youden_NPV', np.nan):.2f}.")
    if len(pw):
        r = pw[pw.set == "val"].iloc[0]
        v.append(f"Statistical power: with {int(r.n)} val patients ({int(r['pCR+'])} pCR) two models must differ by about "
                 f"{r.min_detectable_auc_gap:.2f} AUC before the difference can be detected; to detect +0.02 you would need "
                 f"~{int(r['patients_needed_for_gap_0.02'])} patients. Val-only differences smaller than that are noise, "
                 "which is why the headline numbers are OOF on ~1,100 patients.")
    if len(vs):
        sig = vs[(vs.reference == "subtype_lookup") & (vs.oof_p_holm < 0.05)]
        v.append(f"{len(sig)} of {int((vs.reference == 'subtype_lookup').sum())} models are significantly better than the "
                 "subtype lookup on OOF after Holm correction for testing many models: "
                 + (", ".join(sig.model.head(5)) + ("..." if len(sig) > 5 else "") if len(sig) else "none"))
    if len(fair_gaps):
        g = fair_gaps[fair_gaps.set == "oof"]
        bad = g[g.verdict == "DISPARITY"]
        if len(bad):
            for _, r in bad.iterrows():
                v.append(f"FAIRNESS FLAG: {r.grouping} = {r.group} vs {r.reference_group}: {r.metric} gap {r.gap:+.2f} "
                         f"(95% CI {r.ci_lo:+.2f} to {r.ci_hi:+.2f}).")
        else:
            v.append("Fairness: no group differs from its reference group by more than the size threshold with a CI that "
                     "excludes 0 (on OOF). That is the absence of detected disparity, not proof: small groups have wide CIs "
                     "(see fairness_gaps.csv).")
        ng = g[(g.grouping.isin(["age", "menopause", "race"])) & (g.metric == "auc")]
        for _, r in ng.iterrows():
            v.append(f"AUC by {r.grouping}: {r.group} {r.group_value:.2f} vs {r.reference_group} {r.reference_value:.2f} "
                     f"(gap {r.gap:+.2f}, CI {r.ci_lo:+.2f} to {r.ci_hi:+.2f}).")
    if len(caltest):
        for _, r in caltest.iterrows():
            if r.set != "oof":
                continue
            flag = "DIFFERS" if min(r.p_baseline_risk_differs, r.p_slope_differs) < 0.05 else "the same"
            v.append(f"Calibration across {r.grouping}: the score means {flag} in every group (baseline-risk test p = "
                     f"{r.p_baseline_risk_differs:.3f}, slope test p = {r.p_slope_differs:.3f}).")
    if len(plaus):
        bad = plaus[plaus.verdict.str.startswith("DISAGREES")]
        ok = plaus[plaus.verdict.str.startswith("agrees")]
        v.append(f"Plausibility: {len(ok)} inputs act as clinical knowledge predicts"
                 + (f"; {len(bad)} do NOT: " + ", ".join(bad.input) if len(bad) else "; none contradicts it") + ".")
    if len(gi):
        g = gi.iloc[1:].sort_values("auc_drop_when_removed", ascending=False)
        if len(g):
            r = g.iloc[0]
            v.append(f"What the model relies on: removing {r.group} costs {r.auc_drop_when_removed:+.3f} AUC "
                     f"(95% CI {r.drop_ci_lo:+.3f} to {r.drop_ci_hi:+.3f}, p {r.drop_p:.3f}), the largest of any input group.")
            im = gi[gi.group == "image scores"]
            if len(im):
                r = im.iloc[0]
                v.append(f"The image scores: removing them costs {r.auc_drop_when_removed:+.3f} AUC (p {r.drop_p:.3f}); "
                         "that is the image's own contribution once clinical data are known.")
    if occ is not None and len(occ):
        v.append(f"Where the image model looks: erasing the central (tumour) cells changes its score {occ.central_to_outer_ratio.median():.1f}x "
                 f"more per cell than erasing the surroundings (median over {len(occ)} patients; 1.0 = no preference), and the "
                 f"central 4 of 16 cells carry {occ.central_share_of_total.mean():.0%} of the total change (25% would mean no preference).")
        if chan is not None and len(chan):
            top = chan.sort_values("mean_abs_score_change", ascending=False).iloc[0]
            v.append(f"Strongest channel: erasing '{top.channel_erased}' changes the score most "
                     f"({top.mean_abs_score_change:.2f} logits).")
    return v


def write_report(out, a, d, summ, vs, pw, ztab, fair_g, fair_gaps, caltest, rep, plaus, gi, cards, prof, blind, occ, chan, final):
    L = [f"# Step 17: how well, how fairly and how explainably does each model work? ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Train {int(d.is_train.sum())} (OOF) / val {int((~d.is_train).sum())}. Final model: `{final}`. "
         "Thresholds are chosen on OOF only and applied to val. Test split never read.", "",
         "## Verdicts (plain language)", ""] + [f"- {x}" for x in verdicts(summ, vs, fair_gaps, caltest, plaus, gi, pw, occ, chan, final)]
    show = ["model", "oof_auc", "val_auc", "val_auc_ci_lo", "val_auc_ci_hi", "val_auprc", "val_brier", "val_ece",
            "youden_sensitivity", "youden_specificity", "youden_PPV", "youden_NPV", "youden_balanced_accuracy", "youden_F1", "youden_MCC"]
    L += ["", "## 1. Every model: discrimination and the Youden operating point (val)", "", rcv.md_table(summ[[c for c in show if c in summ]]),
          "", "## 2. Sensitivity / specificity / PPV / NPV / F1 / MCC / likelihood ratios at three operating points", "",
          "Balanced (Youden), rule-out (sensitivity >= 90%) and rule-in (specificity >= 90%), thresholds fixed on OOF. "
          "Sensitivity and specificity carry Wilson 95% CIs (`sens_ci_*`, `spec_ci_*` in zoo_metrics.csv).", "",
          rcv.md_table(ztab[(ztab.set == "val") & ztab.model.isin(list(summ.model.head(8)) + [m for m in ztab.model.unique() if m in ALWAYS])]
                       [["model", "operating_point", "threshold", "TP", "FP", "TN", "FN", "sensitivity", "specificity", "PPV", "NPV",
                         "balanced_accuracy", "F1", "MCC", "LR_plus", "LR_minus", "flagged_pct"]].drop_duplicates()), "",
          "## 3. Statistics: is a difference real?", "", "Paired bootstrap AUC differences, Holm-adjusted across all models "
          "(a model that is 'significant' only because 30 were tried is not).", "", rcv.md_table(vs) if len(vs) else "(none)", "",
          "### What the data can detect (power)", "", rcv.md_table(pw), "",
          "## 4. Fairness across patient groups", "",
          "Groups: cohort, HR/HER2 subtype, age (<50 / >=50), menopause, race. Subtype and cohort differ in pCR rate by "
          "design, so a gap there is expected; age, menopause and race are the demographic questions.", "",
          "### 4a. Representation (who is in the data)", "", rcv.md_table(rep[rep.cohort == "ALL"]), "",
          "### 4b. Per-group performance (OOF)", "", rcv.md_table(fair_g[fair_g.set == "oof"] if len(fair_g) else fair_g), "",
          "### 4c. Gaps against the largest group, with 95% bootstrap CIs (OOF)", "",
          rcv.md_table(fair_gaps[fair_gaps.set == "oof"]) if len(fair_gaps) else "(too few groups)", "",
          "### 4d. Does the score mean the same thing in every group? (calibration tests)", "",
          rcv.md_table(caltest) if len(caltest) else "(none)", "",
          "### 4e. Does removing demographics (age, menopause, race) make it fairer?", "",
          rcv.md_table(blind) if len(blind) else "(not run)", "",
          "## 5. Explainability", "", "### 5a. What kind of input does the model rely on? (drop-group ablation, OOF, paired)", "",
          rcv.md_table(gi), "", "### 5b. Does it behave the way clinical knowledge says it should?", "", rcv.md_table(plaus), "",
          "### 5c. Why did it say that for one patient? (val; the logistic regression's exact contributions)", "",
          rcv.md_table(cards) if len(cards) else "(no val)", "",
          "### 5d. Is it predicting for the right patients? Who is flagged, who is missed", "", rcv.md_table(prof), ""]
    if occ is not None:
        L += ["### 5e. Where does the image model look? (occlusion, val)", "", rcv.md_table(occ.describe().T.reset_index().rename(columns={"index": "quantity"})),
              "", rcv.md_table(chan), "", "![occlusion](occlusion_map.png)", ""]
    (out / "EXPLAIN_FAIRNESS_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:30]), flush=True)


# ------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", default=[], help="folders with oof_preds.csv / val_preds.csv / stack_inputs.csv (steps 11-15)")
    ap.add_argument("--out", default="runs/explain17")
    ap.add_argument("--zoo-top", type=int, default=3, help="best columns per predictions file in the all-models tables")
    ap.add_argument("--learners", nargs="*", default=["lr", "gbm"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-image", action="store_true", help="skip the occlusion analysis of the 3D image encoder")
    ap.add_argument("--encoder", default="", help="encoder_ssl.pt (default: search /kaggle/input)")
    ap.add_argument("--occlusion-n", type=int, default=60)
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

    log(f"step 1/6: the model inputs and every model's predictions | args {vars(a)}")
    Xd = dz.build(a.inputs, a.cache_root, a.prefer, a.cohorts, a.limit, repeats=a.repeats, folds=a.folds, jobs=a.jobs, log=log)
    d, table = Xd.d, Xd.table
    tr, va = d.is_train, ~d.is_train
    pairs = discover(a.inputs)
    zoo = collect_zoo(pairs, a.zoo_top)
    log(f"  {len(pairs)} predictions files -> {len(zoo)} models in the zoo")
    names_z = list(zoo)
    final = next((n for n in names_z if n.endswith(":final_calibrated")),
                 next((n for n in names_z if n.endswith("clinical+images|ensemble")), None))
    if final is None:                       # no step-15 output attached: refit a simple final-style ensemble here
        learners = trust.available_learners(a.learners)
        ps = [trust.cv_learner(ln, Xd.X, d, a.repeats, a.folds, Xd.mono) for ln in learners]
        o, v = np.mean([p[0] for p in ps], 0), np.mean([p[3] for p in ps], 0)
        po, pv = trust.calibrate(o, d.y[tr], v)
        mk = lambda m, s: pd.DataFrame({"pid": d.pid[m], "cohort": d.cohort[m], "label": d.y[m], "subtype": d.sub[m], "score": s})  # noqa: E731
        final = "this_run:final_calibrated"
        zoo[final] = (mk(tr, po), mk(va, pv))
        log("  no step-15 predictions attached: a calibrated lr+gbm ensemble was fitted here as the final model")
    if "subtype_lookup" not in zoo:
        rl, ol, vl = rcv.lookup(d, a.repeats, a.folds)
        mk = lambda m, s: pd.DataFrame({"pid": d.pid[m], "cohort": d.cohort[m], "label": d.y[m], "subtype": d.sub[m], "score": s})  # noqa: E731
        zoo["subtype_lookup"] = (mk(tr, ol), mk(va, vl))
    ref = "subtype_lookup"

    log("step 2/6: sensitivity, specificity and the other measures for every model; statistics")
    ztab, summ = zoo_tables(zoo)
    vs = zoo_vs_ref(zoo, ref, final)
    pw = power_table(zoo, final)

    log("step 3/6: fairness across patient groups")
    from src.data.metadata import load_metadata
    meta_all = load_metadata()                  # every patient: the predictions files may cover more than the cache-backed design
    fair_models = [final] + [n for n in names_z if n.endswith(("clinical|lr",)) or n == ref][:2]
    fair_g, fair_gaps, caltests = [], [], []
    for mn in dict.fromkeys(fair_models):
        o, v = zoo[mn]
        thr = trust.thresholds_on(o.label.to_numpy(float), o.score.to_numpy(float))["youden"]
        for where, fr in (("oof", o), ("val", v)):
            t = meta_all.loc[fr.pid.astype(str)]
            G = trust.group_columns(t)
            y, p = fr.label.to_numpy(float), fr.score.to_numpy(float)
            fair_g.append(group_table(y, p, G, thr, where).assign(model=mn))
            fair_gaps.append(gap_table(y, p, G, thr, where).assign(model=mn))
            caltests.append(calibration_tests(y, np.clip(p, 1e-4, 1 - 1e-4), G, where).assign(model=mn))
    fair_g, fair_gaps, caltest = pd.concat(fair_g), pd.concat(fair_gaps), pd.concat(caltests)
    rep = representation(table)
    fin_g, fin_gaps, fin_cal = fair_g[fair_g.model == final], fair_gaps[fair_gaps.model == final], caltest[caltest.model == final]

    log("step 4/6: what does the model rely on? (drop-group ablation, attribute-blind refit, plausibility, patient cards)")
    learners = trust.available_learners(a.learners)
    gi, full = grouped_importance(Xd, learners, a.repeats, a.folds)
    plaus = plausibility(Xd.X, Xd.names, d)
    cards, card_data = patient_cards(Xd)
    blind = pd.DataFrame()
    dem = Xd.groups.get("demographics (age, menopause, race)", [])
    if dem:
        keep = [c for c in range(Xd.X.shape[1]) if c not in dem]
        ps = [trust.cv_learner(ln, Xd.X[:, keep], d, a.repeats, a.folds, [Xd.mono[c] for c in keep])[0] for ln in learners]
        pb = np.mean(ps, 0)
        y = d.y[tr]
        G = trust.group_columns(table.loc[tr].reset_index(drop=True))
        rows = []
        for tag, pp in (("aware (all inputs)", full), ("blind (no age / menopause / race)", pb)):
            thr = trust.thresholds_on(y, pp)["youden"]
            gt = gap_table(y, pp, {k: v for k, v in G.items() if k in ("age", "menopause", "race")}, thr, "oof")
            gt = gt[gt.metric.isin(["tpr", "fpr", "auc"])]
            rows.append(gt.assign(model=tag, overall_auc=stats.auc(y, pp)))
        blind = pd.concat(rows)[["model", "overall_auc", "grouping", "group", "reference_group", "metric", "gap", "ci_lo", "ci_hi", "verdict"]]
    pf = zoo[final][0].set_index("pid").score.reindex(d.pid[tr]).to_numpy(float)
    okp = ~np.isnan(pf)
    prof = error_profile(table.loc[tr].reset_index(drop=True)[okp], pf[okp], d.y[tr][okp],
                         trust.thresholds_on(d.y[tr][okp], pf[okp])["youden"], "oof")

    occ = chan = None
    if not a.no_image:
        log("step 5/6: where does the image model look? (occlusion)")
        occ, chan = image_explanations(Xd, a, out, plt)
    else:
        log("step 5/6: image occlusion skipped (--no-image)")

    log("step 6/6: write the outputs and the report")
    ztab.to_csv(out / "zoo_metrics.csv", index=False)
    summ.to_csv(out / "zoo_summary.csv", index=False)
    vs.to_csv(out / "zoo_vs_ref.csv", index=False)
    pw.to_csv(out / "power.csv", index=False)
    fair_g.to_csv(out / "fairness_groups.csv", index=False)
    fair_gaps.to_csv(out / "fairness_gaps.csv", index=False)
    caltest.to_csv(out / "calibration_test.csv", index=False)
    rep.to_csv(out / "representation.csv", index=False)
    blind.to_csv(out / "blind_vs_aware.csv", index=False)
    gi.to_csv(out / "grouped_importance.csv", index=False)
    plaus.to_csv(out / "plausibility.csv", index=False)
    cards.to_csv(out / "patient_explanations.csv", index=False)
    prof.to_csv(out / "error_profile.csv", index=False)
    if occ is not None:
        occ.to_csv(out / "occlusion_patients.csv", index=False)
        chan.to_csv(out / "occlusion_channels.csv", index=False)
    if card_data is not None:
        pick, C, nm, p, y = card_data
        fig, axes = plt.subplots(2, 3, figsize=(14, 6.5))
        for ax, (label, i) in zip(axes.ravel(), [pk for pk in pick][:6]):
            top = np.argsort(-np.abs(C[i]))[:6][::-1]
            ax.barh([nm[j] for j in top], C[i, top], color=["tab:green" if C[i, j] > 0 else "tab:red" for j in top])
            ax.axvline(0, color="grey", lw=0.6)
            ax.set_title(f"{label}\np(pCR) {p[i]:.2f}, true {int(y[i])}", fontsize=8)
            ax.tick_params(labelsize=7)
        fig.suptitle("Why this prediction? contribution of each input to the log-odds (green raises, red lowers)")
        plt.tight_layout()
        plt.savefig(out / "patient_cards.png", dpi=120)
        plt.close(fig)
    write_report(out, a, d, summ, vs, pw, ztab, fin_g, fin_gaps, fin_cal, rep, plaus, gi, cards, prof, blind, occ, chan, final)
    log(f"done -> {out}")
    return summ


if __name__ == "__main__":
    main()
