"""Repeated nested cross-validation for steps 11-13: one honest scorer for every feature set.

Why: steps 9 and 10 ranked settings by one 5-fold CV on train and confirmed on 177 val patients, whose AUC has a
95% CI of about +-0.08, so most differences were noise. Here every configuration gets
    cv_auc        mean AUC over R x 5 outer folds (R repeats with different shuffles) on the train split
    oof_*         the out-of-fold prediction of every train patient (averaged over the R repeats): AUC on all
                  ~1,100 train patients, overall, within each subtype and within each cohort. A paired test on
                  1,100 patients has far more power than one on 177.
    val_*         refit on all train, scored on val: the confirmation, overall / per cohort / per subtype
The regularisation strength C is chosen by an inner 3-fold CV inside every outer fold (LogisticRegressionCV),
so the outer score never sees the data used to tune C (step 9 tuned C on the scoring folds: slightly optimistic).

Features come in blocks (e.g. tumour radiomics, peritumoral rings, ViT embedding). Every block is imputed
(train median), optionally harmonised with ComBat (fitted on the fold's training rows), standardised and, if it
is wide (a 768-d ViT embedding), reduced with PCA (whitened) so one block cannot outweigh the others just by its
number of columns. Then an L2 logistic regression, in one of three subtype modes:
    image        image features only
    +subtype     image features + the HR/HER2 subtype one-hot (additive)
    per_subtype  one model per subtype (HR+/HER2-, HER2+, TN): the image may mean different things in each
                 subtype (Braman 2017; I-SPY2 subtype-specific models). Small groups fall back to +subtype.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src import stats

from .combat import ComBat

CS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
MODES = ("image", "+subtype", "per_subtype")
SUBTYPES = ("HR+/HER2-", "HER2+", "TN")
SUB_KEY = {"HR+/HER2-": "hrpos_her2neg", "HER2+": "her2pos", "TN": "tn"}
SUBTYPE_OF = {"HRposHER2neg": "HR+/HER2-", "HER2pos": "HER2+", "TripleNeg": "TN"}


class Data:
    """Everything the scorer needs about the patients, aligned row by row with every feature block."""

    def __init__(self, table: pd.DataFrame, is_train, batch_how: str = "cohort"):
        from .features import batches_of, covariates_of
        self.table = table.reset_index(drop=True)
        self.is_train = np.asarray(is_train, bool)
        self.pid = self.table.pid.astype(str).to_numpy()
        self.y = self.table.pCR.to_numpy(float)
        self.cohort = self.table.cohort.to_numpy(str)
        self.sub = self.table.HR_HER2_STATUS.map(SUBTYPE_OF).fillna("unknown").to_numpy(str)
        self.batch = batches_of(self.table, batch_how, self.is_train)
        self.cov = covariates_of(self.table)
        self.cohorts = sorted(set(self.cohort))


def onehot_subtype(sub):
    return np.stack([sub == s for s in SUBTYPES], 1).astype(float)


class _Block:
    """impute -> (ComBat) -> standardise -> (PCA, whitened) for one feature block, fitted on training rows."""

    def __init__(self, combat: bool, pca: int, seed: int):
        self.combat, self.pca, self.seed = combat, pca, seed

    def fit_transform(self, X, batch, cov):
        X = np.asarray(X, float)
        med = np.nanmedian(X, 0) if len(X) else np.zeros(X.shape[1])
        self.med = np.where(np.isnan(med), 0.0, med)
        X = np.where(np.isnan(X), self.med, X)
        self.keep = X.std(0) > 1e-9
        X = X[:, self.keep]
        self.cb = None
        if self.combat and X.shape[1] and len(set(batch)) > 1:
            self.cb = ComBat().fit(X, batch, cov)
            X = self.cb.transform(X, batch, cov)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        X = (X - self.mu) / self.sd
        self.pc = None
        if self.pca and X.shape[1] > self.pca:
            from sklearn.decomposition import PCA
            k = max(1, min(self.pca, X.shape[0] - 1, X.shape[1]))
            self.pc = PCA(n_components=k, whiten=True, random_state=self.seed).fit(X)
            X = self.pc.transform(X)
        return X

    def transform(self, X, batch, cov):
        X = np.asarray(X, float)
        X = np.where(np.isnan(X), self.med, X)[:, self.keep]
        if self.cb is not None:                   # a batch absent from the training rows (tiny debug folds): no ComBat
            known = np.isin(np.asarray(batch).astype(str), self.cb.batches)
            if known.any():
                X = X.copy()
                X[known] = self.cb.transform(X[known], np.asarray(batch)[known], np.asarray(cov)[known])
        X = (X - self.mu) / self.sd
        if self.pc is not None:
            X = self.pc.transform(X)
        return np.clip(X, -10, 10)                    # a far outlier in val must not dominate the logit


def _logreg(X, y, Cs, inner, seed):
    """L2 logistic regression; C by inner stratified CV (AUC) when both classes are large enough, else C = 0.1."""
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold
    n_min = int(min((y == 0).sum(), (y == 1).sum()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if n_min >= 2 * inner:
            cv = StratifiedKFold(inner, shuffle=True, random_state=seed)
            return LogisticRegressionCV(Cs=list(Cs), cv=cv, scoring="roc_auc", max_iter=5000).fit(X, y)
        return LogisticRegression(C=0.1, max_iter=5000).fit(X, y)


class BlockModel:
    def __init__(self, mode="image", combat=False, pca=None, Cs=CS, inner=3, seed=0, min_group=40):
        """pca: None, one int (every block wider than it is reduced) or one value per block (0/None = off)."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
        self.mode, self.combat, self.pca, self.Cs, self.inner, self.seed = mode, combat, pca, Cs, inner, seed
        self.min_group = min_group

    def _design(self, blocks, sub, batch, cov, fit):
        if fit:
            pcas = list(self.pca) if isinstance(self.pca, (list, tuple)) else [self.pca] * len(blocks)
            self.blocks = [_Block(self.combat, k, self.seed) for k in pcas]
            parts = [b.fit_transform(X, batch, cov) for b, X in zip(self.blocks, blocks)]
        else:
            parts = [b.transform(X, batch, cov) for b, X in zip(self.blocks, blocks)]
        Z = np.hstack(parts) if parts else np.zeros((len(sub), 0))
        return Z

    def fit(self, blocks, y, sub, batch, cov):
        y = np.asarray(y, float)
        Z = self._design(blocks, sub, batch, cov, fit=True)
        self.prior = float(y.mean())
        Zs = np.hstack([Z, onehot_subtype(sub)])
        self.pooled = None
        if self.mode == "image":
            self.pooled = _logreg(Z, y, self.Cs, self.inner, self.seed) if Z.shape[1] else None
        else:
            self.pooled = _logreg(Zs, y, self.Cs, self.inner, self.seed)
        self.per = {}
        if self.mode == "per_subtype":
            for s in SUBTYPES:
                m = sub == s
                ys = y[m]
                if m.sum() >= self.min_group and min((ys == 0).sum(), (ys == 1).sum()) >= 5 and Z.shape[1]:
                    self.per[s] = _logreg(Z[m], ys, self.Cs, self.inner, self.seed)
        return self

    def predict(self, blocks, sub, batch, cov):
        Z = self._design(blocks, sub, batch, cov, fit=False)
        if self.mode == "image":
            return self.pooled.predict_proba(Z)[:, 1] if self.pooled is not None else np.full(len(Z), self.prior)
        p = self.pooled.predict_proba(np.hstack([Z, onehot_subtype(sub)]))[:, 1]
        for s, m_ in self.per.items():
            m = sub == s
            if m.any():
                p[m] = m_.predict_proba(Z[m])[:, 1]
        return p


# ----------------------------------------------------------------------------------------------- evaluation
def outer_folds(d: Data, repeats: int, folds: int, seed: int = 0):
    """[(train_rows, test_rows)] over the train split, stratified by cohort x pCR; identical for every config
    (same seeds), so OOF predictions of different models are paired patient by patient."""
    from sklearn.model_selection import StratifiedKFold
    idx = np.flatnonzero(d.is_train)
    strata = np.char.add(d.cohort[idx], d.y[idx].astype(int).astype(str))
    out = []
    with warnings.catch_warnings():                 # tiny debug subsets: a stratum smaller than the fold count
        warnings.simplefilter("ignore")
        for r in range(repeats):
            for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed + r).split(idx, strata):
                out.append((idx[a], idx[b]))
    return out


def subgroup_aucs(y, p, groups, names, prefix):
    out = {}
    for g in names:
        m = groups == g
        out[f"{prefix}_{SUB_KEY.get(g, g)}"] = stats.auc(y[m], p[m]) if m.sum() > 2 else float("nan")
    vals = [v for v in out.values() if v == v]
    return out, (float(np.mean(vals)) if vals else float("nan"))


def metrics(d: Data, oof, val, fold_aucs=None, n_boot=1000):
    tr, va = d.is_train, ~d.is_train
    yt, yv = d.y[tr], d.y[va]
    row = {}
    if fold_aucs is not None:
        row["cv_auc"], row["cv_auc_sd"] = float(np.nanmean(fold_aucs)), float(np.nanstd(fold_aucs))
    row["oof_auc"] = stats.auc(yt, oof)
    row["oof_ci_lo"], row["oof_ci_hi"] = stats.bootstrap_auc_ci(yt, oof, n=n_boot)
    s, row["oof_within_subtype"] = subgroup_aucs(yt, oof, d.sub[tr], SUBTYPES, "oof")
    c, row["oof_within_cohort"] = subgroup_aucs(yt, oof, d.cohort[tr], d.cohorts, "oof")
    row.update(s), row.update(c)
    if va.any():
        row["val_auc"] = stats.auc(yv, val)
        row["val_ci_lo"], row["val_ci_hi"] = stats.bootstrap_auc_ci(yv, val, n=n_boot)
        s, row["val_within_subtype"] = subgroup_aucs(yv, val, d.sub[va], SUBTYPES, "val")
        c, row["val_within_cohort"] = subgroup_aucs(yv, val, d.cohort[va], d.cohorts, "val")
        row.update(s), row.update(c)
    return row


def evaluate(blocks, d: Data, mode="image", combat=False, repeats=5, folds=5, pca=None, seed=0, Cs=CS):
    """(metrics row, oof (n_train,), val (n_val,)) for one configuration."""
    blocks = [np.asarray(X, float) for X in blocks]
    tr = d.is_train
    fold_aucs, s, n = [], np.zeros(len(d.y)), np.zeros(len(d.y))
    for a, b in outer_folds(d, repeats, folds, seed):
        m = BlockModel(mode, combat, pca, Cs, seed=seed).fit([X[a] for X in blocks], d.y[a], d.sub[a], d.batch[a], d.cov[a])
        p = m.predict([X[b] for X in blocks], d.sub[b], d.batch[b], d.cov[b])
        fold_aucs.append(stats.auc(d.y[b], p))
        s[b] += p
        n[b] += 1
    oof = (s / np.maximum(n, 1))[tr]
    val = np.zeros(0)
    if (~tr).any():
        m = BlockModel(mode, combat, pca, Cs, seed=seed).fit([X[tr] for X in blocks], d.y[tr], d.sub[tr], d.batch[tr], d.cov[tr])
        val = m.predict([X[~tr] for X in blocks], d.sub[~tr], d.batch[~tr], d.cov[~tr])
    return metrics(d, oof, val, fold_aucs), oof, val


def lookup(d: Data, repeats=5, folds=5, seed=0):
    """The subtype lookup table (each subtype -> its training pCR rate): OOF on the same folds, and val."""
    def rate(rows):
        r = pd.Series(d.y[rows]).groupby(d.sub[rows]).mean()
        return lambda q: pd.Series(d.sub[q]).map(r).fillna(d.y[rows].mean()).to_numpy(float)
    s, n, fold_aucs = np.zeros(len(d.y)), np.zeros(len(d.y)), []
    for a, b in outer_folds(d, repeats, folds, seed):
        p = rate(a)(b)
        fold_aucs.append(stats.auc(d.y[b], p))
        s[b] += p
        n[b] += 1
    tr = d.is_train
    oof = (s / np.maximum(n, 1))[tr]
    val = rate(np.flatnonzero(tr))(np.flatnonzero(~tr)) if (~tr).any() else np.zeros(0)
    return metrics(d, oof, val, fold_aucs), oof, val


def paired(y, p_ref, p_new, n=1000):
    """AUC(new) - AUC(ref) on the same patients: (diff, ci_lo, ci_hi, p)."""
    if len(y) < 5 or len(set(np.asarray(y).tolist())) < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    r = stats.paired_bootstrap_auc_diff(y, p_ref, p_new, n=n)
    return r["diff"], r["ci"][0], r["ci"][1], r["p"]


def key_cols(d: Data):
    """The columns shown in printed tables and RESULTS files, in order."""
    return (["cv_auc", "cv_auc_sd", "oof_auc", "oof_within_subtype", "oof_within_cohort", "val_auc", "val_ci_lo",
             "val_ci_hi", "val_within_subtype", "val_within_cohort"]
            + [f"val_{SUB_KEY[s]}" for s in SUBTYPES] + [f"val_{c}" for c in d.cohorts])


def md_table(df, floatfmt=3):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if v != v else f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


def table_for(pids, splits) -> pd.DataFrame:
    """Metadata rows (load_metadata) for these patients in this order, with their split."""
    from src.data.metadata import load_metadata
    meta = load_metadata()
    t = meta.loc[[str(p) for p in pids]].copy()
    t["split"] = list(splits)
    return t.reset_index(drop=True)


def col_name(name, mode, combat):
    return f"{name}|{mode}|{'combat' if combat else 'raw'}"


def run_grid(feature_sets, d: Data, modes=MODES, combats=(False, True), repeats=5, folds=5, jobs=4, log=print,
             seed=0):
    """Score every (feature set x subtype mode x ComBat) configuration.
    feature_sets: [(name, [block arrays], pca per block)]. Returns (results DataFrame, {column: (oof, val)})
    including the subtype lookup reference (column 'subtype_lookup')."""
    import time
    from joblib import Parallel, delayed
    r, oof, val = lookup(d, repeats, folds, seed)
    rows = [{"set": "subtype_lookup", "mode": "lookup", "combat": False, "n_features": 0, **r}]
    preds = {"subtype_lookup": (oof, val)}
    log(f"  subtype lookup: cv {r['cv_auc']:.3f} | oof {r['oof_auc']:.3f} | val {r.get('val_auc', np.nan):.3f}")
    grid = [(name, blocks, pca, m, cb) for name, blocks, pca in feature_sets for m in modes for cb in combats]
    log(f"  {len(feature_sets)} feature sets x {len(modes)} subtype modes x {len(combats)} ComBat = {len(grid)} "
        f"configurations, each {repeats} x {folds}-fold CV (C by inner 3-fold CV) + refit on train")
    t = time.time()
    step = max(1, jobs * 2)
    for s in range(0, len(grid), step):
        part = grid[s:s + step]
        res = Parallel(n_jobs=jobs)(delayed(evaluate)(blocks, d, m, cb, repeats, folds, pca, seed)
                                    for _, blocks, pca, m, cb in part)
        for i, ((name, blocks, pca, m, cb), (row, o, v)) in enumerate(zip(part, res)):
            col = col_name(name, m, cb)
            preds[col] = (o, v)
            dl = paired(d.y[d.is_train], preds["subtype_lookup"][0], o)
            rows.append({"set": name, "mode": m, "combat": cb, "n_features": int(sum(np.shape(b)[1] for b in blocks)),
                         **row, "oof_vs_lookup": dl[0], "oof_vs_lookup_p": dl[3]})
            log(f"  [{s + i + 1}/{len(grid)}] {col}: cv {row['cv_auc']:.3f} +- {row['cv_auc_sd']:.3f} | oof "
                f"{row['oof_auc']:.3f} (within subtype {row['oof_within_subtype']:.3f}) | val "
                f"{row.get('val_auc', np.nan):.3f} | oof vs lookup {dl[0]:+.3f} (p {dl[3]:.3f})")
        done = min(s + step, len(grid))
        el = time.time() - t
        log(f"  {done}/{len(grid)} done, {el / 60:.1f} min, eta {el / done * (len(grid) - done) / 60:.1f} min")
    return pd.DataFrame(rows).sort_values("cv_auc", ascending=False, na_position="last"), preds


def compare(pairs, d: Data, preds, n=1000):
    """Paired AUC differences (b - a) on the same patients, on the train OOF predictions and on val.
    pairs: [(question, label, col_a, col_b)]; pairs with a missing column are skipped."""
    rows = []
    yt, yv = d.y[d.is_train], d.y[~d.is_train]
    for q, label, a, b in pairs:
        if a not in preds or b not in preds:
            continue
        o = paired(yt, preds[a][0], preds[b][0], n)
        v = paired(yv, preds[a][1], preds[b][1], n) if len(yv) else (np.nan,) * 4
        rows.append({"question": q, "comparison": label, "a": a, "b": b,
                     "oof_auc_a": stats.auc(yt, preds[a][0]), "oof_auc_b": stats.auc(yt, preds[b][0]),
                     "oof_diff": o[0], "oof_ci_lo": o[1], "oof_ci_hi": o[2], "oof_p": o[3],
                     "val_auc_a": stats.auc(yv, preds[a][1]) if len(yv) else np.nan,
                     "val_auc_b": stats.auc(yv, preds[b][1]) if len(yv) else np.nan,
                     "val_diff": v[0], "val_p": v[3]})
    return pd.DataFrame(rows)


def preds_frames(d: Data, preds):
    """(oof DataFrame over train patients, val DataFrame over val patients), one column per configuration."""
    tr = d.is_train
    base_t = pd.DataFrame({"pid": d.pid[tr], "cohort": d.cohort[tr], "label": d.y[tr], "subtype": d.sub[tr]})
    base_v = pd.DataFrame({"pid": d.pid[~tr], "cohort": d.cohort[~tr], "label": d.y[~tr], "subtype": d.sub[~tr]})
    oof = pd.concat([base_t, pd.DataFrame({k: v[0] for k, v in preds.items()})], axis=1)
    val = pd.concat([base_v, pd.DataFrame({k: v[1] for k, v in preds.items() if len(v[1])})], axis=1)
    return oof, val


def best_of(res, sets, mode="image"):
    """{set: best column by cv_auc among its ComBat variants in `mode`}."""
    out = {}
    for s in sets:
        r = res[(res.set == s) & (res["mode"] == mode)]
        if len(r):
            b = r.sort_values("cv_auc", ascending=False).iloc[0]
            out[s] = col_name(s, mode, bool(b.combat))
    return out


def stack_frame(d: Data, scores: dict):
    """One row per patient for stacking in step 13: OOF score for train rows, val prediction for val rows.
    scores: {column: (oof (n_train,), val (n_val,))}."""
    df = pd.DataFrame({"pid": d.pid, "split": np.where(d.is_train, "train", "val"), "cohort": d.cohort,
                       "label": d.y, "subtype": d.sub})
    for k, (oof, val) in scores.items():
        v = np.full(len(d.y), np.nan)
        v[d.is_train] = oof
        if len(val):
            v[~d.is_train] = val
        df[k] = v
    return df
