"""Step 16: foundation-model benchmark. Same patients, same slices, same probe; only the pretraining changes.

    python -m src.vitonly.fm_bench --embeddings runs/emb --out runs/s16 --reference dinov2_b

Question: does pretraining on medical images give better, more site-robust MRI features for pCR than pretraining
on natural photos? Every encoder's per-slice embeddings (slice_embed.py, one npz per encoder) go through exactly
the step-11 recipe, so a difference in AUC can only come from the encoder:
    every tumour slice (up to 32), area-weighted mean -> impute -> (ComBat) -> standardise -> 32 whitened PCA
    components (all inside each fold, so a 2,048-d ResNet cannot win by being wider than a 256-d MedSAM)
    -> L2 logistic regression, C by inner CV; 5 x repeated 5-fold CV on train -> out-of-fold (OOF) AUC; refit -> val

Four analyses, one per sub-question (docs: the step-16 plan):
  H1 domain        OOF / val AUC per encoder, image only and + subtype, ComBat off / on; paired bootstrap vs the
                   reference (DINOv2-B), Holm-corrected over the encoders
  H2 site          (a) site leakage: balanced accuracy of predicting the acquisition protocol from the features
                   (5-fold CV), before / after ComBat (chance = 1 / number of protocols); (b) leave-one-cohort-out:
                   train on the train patients of two cohorts, test on the labelled train + val patients of the
                   third, raw and with label-free ComBat (fitted on the features of source + target patients, batch
                   = cohort, no covariates and no labels: harmonisation you could do at a new hospital)
  H3 added value   clinical (10 variables) + tumour volume, then + the encoder's image score (step-13 ladder):
                   paired OOF difference to clinical + volume
  H4 data          OOF AUC when each training fold keeps only 10 / 25 / 50 / 100% of its patients
                   (stratified by cohort x pCR, 3 repeats): which encoder needs the fewest labels?
Also written: linear_maps.npz, the probe's weights mapped back to the embedding space (every step after the
encoder is affine, so a patch token's contribution to the logit is exactly w . token: a class activation map,
the Grad-CAM equivalent for a linear head on mean-pooled tokens; see cam_maps()).
The test split is never read.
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
from .combat import ComBat  # noqa: E402
from .fm_zoo import ZOO, family  # noqa: E402

T0 = time.time()
PCA = 32
FRACS = (0.1, 0.25, 0.5, 1.0)


def log(msg):
    print(f"[fm_bench {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


def find_embeddings(paths, norm="sub"):
    """{encoder: npz path} from files / folders (slices_<encoder>_<norm>.npz, recursive)."""
    files = []
    for p in paths:
        files += [p] if os.path.isfile(p) else glob.glob(os.path.join(p, "**", f"slices_*_{norm}.npz"), recursive=True)
    out = {}
    for f in sorted(set(files)):
        m = re.match(rf"slices_(.+)_{re.escape(norm)}\.npz$", os.path.basename(f))
        if m and m.group(1) not in out:
            out[m.group(1)] = f
    return out


def holm(p):
    """Holm-Bonferroni adjusted p-values (NaN kept)."""
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    adj = np.full_like(p, np.nan)
    if ok.any():
        q = p[ok]
        order = np.argsort(q)
        m = len(q)
        a = np.maximum.accumulate((m - np.arange(m)) * q[order])
        res = np.empty(m)
        res[order] = np.minimum(a, 1.0)
        adj[ok] = res
    return adj


# ------------------------------------------------------------------------------------------------- H1
def comparisons(names, ref, d, preds, modes):
    """Every encoder vs the reference (and vs random weights), image-only and +subtype; ComBat effect per encoder."""
    c = rcv.col_name
    q = []
    for m in modes:
        q += [(f"vs {ref} ({m})", f"{ref} -> {n} ({m})", c(ref, m, False), c(n, m, False)) for n in names if n != ref]
    if "random_vit" in names:
        q += [("pretraining vs random (image)", f"random_vit -> {n}", c("random_vit", "image", False), c(n, "image", False))
              for n in names if n != "random_vit"]
    q += [("ComBat (image)", f"{n}: raw -> ComBat", c(n, "image", False), c(n, "image", True)) for n in names]
    if "+subtype" in modes:
        q += [("adds to subtype", f"subtype lookup -> {n} (+subtype)", "subtype_lookup", c(n, "+subtype", False))
              for n in names]
    cmp = rcv.compare(q, d, preds)
    if len(cmp):
        cmp["oof_p_holm"] = np.nan
        for g in cmp.question.unique():
            m = cmp.question == g
            cmp.loc[m, "oof_p_holm"] = holm(cmp.loc[m, "oof_p"].to_numpy())
    return cmp


# ------------------------------------------------------------------------------------------------- H2
def _prep(Xa, Xb):
    med = np.nanmedian(Xa, 0)
    med = np.where(np.isnan(med), 0.0, med)
    Xa, Xb = np.where(np.isnan(Xa), med, Xa), np.where(np.isnan(Xb), med, Xb)
    keep = Xa.std(0) > 1e-9
    return Xa[:, keep], Xb[:, keep]


def _std_pca(Xa, Xb, k=PCA, seed=0):
    from sklearn.decomposition import PCA as P
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    Xa, Xb = (Xa - mu) / sd, (Xb - mu) / sd
    k = max(1, min(k, Xa.shape[0] - 1, Xa.shape[1]))
    p = P(k, whiten=True, random_state=seed).fit(Xa)
    return p.transform(Xa), np.clip(p.transform(Xb), -10, 10)


def site_leakage(X, d, folds=5, seed=0):
    """Balanced accuracy of predicting the ComBat batch (acquisition protocol) from the features, train + val
    patients, 5-fold CV; ComBat (HR/HER2 covariates, as in the scorer) fitted on each fold's training rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    b = np.asarray(d.batch).astype(str)
    out = {}
    for cb in (False, True):
        pred = np.empty(len(b), dtype=object)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, b):
                Xa, Xb = _prep(X[tr], X[te])
                if cb:
                    k = ComBat().fit(Xa, b[tr], d.cov[tr])
                    Xa, Xb = k.transform(Xa, b[tr], d.cov[tr]), k.transform(Xb, b[te], d.cov[te])
                Xa, Xb = _std_pca(Xa, Xb, seed=seed)
                pred[te] = LogisticRegression(C=1.0, max_iter=3000).fit(Xa, b[tr]).predict(Xb)
        out["combat" if cb else "raw"] = balanced_accuracy_score(b, pred.astype(str))
    out["chance"] = 1.0 / len(set(b))
    out["n_batches"] = len(set(b))
    return out


def loco(X, d, seed=0):
    """Leave one cohort out. Source = train-split patients of the other two cohorts; target = every labelled
    train + val patient of the held-out cohort (the test split is never used). 'combat_free' fits ComBat on the
    features of source + target with batch = cohort, no covariates, no labels."""
    rows = []
    tr_all = d.is_train
    for c in d.cohorts:
        src_rows = np.flatnonzero(tr_all & (d.cohort != c))
        tgt_rows = np.flatnonzero(d.cohort == c)
        y_t = d.y[tgt_rows]
        if len(set(y_t)) < 2 or len(src_rows) < 20:
            continue
        for variant in ("raw", "combat_free"):
            Xa, Xb = _prep(X[src_rows], X[tgt_rows])
            if variant == "combat_free":
                both = np.vstack([Xa, Xb])
                bb = np.r_[d.cohort[src_rows], d.cohort[tgt_rows]]
                both = ComBat().fit_transform(both, bb, None)
                Xa, Xb = both[:len(src_rows)], both[len(src_rows):]
            Xa, Xb = _std_pca(Xa, Xb, seed=seed)
            m = rcv._logreg(Xa, d.y[src_rows], rcv.CS, 3, seed)
            p = m.predict_proba(Xb)[:, 1]
            lo, hi = stats.bootstrap_auc_ci(y_t, p, n=1000)
            rows.append({"held_out": c, "variant": variant, "n": len(tgt_rows), "pcr": int(y_t.sum()),
                         "auc": stats.auc(y_t, p), "ci_lo": lo, "ci_hi": hi})
    return rows


# ------------------------------------------------------------------------------------------------- H4
def data_efficiency(X, d, fracs=FRACS, repeats=3, folds=5, seed=0):
    """OOF AUC (image only, no ComBat) when each outer training fold keeps a stratified fraction of its rows."""
    out = {}
    tr = d.is_train
    for f in fracs:
        s, n = np.zeros(len(d.y)), np.zeros(len(d.y))
        for k, (a, b) in enumerate(rcv.outer_folds(d, repeats, folds, seed)):
            if f < 1:
                rng = np.random.default_rng(seed * 1000 + k)
                strata = np.char.add(d.cohort[a], d.y[a].astype(int).astype(str))
                keep = np.concatenate([rng.choice(np.flatnonzero(strata == g),
                                                  max(1, int(round(f * (strata == g).sum()))), replace=False)
                                       for g in np.unique(strata)])
                a = a[np.sort(keep)]
            if len(set(d.y[a])) < 2:
                continue
            m = rcv.BlockModel("image", False, PCA, seed=seed).fit([X[a]], d.y[a], d.sub[a], d.batch[a], d.cov[a])
            s[b] += m.predict([X[b]], d.sub[b], d.batch[b], d.cov[b])
            n[b] += 1
        ok = tr & (n > 0)
        out[f] = stats.auc(d.y[ok], s[ok] / n[ok]) if ok.sum() > 10 else np.nan
    return out


# ------------------------------------------------------------------------------------------------- CAM
def linear_map(X, d, seed=0):
    """Fit the image-only probe (no ComBat, PCA 32) on all train patients; return (w, b) in embedding space such
    that logit(x) = w . x + b for any pooled embedding x (ignoring the +-10 clip). Because the pooled patient
    vector is a weighted mean of patch tokens, w . token is that patch's exact share of the logit."""
    tr = d.is_train
    m = rcv.BlockModel("image", False, PCA, seed=seed).fit([X[tr]], d.y[tr], d.sub[tr], d.batch[tr], d.cov[tr])
    blk, lr = m.blocks[0], m.pooled
    coef = lr.coef_.ravel()
    if blk.pc is not None:
        A = blk.pc.components_.T / np.sqrt(blk.pc.explained_variance_)[None, :]      # z -> whitened PCs
        wz = A @ coef
        bz = float(lr.intercept_[0] - blk.pc.mean_ @ wz)
    else:
        wz, bz = coef, float(lr.intercept_[0])
    w = np.zeros(X.shape[1])
    w[blk.keep] = wz / blk.sd
    b = bz - float((blk.mu / blk.sd) @ wz)
    return w, b


def cam_maps(encoder, x, w):
    """(N, h, w) per-patch contribution to the pCR logit for one slice batch x (N, 3, 224, 224), normalised."""
    import torch
    with torch.no_grad():
        t, (gh, gw) = encoder.tokens(x)
        wt = torch.as_tensor(w, dtype=t.dtype, device=t.device)
        return (t @ wt).view(len(x), gh, gw).float().cpu().numpy()


# ------------------------------------------------------------------------------------------------- H3
def added_value(names, best_cols, preds, d, table, caches, repeats, folds, jobs):
    """Step-13 ladder: clinical + volume, then + each encoder's image score (logit)."""
    from .stacking import clinical_block, image_basics, logit
    clin = clinical_block(table)
    vol, _ = image_basics(table, caches, jobs)
    base_r, base_o, base_v = rcv.evaluate([clin, vol[:, None]], d, "image", False, repeats, folds)
    rows = [{"model": "clinical + volume", "encoder": "", **{k: base_r.get(k) for k in ("oof_auc", "val_auc", "val_ci_lo", "val_ci_hi")}}]
    out_preds = {"clinical + volume": (base_o, base_v)}
    yt = d.y[d.is_train]
    for n in names:
        col = best_cols.get(n)
        if col not in preds:
            continue
        s = np.full(len(d.y), np.nan)
        s[d.is_train], s[~d.is_train] = preds[col][0], preds[col][1]
        r, o, v = rcv.evaluate([clin, vol[:, None], logit(s)[:, None]], d, "image", False, repeats, folds)
        dl = rcv.paired(yt, base_o, o)
        dv = rcv.paired(d.y[~d.is_train], base_v, v) if len(v) else (np.nan,) * 4
        rows.append({"model": f"clinical + volume + {n}", "encoder": n, "oof_auc": r["oof_auc"],
                     "val_auc": r.get("val_auc"), "val_ci_lo": r.get("val_ci_lo"), "val_ci_hi": r.get("val_ci_hi"),
                     "oof_gain": dl[0], "oof_gain_ci_lo": dl[1], "oof_gain_ci_hi": dl[2], "oof_gain_p": dl[3],
                     "val_gain": dv[0], "val_gain_p": dv[3]})
        out_preds[f"clinical + volume + {n}"] = (o, v)
    return pd.DataFrame(rows), out_preds


# ------------------------------------------------------------------------------------------------- main
def summary(res, names, leak, lo, eff, add, ref):
    """One row per encoder: the numbers the report needs, side by side."""
    rows = []
    for n in names:
        r = res[res.set == n]

        def g(mode, cb, k):
            x = r[(r["mode"] == mode) & (r.combat == cb)]
            return float(x[k].iloc[0]) if len(x) and k in x else np.nan
        row = {"encoder": n, "family": family(n), "pretraining": ZOO.get(n, ("", "?"))[1],
               "oof_image": g("image", False, "oof_auc"), "oof_image_combat": g("image", True, "oof_auc"),
               "val_image": g("image", False, "val_auc"), "val_ci_lo": g("image", False, "val_ci_lo"),
               "val_ci_hi": g("image", False, "val_ci_hi"),
               "oof_within_subtype": g("image", False, "oof_within_subtype"),
               "oof_+subtype": g("+subtype", False, "oof_auc"), "val_+subtype": g("+subtype", False, "val_auc")}
        for c in ("duke", "ispy1", "ispy2"):
            row[f"val_{c}"] = g("image", False, f"val_{c}")
        if n in leak:
            row["site_bacc_raw"], row["site_bacc_combat"] = leak[n]["raw"], leak[n]["combat"]
        for x in lo:
            if x["encoder"] == n:
                row[f"loco_{x['held_out']}_{x['variant']}"] = x["auc"]
        if n in eff:
            for f, v in eff[n].items():
                row[f"oof_{int(f * 100)}pct"] = v
        if add is not None and len(add):
            a = add[add.encoder == n]
            if len(a):
                row["clin_vol_plus_img_oof"] = float(a.oof_auc.iloc[0])
                row["gain_over_clin_vol"] = float(a.oof_gain.iloc[0])
                row["gain_p"] = float(a.oof_gain_p.iloc[0])
        rows.append(row)
    s = pd.DataFrame(rows)
    return s.sort_values("oof_image", ascending=False)


def write_report(out, a, d, res, cmp, summ, leak_df, loco_df, eff_df, add, skipped):
    show = ["set", "mode", "combat"] + rcv.key_cols(d) + ["oof_vs_lookup", "oof_vs_lookup_p"]
    L = [f"# Step 16 results: foundation-model benchmark ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Train {int(d.is_train.sum())} / val {int((~d.is_train).sum())} patients. Every encoder: frozen, every "
         f"tumour slice (area-weighted mean), {PCA} whitened PCA components inside each fold, L2 logistic regression; "
         f"{a.repeats} x {a.folds}-fold CV on train (OOF), refit -> val. Reference: `{a.reference}`.", ""]
    if skipped:
        L += ["Encoders not run: " + "; ".join(f"`{k}`: {v}" for k, v in skipped.items()), ""]
    L += ["## Summary: one row per encoder", "", rcv.md_table(summ), "",
          "`oof_*` = all ~1,100 train patients (low noise); `val_*` = 177 patients (95% CI about +-0.08); "
          "`site_bacc` = how well the protocol can be guessed from the features (lower = less scanner signal); "
          "`loco_<cohort>` = trained without that cohort; `oof_<k>pct` = trained on k% of each training fold.", ""]
    if len(cmp):
        for q in cmp.question.unique():
            c = cmp[cmp.question == q].drop(columns=["question", "a", "b"])
            L += [f"## {q}", "", "b - a on the same patients (positive = b better); `oof_p_holm` corrects for the "
                  "number of encoders compared.", "", rcv.md_table(c), ""]
    if len(leak_df):
        L += ["## H2a: site leakage (balanced accuracy of predicting the protocol)", "", rcv.md_table(leak_df), ""]
    if len(loco_df):
        L += ["## H2b: leave-one-cohort-out AUC", "", rcv.md_table(loco_df), ""]
    if len(eff_df):
        L += ["## H4: data efficiency (OOF AUC by fraction of training labels)", "", rcv.md_table(eff_df), ""]
    if add is not None and len(add):
        L += ["## H3: does the image score add to clinical + volume?", "", rcv.md_table(add), ""]
    L += ["## Every configuration", "", rcv.md_table(res[[c for c in show if c in res]]), ""]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12 + len(summ)]), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", nargs="+", required=True, help="npz files or folders with slices_<enc>_<norm>.npz")
    ap.add_argument("--norm", default="sub")
    ap.add_argument("--out", default="runs/step16")
    ap.add_argument("--reference", default="dinov2_b")
    ap.add_argument("--modes", nargs="+", default=["image", "+subtype"], choices=list(rcv.MODES))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fracs", nargs="*", type=float, default=list(FRACS))
    ap.add_argument("--no-loco", action="store_true")
    ap.add_argument("--no-added-value", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--cohorts", nargs="*", default=["ispy1", "ispy2", "duke"])
    ap.add_argument("--cache-root", nargs="*", default=None)
    ap.add_argument("--prefer", default="v2", choices=["v1", "v2", "raw", "uint8"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skipped", default="", help="'enc: reason; enc: reason' from the embedding step (report only)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from .radiomics2 import load_table
    from .slice_embed import load, pooled

    log(f"step 1/6: patients and embeddings | args {vars(a)}")
    table, caches, _ = load_table(a.cache_root, a.prefer, a.cohorts, a.limit)
    d = rcv.Data(table, (table.split == "train").to_numpy(), "protocol")
    found = find_embeddings(a.embeddings, a.norm)
    order = [n for n in ZOO if n in found] + [n for n in found if n not in ZOO]
    X = {}
    for n in order:
        e = load(found[n])
        X[n] = pooled(e, table, "area")
        cov = float((~np.isnan(X[n]).all(1)).mean())
        log(f"  {n:16s} {found[n]} | dim {X[n].shape[1]} | patients covered {cov:.0%}")
        if cov < 0.8:
            log(f"  WARNING {n}: only {cov:.0%} of the patients have embeddings (rest imputed with the train median)")
    if not X:
        raise SystemExit(f"no slices_*_{a.norm}.npz under {a.embeddings}")
    names = list(X)
    ref = a.reference if a.reference in X else names[0]
    skipped = dict(x.split(":", 1) for x in a.skipped.split(";") if ":" in x)
    log(f"  train {int(d.is_train.sum())} | val {int((~d.is_train).sum())} | encoders {names} | reference {ref}")

    log("step 2/6 (H1): score every encoder (repeated nested CV, ComBat off / on)")
    sets = [(n, [X[n]], [PCA]) for n in names]
    res, preds = rcv.run_grid(sets, d, a.modes, (False, True), a.repeats, a.folds, a.jobs, log)
    res["family"] = res.set.map(lambda s: family(s) if s != "subtype_lookup" else "clinical")
    cmp = comparisons(names, ref, d, preds, a.modes)
    for r in cmp.itertuples():
        log(f"  {r.comparison}: OOF {r.oof_auc_a:.3f} -> {r.oof_auc_b:.3f} ({r.oof_diff:+.3f}, p {r.oof_p:.3f}, "
            f"Holm {r.oof_p_holm:.3f}) | val {r.val_auc_a:.3f} -> {r.val_auc_b:.3f}")

    log("step 3/6 (H2): site leakage and leave-one-cohort-out")
    leak, lo = {}, []
    for n in names:
        leak[n] = site_leakage(X[n], d)
        log(f"  {n}: protocol guessed with balanced accuracy {leak[n]['raw']:.3f} raw, {leak[n]['combat']:.3f} after "
            f"ComBat (chance {leak[n]['chance']:.3f})")
        if not a.no_loco:
            for r in loco(X[n], d):
                lo.append({"encoder": n, **r})
                log(f"  {n}: LOCO {r['held_out']} {r['variant']}: AUC {r['auc']:.3f} ({r['ci_lo']:.2f}-{r['ci_hi']:.2f})")
    leak_df = pd.DataFrame([{"encoder": n, **v} for n, v in leak.items()])
    loco_df = pd.DataFrame(lo)

    log(f"step 4/6 (H4): data efficiency {a.fracs}")
    eff = {n: data_efficiency(X[n], d, a.fracs, repeats=min(3, a.repeats), folds=a.folds) for n in names}
    eff_df = pd.DataFrame([{"encoder": n, **{f"{int(f * 100)}%": v for f, v in e.items()}} for n, e in eff.items()])
    for r in eff_df.itertuples(index=False):
        log("  " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r))

    best = rcv.best_of(res, names, "image")                # best ComBat variant by CV, per encoder
    add, add_preds = None, {}
    if not a.no_added_value:
        log("step 5/6 (H3): clinical + volume + image score (step-13 ladder)")
        add, add_preds = added_value(names, best, preds, d, table, caches, a.repeats, a.folds, a.jobs)
        for r in add.itertuples():
            log(f"  {r.model}: OOF {r.oof_auc:.3f} | val {r.val_auc:.3f}"
                + (f" | gain {r.oof_gain:+.3f} (p {r.oof_gain_p:.3f})" if r.encoder else ""))

    log("step 6/6: outputs (results, comparisons, predictions, stack inputs, linear maps for CAM)")
    maps = {}
    for n in names:
        w, b = linear_map(X[n], d)
        maps[f"{n}__w"], maps[f"{n}__b"] = w.astype(np.float32), np.float32(b)
    np.savez(out / "linear_maps.npz", **maps)
    summ = summary(res, names, leak, lo, eff, add, ref)
    res.to_csv(out / "results.csv", index=False)
    cmp.to_csv(out / "comparisons.csv", index=False)
    summ.to_csv(out / "summary_encoders.csv", index=False)
    leak_df.to_csv(out / "site_leakage.csv", index=False)
    loco_df.to_csv(out / "loco.csv", index=False)
    eff_df.to_csv(out / "data_efficiency.csv", index=False)
    if add is not None:
        add.to_csv(out / "added_value.csv", index=False)
    oof, val = rcv.preds_frames(d, {**preds, **add_preds})
    oof.to_csv(out / "oof_preds.csv", index=False)
    val.to_csv(out / "val_preds.csv", index=False)
    stack = rcv.stack_frame(d, {f"s16_{n}": preds[c] for n, c in best.items()})
    stack.to_csv(out / "stack_inputs.csv", index=False)
    write_report(out, a, d, res, cmp, summ, leak_df, loco_df, eff_df, add, skipped)
    log(f"done -> {out}")
    return summ


if __name__ == "__main__":
    main()
