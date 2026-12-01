"""Step 13b: subtype-aware stacking of clinical data, tumour volume and every image model's out-of-fold score.

    python -m src.vitonly.stacking --inputs runs/s11 runs/s12 runs/ssl --out runs/stack

Why: in steps 9-11 the image never added significantly to the HR/HER2 subtype (best: +0.011 over the lookup on
val), but those tests gave each model the subtype in its own way, on 177 patients. Every multi-centre pCR model
that held up externally combined imaging with clinical data (e.g. ClinRAG-GRAPH 2026: 0.77 / 0.71 external; our
own best so far is the F2 clinical + image fusion, 0.690). Stacking is the cleanest way to ask "does the image add
anything to the clinical variables?":
  level 1  every image model's OUT-OF-FOLD probability on the train patients (from steps 11, 12, 13a, read from
           their stack_inputs.csv; patients' own labels never reach their own score) and its val prediction;
           plus the step-9 kinetic score and the tumour volume from our cleaned mask, computed here
  level 2  a logistic regression on clinical variables (age, menopause, race, HR, HER2 / subtype) + log tumour
           volume + the logit of each image score, scored by the same repeated nested CV (rcv.py)
Variants add one input at a time, so each paired comparison answers one question (does volume add to clinical?
does radiomics add? the MST? the self-supervised encoder?). Subtype awareness: `x subtype` lets every image score
have its own slope in each subtype (an interaction term), `per_subtype` fits one level-2 model per subtype.
Missing inputs (a step not run / not attached) are left out automatically and reported.
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import src

src.hide_broken_torchaudio()
from . import rcv  # noqa: E402
from .kinetics import kinetic_features  # noqa: E402
from .radiomics2 import load_table  # noqa: E402
from .roi import volume_features  # noqa: E402
from .slabs import load_slab  # noqa: E402

T0 = time.time()
SCORE_ORDER = ["s11_radiomics2", "s11_radiomics2_kin16", "s11_combined", "s11_vit_all", "s12_mst", "s12_attn_mil",
               "s12_mean", "s12_mst_noaux", "s13_ssl3d"]


def log(msg):
    print(f"[stacking {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


def clinical_block(table):
    """age, menopause, race (missing -> train-free fill + indicator), HR, HER2 (missing -> 0.5)."""
    out = {}
    for c in ("age", "menopause", "race_white", "race_black"):
        v = pd.to_numeric(table[c], errors="coerce") if c in table else pd.Series(np.nan, index=table.index)
        out[c] = v.to_numpy(float)                       # NaN imputed with the fold's train median in rcv
        out[c + "_missing"] = v.isna().to_numpy(float)
    out["HR"] = table.HR.astype(float).fillna(0.5).to_numpy()
    out["HER2"] = table.HER2.astype(float).fillna(0.5).to_numpy()
    df = pd.DataFrame(out)
    return df.loc[:, df.std() > 0].to_numpy(float)


def _one(path, sxy, sz):
    try:
        slab = load_slab(path)
        return volume_features(slab, sxy, sz)["vol_log_mm3"], kinetic_features(slab, sxy, sz)
    except Exception as e:
        print(f"  ERROR {path}: {type(e).__name__}: {e}", flush=True)
        return np.nan, np.full(16, np.nan, np.float32)


def image_basics(table, caches, jobs):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=jobs)(delayed(_one)(Path(caches[r.cohort]) / f"{r.pid}.npz", r.xy_spacing, r.slice_thick)
                                for r in table.itertuples())
    return np.array([r[0] for r in res], float), np.stack([r[1] for r in res]).astype(float)


def find_inputs(dirs):
    files = []
    for d in dirs:
        if os.path.isfile(d):
            files.append(d)
        else:
            files += sorted(glob.glob(os.path.join(d, "**", "stack_inputs.csv"), recursive=True))
    return sorted(set(files))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", default=[], help="folders / files with stack_inputs.csv")
    ap.add_argument("--out", default="runs/stacking")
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
    log(f"step 1/4: patients, clinical variables, tumour volume, kinetic score | args {vars(a)}")
    table, caches, _ = load_table(a.cache_root, a.prefer, a.cohorts, a.limit)
    d = rcv.Data(table, (table.split == "train").to_numpy(), "protocol")
    vol, kin = image_basics(table, caches, a.jobs)
    clin = clinical_block(table)
    log(f"  train {int(d.is_train.sum())} | val {int((~d.is_train).sum())} | clinical columns {clin.shape[1]} | "
        f"tumour volume missing for {int(np.isnan(vol).sum())}")
    r, o, v = rcv.evaluate([kin], d, "image", False, a.repeats, a.folds)
    scores = {"s13_kin16": (o, v)}
    log(f"  kinetic16 level-1 score: oof {r['oof_auc']:.3f} | val {r.get('val_auc', np.nan):.3f}")

    log("step 2/4: level-1 scores from the other steps")
    for f in find_inputs(a.inputs):
        df = pd.read_csv(f, dtype={"pid": str})
        cols = [c for c in df.columns if c.startswith(("s11_", "s12_", "s13_", "s16_"))]
        m = pd.DataFrame({"pid": d.pid, "split": np.where(d.is_train, "train", "val")}).merge(
            df[["pid", "split"] + cols], on="pid", how="left", suffixes=("", "_in"))
        bad = (m.split_in.notna() & (m.split_in != m.split)).sum()
        if bad:
            log(f"  WARNING {f}: {bad} patients have a different split there: file skipped")
            continue
        for c in cols:
            x = m[c].to_numpy(float)
            miss = np.isnan(x).mean()
            if miss > 0.2:
                log(f"  {f}: {c} missing for {miss:.0%} of the patients: skipped")
                continue
            scores[c] = (x[d.is_train], x[~d.is_train])
            log(f"  {f}: {c} (missing {miss:.0%}, imputed with the train median)")
    avail = [s for s in SCORE_ORDER if s in scores]
    log(f"  image scores available: s13_kin16 + {avail if avail else 'none from steps 11-13a (attach their outputs)'}")

    def score_block(names):
        X = np.full((len(d.y), len(names)), np.nan)
        for j, n in enumerate(names):
            X[d.is_train, j], X[~d.is_train, j] = scores[n][0], scores[n][1]
        return logit(X)

    def inter(names):
        S = np.nan_to_num(score_block(names), nan=0.0)
        return np.hstack([S * oh[:, [k]] for k in range(oh.shape[1])])
    oh = rcv.onehot_subtype(d.sub)
    V = vol[:, None]
    best_r = next((s for s in ("s11_radiomics2", "s11_radiomics2_kin16", "s11_combined") if s in scores), None)
    best_m = next((s for s in ("s12_mst", "s12_attn_mil", "s12_mean") if s in scores), None)
    img_all = ["s13_kin16"] + [s for s in avail if s not in ("s12_mst_noaux",)]
    variants = [("clinical", [clin], "image"), ("clinical+volume", [clin, V], "image"),
                ("clinical+volume+kin16", [clin, V, score_block(["s13_kin16"])], "image")]
    if best_r:
        variants.append((f"clinical+volume+{best_r}", [clin, V, score_block([best_r])], "image"))
    if best_m:
        variants.append((f"clinical+volume+{best_m}", [clin, V, score_block([best_m])], "image"))
    if "s13_ssl3d" in scores:
        variants.append(("clinical+volume+s13_ssl3d", [clin, V, score_block(["s13_ssl3d"])], "image"))
    variants += [("clinical+volume+all_images", [clin, V, score_block(img_all)], "image"),
                 ("clinical+volume+all_images x subtype", [clin, V, score_block(img_all), inter(img_all)], "image"),
                 ("clinical+volume+all_images per_subtype", [clin, V, score_block(img_all)], "per_subtype")]

    log(f"step 3/4: level-2 models ({len(variants)} variants, {a.repeats} x {a.folds}-fold CV each)")
    from joblib import Parallel, delayed
    rl, ol, vl = rcv.lookup(d, a.repeats, a.folds)
    preds = {"subtype_lookup": (ol, vl)}
    rows = [{"model": "subtype_lookup", "inputs": "-", **rl}]
    res = Parallel(n_jobs=a.jobs)(delayed(rcv.evaluate)(blocks, d, mode, False, a.repeats, a.folds)
                                  for _, blocks, mode in variants)
    for (name, blocks, mode), (r, o, v) in zip(variants, res):
        preds[name] = (o, v)
        dl = rcv.paired(d.y[d.is_train], ol, o)
        rows.append({"model": name, "inputs": int(sum(b.shape[1] for b in blocks)), **r,
                     "oof_vs_lookup": dl[0], "oof_vs_lookup_p": dl[3]})
        log(f"  {name}: cv {r['cv_auc']:.3f} | oof {r['oof_auc']:.3f} (within subtype {r['oof_within_subtype']:.3f}) | "
            f"val {r.get('val_auc', np.nan):.3f} | oof vs lookup {dl[0]:+.3f} (p {dl[3]:.3f})")
    res = pd.DataFrame(rows)
    names = [n for n, _, _ in variants]
    pairs = [("clinical baseline", "subtype lookup -> clinical", "subtype_lookup", "clinical"),
             ("tumour volume", "clinical -> + volume", "clinical", "clinical+volume")]
    pairs += [("image adds to clinical", f"clinical+volume -> {n}", "clinical+volume", n) for n in names[2:]]
    pairs += [("subtype-aware", "all_images -> x subtype", "clinical+volume+all_images", "clinical+volume+all_images x subtype"),
              ("subtype-aware", "all_images -> per_subtype", "clinical+volume+all_images", "clinical+volume+all_images per_subtype")]
    cmp = rcv.compare(pairs, d, preds)

    log("step 4/4: write the outputs")
    res.to_csv(out / "results.csv", index=False)
    cmp.to_csv(out / "comparisons.csv", index=False)
    o_df, v_df = rcv.preds_frames(d, preds)
    o_df.to_csv(out / "oof_preds.csv", index=False)
    v_df.to_csv(out / "val_preds.csv", index=False)
    show = ["model", "inputs"] + rcv.key_cols(d) + ["oof_vs_lookup", "oof_vs_lookup_p"]
    lines = [f"# Step 13b results: subtype-aware stacking ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Train {int(d.is_train.sum())} / val {int((~d.is_train).sum())}. Level-1 image scores: "
             + ", ".join(["s13_kin16"] + avail) + ". Every level-2 model: "
             f"{a.repeats} x {a.folds}-fold CV on the train OOF scores, then a refit scored on val.", "",
             "## Level-2 models", "", rcv.md_table(res[[c for c in show if c in res]]), "",
             "## Paired comparisons (b - a, same patients)", "", rcv.md_table(cmp.drop(columns=["question", "a", "b"])), ""]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    log(f"done -> {out}")
    return res


if __name__ == "__main__":
    main()
