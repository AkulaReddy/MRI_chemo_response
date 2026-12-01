"""Step 11 scoring: steps 9 and 10 fixed and combined, every setting scored by repeated nested CV.

    python -m src.vitonly.step11 --features runs/r2 --embeddings runs/emb/slices_dinov2_b_sub.npz --out runs/s11

Inputs: radiomics2.py's features.csv (+ qc.csv) and slice_embed.py's per-slice ViT embeddings (optional).
Feature sets, each a fix for one weakness of steps 9 / 10 (ablation pairs in brackets):
    kin16              step 9's best family, unchanged: the reference to beat
    volume_only        tumour size from our own mask (is it just size?)
    tumour_s9norm      3D tumour radiomics, step-9 normalisation, cleaned mask
    tumour_n4nyul      the same features after N4 + Nyul                    [normalisation: s9norm -> n4nyul]
    tumour+peri        + peritumoral rings                                    [peritumoral region]
    radiomics2         + habitats                                             [intratumoral heterogeneity]
    radiomics2+kin16   + the step-9 kinetic numbers
    vit_mid8           frozen DINOv2, step 10's 8 central slices, plain mean
    vit_all            every tumour slice, area-weighted                      [all slices: mid8 -> all]
    combined           radiomics2 + kin16 + vit_all                           [does the ViT add to radiomics?]
x subtype mode (image / +subtype / per_subtype) x ComBat (off / on, batch = acquisition protocol).
The ViT blocks are reduced to 32 whitened PCA components inside each fold, so 768 columns cannot drown the
~240 radiomics columns.
Outputs: results.csv, comparisons.csv, oof_preds.csv, val_preds.csv, stack_inputs.csv (for step 13), RESULTS.md.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import src

src.hide_broken_torchaudio()
from . import rcv  # noqa: E402

T0 = time.time()
PCA_VIT = 32


def log(msg):
    print(f"[step11 {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


def feature_sets(feat: pd.DataFrame, emb, table, pca_vit=PCA_VIT):
    def block(prefix):
        cols = [c for c in feat.columns if c.startswith(prefix)]
        return feat[cols].to_numpy(float) if cols else None
    b = {p: block(p) for p in ("kin_", "vol_", "t9_", "tn_", "peri_", "hab_")}
    sets = [("kin16", ["kin_"]), ("volume_only", ["vol_"]), ("tumour_s9norm", ["t9_"]), ("tumour_n4nyul", ["tn_"]),
            ("tumour+peri", ["tn_", "peri_"]), ("radiomics2", ["tn_", "peri_", "hab_"]),
            ("radiomics2+kin16", ["tn_", "peri_", "hab_", "kin_"])]
    out = [(name, [b[p] for p in ps], [None] * len(ps)) for name, ps in sets if all(b[p] is not None for p in ps)]
    if emb is not None:
        from .slice_embed import pooled
        mid8, area = pooled(emb, table, "mid8"), pooled(emb, table, "area")
        out += [("vit_mid8", [mid8], [pca_vit]), ("vit_all", [area], [pca_vit])]
        if all(b[p] is not None for p in ("tn_", "peri_", "hab_", "kin_")):
            out.append(("combined", [b["tn_"], b["peri_"], b["hab_"], b["kin_"], area], [None] * 4 + [pca_vit]))
    return out


def ablations(modes):
    """(question, label, column a, column b): the paired comparisons that answer 'did the fix help?'."""
    c = rcv.col_name
    q = []
    for m in [x for x in ("image", "+subtype") if x in modes]:
        q += [("normalisation", f"step-9 norm -> N4 + Nyul ({m})", c("tumour_s9norm", m, False), c("tumour_n4nyul", m, False)),
              ("peritumoral", f"tumour -> + rings ({m})", c("tumour_n4nyul", m, False), c("tumour+peri", m, False)),
              ("habitats", f"+ rings -> + habitats ({m})", c("tumour+peri", m, False), c("radiomics2", m, False)),
              ("vs step 9", f"kin16 (step 9 best) -> radiomics2 ({m})", c("kin16", m, False), c("radiomics2", m, False)),
              ("vs step 9", f"kin16 (step 9 best) -> combined ({m})", c("kin16", m, False), c("combined", m, False)),
              ("all slices", f"ViT 8 mid slices (step 10) -> all slices ({m})", c("vit_mid8", m, False), c("vit_all", m, False)),
              ("ViT + radiomics", f"radiomics2+kin16 -> + ViT ({m})", c("radiomics2+kin16", m, False), c("combined", m, False))]
        for s in ("radiomics2", "combined"):
            q.append(("ComBat", f"{s}: no ComBat -> ComBat ({m})", c(s, m, False), c(s, m, True)))
    for s in ("kin16", "radiomics2", "combined", "vit_all"):
        for m in [x for x in ("+subtype", "per_subtype") if x in modes]:
            q.append(("adds to subtype", f"subtype lookup -> {s} ({m})", "subtype_lookup", c(s, m, False)))
    if "per_subtype" in modes and "+subtype" in modes:
        for s in ("radiomics2", "combined"):
            q.append(("subtype-aware", f"{s}: +subtype -> per_subtype", c(s, "+subtype", False), c(s, "per_subtype", False)))
    return q


def write_report(res, cmp, d, out, qc, a):
    show = ["set", "mode", "combat", "n_features"] + rcv.key_cols(d) + ["oof_vs_lookup", "oof_vs_lookup_p"]
    lines = [f"# Step 11 results: steps 9 + 10 fixed and combined ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Train {int(d.is_train.sum())} / val {int((~d.is_train).sum())} patients. Every row: {a.repeats} x "
             f"{a.folds}-fold CV on train (C chosen by an inner 3-fold CV), out-of-fold (OOF) predictions for every "
             "train patient, then a refit on all train scored on val.", "",
             "Rank by `cv_auc`. `oof_*` = AUC of the OOF predictions on all train patients (overall / mean within "
             "subtype / mean within cohort): the low-noise numbers. `val_*` = the confirmation on 177 patients "
             "(95% CI about +-0.08). `oof_vs_lookup` = paired OOF AUC difference to the subtype lookup table.", ""]
    if qc is not None and "qc_dice_clean" in qc and qc.qc_dice_clean.notna().any():
        lines += [f"Tumour mask check (I-SPY, {int(qc.qc_dice_clean.notna().sum())} patients): Dice with the shipped "
                  f"mask {qc.qc_dice_clean.mean():.3f} for our cleaned mask vs {qc.qc_dice_step9.mean():.3f} for the "
                  f"step-9 threshold mask. N4 applied to {int(qc.qc_n4.sum())}/{len(qc)} patients.", ""]
    lines += ["## Top 20 by CV AUC", "", rcv.md_table(res[[c for c in show if c in res]].head(20)), ""]
    for m in ("image", "+subtype", "per_subtype"):
        r = res[(res["mode"] == m) & (~res.combat)]
        if len(r):
            lines += [f"## Every feature set, {m}, no ComBat", "", rcv.md_table(r[[c for c in show if c in r]]), ""]
    if len(cmp):
        for q in cmp.question.unique():
            c = cmp[cmp.question == q].drop(columns=["question", "a", "b"])
            lines += [f"## {q}", "", "b - a on the same patients (positive = the change helped); OOF on all train "
                      "patients, val on 177.", "", rcv.md_table(c), ""]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, help="radiomics2.py output folder (features.csv, qc.csv)")
    ap.add_argument("--embeddings", default=None, help="slice_embed.py npz (optional)")
    ap.add_argument("--out", default="runs/step11")
    ap.add_argument("--modes", nargs="+", default=list(rcv.MODES), choices=list(rcv.MODES))
    ap.add_argument("--no-combat", action="store_true", help="skip the ComBat variants")
    ap.add_argument("--batch", default="protocol", choices=["cohort", "protocol"], help="ComBat batch")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--pca-vit", type=int, default=PCA_VIT)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"step 1/4: load features | args {vars(a)}")
    feat = pd.read_csv(Path(a.features) / "features.csv", dtype={"pid": str})
    qc_path = Path(a.features) / "qc.csv"
    qc = pd.read_csv(qc_path, dtype={"pid": str}) if qc_path.exists() else None
    table = rcv.table_for(feat.pid, feat.split)
    d = rcv.Data(table, (feat.split == "train").to_numpy(), a.batch)
    emb = None
    if a.embeddings and Path(a.embeddings).exists():
        from .slice_embed import load
        emb = load(a.embeddings)
        log(f"  embeddings {a.embeddings}: {len(emb['pid'])} patients, {len(emb['area'])} slices")
    elif a.embeddings:
        log(f"  WARNING: {a.embeddings} not found: the ViT sets are skipped")
    sets = feature_sets(feat, emb, table, a.pca_vit)
    log(f"  train {int(d.is_train.sum())} | val {int((~d.is_train).sum())} | feature sets: "
        + ", ".join(f"{n} ({sum(np.shape(b)[1] for b in bl)})" for n, bl, _ in sets))
    log("step 2/4: score every configuration")
    combats = (False,) if a.no_combat else (False, True)
    res, preds = rcv.run_grid(sets, d, a.modes, combats, a.repeats, a.folds, a.jobs, log)
    log("step 3/4: paired comparisons (did each fix help?)")
    cmp = rcv.compare(ablations(a.modes), d, preds)
    for r in cmp.itertuples():
        log(f"  {r.comparison}: OOF {r.oof_auc_a:.3f} -> {r.oof_auc_b:.3f} ({r.oof_diff:+.3f}, p {r.oof_p:.3f}) | "
            f"val {r.val_auc_a:.3f} -> {r.val_auc_b:.3f} ({r.val_diff:+.3f}, p {r.val_p:.3f})")
    log("step 4/4: write the outputs")
    res.to_csv(out / "results.csv", index=False)
    cmp.to_csv(out / "comparisons.csv", index=False)
    oof, val = rcv.preds_frames(d, preds)
    oof.to_csv(out / "oof_preds.csv", index=False)
    val.to_csv(out / "val_preds.csv", index=False)
    best = rcv.best_of(res, ["kin16", "radiomics2", "radiomics2+kin16", "vit_all", "combined"], "image")
    stack = rcv.stack_frame(d, {f"s11_{s.replace('+', '_')}": preds[col] for s, col in best.items()})
    vol = feat[["pid", "vol_log_mm3"]] if "vol_log_mm3" in feat else None
    if vol is not None:
        stack = stack.merge(vol, on="pid", how="left")
    stack.to_csv(out / "stack_inputs.csv", index=False)
    log("  image-only scores for step 13 (best ComBat variant by CV): " + ", ".join(f"{s} -> {c}" for s, c in best.items()))
    write_report(res, cmp, d, out, qc, a)
    log(f"done -> {out}")
    return res


if __name__ == "__main__":
    main()
