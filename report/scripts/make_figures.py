"""Regenerates every quantitative figure of the report from the project's own saved outputs.

    python report/scripts/make_figures.py

Inputs (read only):
    data/metadata/BreastDCEDL_metadata_min_crop.csv, data/splits/split_v1.csv   dataset statistics
    final results/step*/results/vaib/step*/...                                  OOF / validation predictions, tables
    results/A, results/B, results/C, results/vaib                               earlier runs (logs)
    report/data_extracts/step17|18_notebook_stdout.txt                          printed tables of the steps 17-18 runs
Outputs:
    report/figures/generated/*.pdf   (vector figures used by the LaTeX source)
    report/figures/generated/verification_log.txt  (AUCs recomputed from the saved predictions vs the logged ones)

No number is typed in by hand except where a comment says where it was transcribed from.
The held-out test split is never read (the predictions files do not contain it).
"""
from __future__ import annotations

import io
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (auc as sk_auc, average_precision_score, precision_recall_curve, roc_auc_score,
                             roc_curve)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "final results"
OUT = ROOT / "report" / "figures" / "generated"
EXT = ROOT / "report" / "data_extracts"
OUT.mkdir(parents=True, exist_ok=True)
LOG = []

# ---------------------------------------------------------------------------------------------- style
# Categorical slots 1-5 of the validated reference palette (fixed order), neutrals for references.
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
RED, GREEN, MAGENTA = "#ec4647", "#008a17", "#ee7fac"
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
NAVY = "#1f3a5f"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.alpha": 0.8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.8, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "axes.titleweight": "regular", "axes.titlelocation": "left",
})
COHORT_COL = {"ispy1": BLUE, "ispy2": ORANGE, "duke": AQUA}
COHORT_NAME = {"ispy1": "I-SPY1", "ispy2": "I-SPY2", "duke": "Duke"}
SUB_COL = {"HR+/HER2-": BLUE, "HER2+": ORANGE, "TN": AQUA}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def log(msg):
    LOG.append(msg)
    print(msg)


# ---------------------------------------------------------------------------------------------- stats
def auc_ci(y, p, n=1000, seed=0):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            v.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.quantile(v, [0.025, 0.975])
    return float(roc_auc_score(y, p)), float(lo), float(hi)


def paired_diff(y, pa, pb, n=2000, seed=0):
    y, pa, pb = map(np.asarray, (y, pa, pb))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            d.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    d = np.array(d)
    est = roc_auc_score(y, pb) - roc_auc_score(y, pa)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return est, np.quantile(d, 0.025), np.quantile(d, 0.975), min(p, 1.0)


def ece10(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def op_point(y, p, thr):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1); npv = tn / max(tn + fn, 1)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, sens=sens, spec=spec, ppv=ppv, npv=npv)


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def spec_threshold(y, p, spec=0.90):
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(fpr <= 1 - spec)[0]
    return float(thr[ok[-1]])


# ---------------------------------------------------------------------------------------------- loading
def load_preds(rel_oof, rel_val):
    o = pd.read_csv(FR / rel_oof)
    v = pd.read_csv(FR / rel_val)
    return o, v


S13 = "step13/results/vaib/step13/"
STK = load_preds(S13 + "stacking/oof_preds.csv", S13 + "stacking/val_preds.csv")
SSL = load_preds(S13 + "ssl3d/oof_preds.csv", S13 + "ssl3d/val_preds.csv")
S11 = load_preds("step11/results/vaib/step11/scores/oof_preds.csv", "step11/results/vaib/step11/scores/val_preds.csv")
S12 = load_preds("step12/results/vaib/step12/mst/oof_preds.csv", "step12/results/vaib/step12/mst/val_preds.csv")
S14 = load_preds("step14/results/vaib/step14/resid3d/oof_preds.csv", "step14/results/vaib/step14/resid3d/val_preds.csv")
S15 = load_preds("step15/results/vaib/step15/oof_preds.csv", "step15/results/vaib/step15/val_preds.csv")
S16 = load_preds("step16/results/vaib/step16/oof_preds.csv", "step16/results/vaib/step16/val_preds.csv")


def col(pair, name, which):
    df = pair[0] if which == "oof" else pair[1]
    return df[name].to_numpy(float)


def lab(pair, which):
    df = pair[0] if which == "oof" else pair[1]
    return df["label"].to_numpy(int)


# =============================================================================================== DATA
def data_figures():
    m = pd.read_csv(ROOT / "data/metadata/BreastDCEDL_metadata_min_crop.csv")
    sp = pd.read_csv(ROOT / "data/splits/split_v1.csv")
    sp["cohort"] = sp["cohort"].str.lower()
    lab_ = sp[sp.labeled]
    # --- statistics written to the log (cited in chapter 3)
    tot = sp.groupby("cohort").agg(n=("pid", "size"), labelled=("labeled", "sum"))
    log("DATA cohort totals:\n" + tot.to_string())
    ct = lab_.groupby(["cohort", "split"]).agg(n=("pid", "size"), pcr=("pCR", "sum")).reset_index()
    log("DATA labelled per cohort x split:\n" + ct.to_string())
    log("DATA labelled per split: " + str(lab_.groupby("split").agg(n=("pid", "size"), pcr=("pCR", "sum")).to_dict()))
    unl = sp[~sp.labeled].groupby("split").size()
    log("DATA unlabelled per split: " + str(unl.to_dict()))

    # ---- Fig D1: cohorts and splits
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    order = ["train", "val", "test"]
    x = np.arange(3)
    w = 0.26
    for k, c in enumerate(["ispy1", "ispy2", "duke"]):
        n = [int(ct[(ct.cohort == c) & (ct.split == s)].n.iloc[0]) for s in order]
        ax[0].bar(x + (k - 1) * w, n, w * 0.92, color=COHORT_COL[c], label=COHORT_NAME[c])
        for xi, ni in zip(x + (k - 1) * w, n):
            ax[0].text(xi, ni + 12, str(ni), ha="center", fontsize=6.8, color=INK)
    ax[0].set_xticks(x, ["train", "validation", "test"])
    ax[0].set_ylabel("labelled patients")
    ax[0].set_title("(a) Labelled patients")
    ax[0].legend(ncol=1, loc="upper right", handlelength=1)
    ax[0].set_ylim(0, 930)
    # pCR rate per cohort x split
    for k, c in enumerate(["ispy1", "ispy2", "duke"]):
        r = []
        for s in order:
            row = ct[(ct.cohort == c) & (ct.split == s)].iloc[0]
            r.append(100 * row.pcr / row.n)
        ax[1].bar(x + (k - 1) * w, r, w * 0.92, color=COHORT_COL[c], label=COHORT_NAME[c])
    ax[1].set_xticks(x, ["train", "val", "test"])
    ax[1].set_ylabel("pCR rate (%)")
    ax[1].set_title("(b) pCR rate by cohort")
    ax[1].set_ylim(0, 40)
    # patient flow: all / labelled / split (stacked)
    cohorts = ["ispy1", "ispy2", "duke"]
    labelled = [int(tot.loc[c, "labelled"]) for c in cohorts]
    unlabelled = [int(tot.loc[c, "n"] - tot.loc[c, "labelled"]) for c in cohorts]
    ax[2].bar(range(3), labelled, 0.6, color=[COHORT_COL[c] for c in cohorts], label="labelled")
    ax[2].bar(range(3), unlabelled, 0.6, bottom=labelled, color="#bdbdbd", hatch="////", edgecolor="white", linewidth=0.0, label="no pCR label")
    for i, (a, b) in enumerate(zip(labelled, unlabelled)):
        ax[2].text(i, a / 2, str(a), ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        if b:
            ax[2].text(i, a + b / 2, str(b), ha="center", va="center", color=INK, fontsize=7.5)
    ax[2].set_xticks(range(3), [COHORT_NAME[c] for c in cohorts])
    ax[2].set_ylabel("patients")
    ax[2].set_title("(c) Patients per cohort")
    ax[2].set_ylim(0, 1200)
    ax[2].legend(loc="upper left", handlelength=1)
    for a in ax:
        a.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_data_cohorts")

    # ---- Fig D2: subtype composition and pCR rate
    mm = m.merge(sp[["pid", "split"]], on="pid")
    mm = mm[mm.pCR.notna()].copy()
    mm["cohort"] = mm["dataset"].map({"spy1": "ispy1", "spy2": "ispy2", "duke": "duke"})
    mm["subtype"] = mm.HR_HER2_STATUS.map({"HRposHER2neg": "HR+/HER2-", "HER2pos": "HER2+", "TripleNeg": "TN"})
    s_tab = mm.groupby(["cohort", "subtype"]).agg(n=("pid", "size"), pcr=("pCR", "mean")).reset_index()
    log("DATA subtype x cohort (labelled):\n" + s_tab.to_string())
    allsub = mm.groupby("subtype").agg(n=("pid", "size"), pcr=("pCR", "mean"))
    log("DATA subtype overall (labelled):\n" + allsub.to_string())
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw={"width_ratios": [1, 1.3, 1]})
    bottom = np.zeros(3)
    for s in ["HR+/HER2-", "HER2+", "TN"]:
        fr = []
        for c in cohorts:
            t = s_tab[s_tab.cohort == c]
            fr.append(100 * t[t.subtype == s].n.sum() / t.n.sum())
        ax[0].bar(range(3), fr, 0.62, bottom=bottom, color=SUB_COL[s], label=s, edgecolor="white", linewidth=1.0)
        for i, (f, b) in enumerate(zip(fr, bottom)):
            ax[0].text(i, b + f / 2, f"{f:.0f}", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
        bottom += np.array(fr)
    ax[0].set_xticks(range(3), [COHORT_NAME[c] for c in cohorts])
    ax[0].set_ylabel("% of labelled patients")
    ax[0].set_title("(a) Subtype mix")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, columnspacing=0.8, handlelength=1, fontsize=6.8)
    w = 0.26
    for k, c in enumerate(cohorts):
        r = [100 * s_tab[(s_tab.cohort == c) & (s_tab.subtype == s)].pcr.iloc[0] for s in ["HR+/HER2-", "HER2+", "TN"]]
        ax[1].bar(np.arange(3) + (k - 1) * w, r, w * 0.92, color=COHORT_COL[c], label=COHORT_NAME[c])
        for xi, ri, s in zip(np.arange(3) + (k - 1) * w, r, ["HR+/HER2-", "HER2+", "TN"]):
            n = int(s_tab[(s_tab.cohort == c) & (s_tab.subtype == s)].n.iloc[0])
            ax[1].text(xi, 1.2, f"n={n}", ha="center", fontsize=5.6, color="white", rotation=90, va="bottom")
    ax[1].set_xticks(range(3), ["HR+/HER2-", "HER2+", "TN"])
    ax[1].set_ylabel("pCR rate (%)")
    ax[1].set_ylim(0, 62)
    ax[1].set_title("(b) pCR rate by subtype and cohort")
    ax[1].legend(ncol=3, loc="upper left", columnspacing=0.8, handlelength=1)
    # age by cohort
    for c in cohorts:
        a = mm[mm.cohort == c].age.dropna()
        ax[2].hist(a, bins=np.arange(20, 82, 4), alpha=0.55, color=COHORT_COL[c], label=COHORT_NAME[c], density=True)
    ax[2].set_xlabel("age (years)")
    ax[2].set_ylabel("density")
    ax[2].set_title("(c) Age")
    ax[2].legend(handlelength=1)
    for a in (ax[0], ax[1]):
        a.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_data_subtype")

    # ---- Fig D3: acquisition heterogeneity
    m["cohort"] = m["dataset"].map({"spy1": "ispy1", "spy2": "ispy2", "duke": "duke"})
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4))
    for c in cohorts:
        d = m[m.cohort == c]
        ax[0].hist(d.xy_spacing.dropna(), bins=np.arange(0.25, 1.5, 0.05), alpha=0.55, color=COHORT_COL[c], label=COHORT_NAME[c])
        ax[1].hist(d.slice_thick.dropna(), bins=np.arange(0.5, 5.0, 0.25), alpha=0.55, color=COHORT_COL[c], label=COHORT_NAME[c])
    ax[0].set_xlabel("in-plane pixel size (mm)")
    ax[0].set_ylabel("patients")
    ax[0].set_title("(a) Pixel size")
    ax[1].set_xlabel("slice thickness (mm)")
    ax[1].set_title("(b) Slice thickness")
    ax[0].legend(handlelength=1)
    nxy = m.groupby(["cohort", "n_xy"]).size().unstack(0).fillna(0)
    nxy = nxy.loc[[128, 256, 312, 320, 384, 448, 512]] if 512 in nxy.index else nxy
    for k, c in enumerate(cohorts):
        v = nxy[c].values.astype(float)
        v[v == 0] = np.nan
        ax[2].bar(np.arange(len(nxy)) + (k - 1) * 0.27, v, 0.25, color=COHORT_COL[c], label=COHORT_NAME[c])
    ax[2].set_yscale("log")
    ax[2].set_xticks(range(len(nxy)), [str(int(i)) for i in nxy.index])
    ax[2].set_xlabel("original in-plane matrix size $n_{xy}$ (px)")
    ax[2].set_title("(c) Matrix size of the original scan")
    log("DATA median pixel size / slice thickness by cohort:\n" + m.groupby("cohort")[["xy_spacing", "slice_thick"]].median().to_string())
    log("DATA n_xy counts:\n" + nxy.to_string())
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_data_acq")

    # ---- Fig D4: tumour size
    m["bbox_mm3"] = ((m.mask_end - m.mask_start) * m.slice_thick) * ((m.eraw - m.sraw) * m.xy_spacing) * ((m.ecol - m.scol) * m.xy_spacing)
    zero = m[m.bbox_mm3 <= 0]
    log("DATA patients with an empty (zero-volume) tumour box: " + str(list(zero.pid)))
    m["log_bbox"] = np.log(m.bbox_mm3.where(m.bbox_mm3 > 0))
    mt = m.merge(sp[["pid", "split", "labeled"]], on="pid")
    tr = mt[(mt.split == "train") & mt.labeled].copy()
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for c in cohorts:
        ax[0].hist(mt[mt.cohort == c].log_bbox.dropna(), bins=np.arange(4, 16.2, 0.4), alpha=0.55, color=COHORT_COL[c], label=COHORT_NAME[c])
    ax[0].set_xlabel("log tumour-box volume (log mm$^3$)")
    ax[0].set_ylabel("patients")
    ax[0].set_title("(a) Tumour-box volume by cohort")
    ax[0].legend(handlelength=1)
    tr["q"] = pd.qcut(tr.log_bbox, 5, labels=False)
    r = tr.groupby("q").agg(pcr=("pCR", "mean"), n=("pid", "size"), v=("bbox_mm3", "median"))
    ax[1].bar(range(5), 100 * r.pcr, 0.6, color=BLUE)
    ax[1].set_xticks(range(5), [f"Q{i + 1}\n{v / 1000:.0f} cm$^3$" for i, v in enumerate(r.v)])
    ax[1].set_ylabel("pCR rate (%)")
    ax[1].set_title("(b) pCR rate by box-volume quintile (train)")
    ax[1].set_ylim(0, 40)
    ax[1].grid(axis="x", visible=False)
    log("DATA pCR rate by bbox-volume quintile (train, labelled):\n" + r.to_string())
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_data_size")


# =============================================================================================== RESULTS
MODELS_MAIN = [
    ("Subtype lookup", STK, "subtype_lookup", MUTED, "--"),
    ("Clinical + volume (LR)", STK, "clinical+volume", ORANGE, "-"),
    ("SimCLR 3D, image only", SSL, "ssl3d|image|combat", AQUA, "-"),
    ("Clinical + volume + SimCLR score", STK, "clinical+volume+s13_ssl3d", BLUE, "-"),
]


def verify_main():
    ref = pd.read_csv(FR / S13 / "stacking/results.csv").set_index("model")
    ref2 = pd.read_csv(FR / S13 / "ssl3d/results.csv")
    for name, pair, colname, *_ in MODELS_MAIN:
        for which in ("oof", "val"):
            a = roc_auc_score(lab(pair, which), col(pair, colname, which))
            if pair is STK:
                rep = ref.loc[colname, "oof_auc" if which == "oof" else "val_auc"]
            else:
                r = ref2[(ref2.set == "ssl3d") & (ref2["mode"] == "image") & (ref2.combat == True)].iloc[0]
                rep = r["oof_auc" if which == "oof" else "val_auc"]
            log(f"VERIFY {name:36s} {which}: recomputed {a:.4f} vs logged {rep:.4f}  diff {a - rep:+.5f}")


def fig_roc_pr():
    fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.55))
    for j, which in enumerate(["oof", "val"]):
        for name, pair, colname, c, ls in MODELS_MAIN:
            y, p = lab(pair, which), col(pair, colname, which)
            fpr, tpr, _ = roc_curve(y, p)
            a = roc_auc_score(y, p)
            ax[j].plot(fpr, tpr, color=c, ls=ls, lw=1.5, label=f"{name} ({a:.3f})")
            pr, rc, _ = precision_recall_curve(y, p)
            ax[2 + j].plot(rc, pr, color=c, ls=ls, lw=1.5)
        ax[j].plot([0, 1], [0, 1], color="#9a9a9a", lw=0.8, ls=":")
        ax[j].set_xlabel("1 - specificity")
        ax[j].set_ylabel("sensitivity" if j == 0 else "")
        n = len(lab(STK, which))
        ax[j].set_title(f"({'ab'[j]}) ROC, {'OOF' if which == 'oof' else 'validation'}\nn = {n:,}", fontsize=8.5)
        prev = lab(STK, which).mean()
        ax[2 + j].axhline(prev, color="#9a9a9a", lw=0.8, ls=":")
        ax[2 + j].set_xlabel("recall (sensitivity)")
        ax[2 + j].set_ylabel("precision" if j == 0 else "")
        ax[2 + j].set_title(f"({'cd'[j]}) PR, {'OOF' if which == 'oof' else 'validation'}\ndotted = prevalence", fontsize=8.5)
        ax[2 + j].set_ylim(0, 1)
        ax[j].set_aspect("equal")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_roc_pr")
    # AUPRC for the log
    for name, pair, colname, *_ in MODELS_MAIN:
        for which in ("oof", "val"):
            log(f"AUPRC {name:36s} {which}: {average_precision_score(lab(pair, which), col(pair, colname, which)):.3f}"
                f" (prevalence {lab(pair, which).mean():.3f})")


def fig_calibration():
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.55), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    models = [("Clinical + volume (LR)", STK, "clinical+volume", ORANGE), ("+ SimCLR score (stack)", STK, "clinical+volume+s13_ssl3d", BLUE)]
    for j, which in enumerate(["oof", "val"]):
        nb = 8 if which == "oof" else 5
        for name, pair, colname, c in models:
            y, p = lab(pair, which), col(pair, colname, which)
            q = pd.qcut(p, nb, labels=False, duplicates="drop")
            d = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
            ax[j].plot(d.p, d.y, "o-", color=c, ms=4, lw=1.2, label=f"{name}: ECE {ece10(y, p):.3f}, Brier {np.mean((p - y) ** 2):.3f}")
            log(f"CAL {name:28s} {which}: ECE {ece10(y, p):.4f} Brier {np.mean((p - y) ** 2):.4f} mean-pred {p.mean():.3f} observed {y.mean():.3f}")
        ax[j].plot([0, 0.7], [0, 0.7], color="#9a9a9a", ls=":", lw=0.9)
        ax[j].set_xlim(0, 0.7)
        ax[j].set_ylim(0, 0.7)
        ax[j].set_xlabel("mean predicted probability")
        ax[j].set_ylabel("observed pCR rate" if j == 0 else "")
        ax[j].set_title(f"({'ab'[j]}) {'Out-of-fold, 8 quantile bins' if which == 'oof' else 'Validation, 5 quantile bins'}")
        ax[j].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=6.2, handlelength=1.2)
        ax[j].set_aspect("equal")
    y, p = lab(STK, "oof"), col(STK, "clinical+volume+s13_ssl3d", "oof")
    ax[2].hist(p[y == 0], bins=np.linspace(0, 0.8, 33), alpha=0.6, color=MUTED, label="no pCR")
    ax[2].hist(p[y == 1], bins=np.linspace(0, 0.8, 33), alpha=0.6, color=BLUE, label="pCR")
    ax[2].set_xlabel("stack score (OOF)")
    ax[2].set_ylabel("patients")
    ax[2].set_title("(c) Score distribution")
    ax[2].legend(handlelength=1)
    fig.tight_layout(w_pad=0.9)
    save(fig, "fig_calibration")


def fig_confusion():
    name, pair, colname = "stack", STK, "clinical+volume+s13_ssl3d"
    yo, po = lab(pair, "oof"), col(pair, colname, "oof")
    yv, pv = lab(pair, "val"), col(pair, colname, "val")
    t_y = youden_threshold(yo, po)
    t_s = spec_threshold(yo, po, 0.90)
    fig, ax = plt.subplots(2, 2, figsize=(5.2, 4.6))
    for i, (tname, thr) in enumerate([("balanced (Youden)", t_y), ("rule-in (spec. >= 90%)", t_s)]):
        for j, (which, y, p) in enumerate([("out-of-fold", yo, po), ("validation", yv, pv)]):
            r = op_point(y, p, thr)
            cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
            a = ax[i, j]
            a.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.25)
            a.grid(False)
            for (u, v), val in np.ndenumerate(cm):
                a.text(v, u, str(val), ha="center", va="center", fontsize=11, color="white" if val > cm.max() * 0.55 else INK, fontweight="bold")
            a.set_xticks([0, 1], ["no pCR", "pCR"])
            a.set_yticks([0, 1], ["no pCR", "pCR"])
            a.set_xlabel("predicted")
            a.set_ylabel("true" if j == 0 else "")
            a.set_title(f"{which}, threshold {thr:.3f}\n({tname})", fontsize=8)
            a.text(0.5, -0.52, f"sens. {r['sens']:.2f}  spec. {r['spec']:.2f}  PPV {r['ppv']:.2f}  NPV {r['npv']:.2f}", transform=a.transAxes, ha="center", fontsize=7, color=MUTED)
            log(f"CONF stack {tname:24s} {which:12s} thr {thr:.3f}: " + str(r))
            for s_ in a.spines.values():
                s_.set_visible(False)
    fig.tight_layout(h_pad=2.2, w_pad=1.2)
    save(fig, "fig_confusion")
    return t_y, t_s


# ---- zoo of all models ---------------------------------------------------------------------------
ZOO = [  # (label, family, (pair, column))
    ("Subtype lookup", "ref", (STK, "subtype_lookup")),
    ("Clinical, 10 variables (LR)", "clin", (STK, "clinical")),
    ("Clinical + volume (LR)", "clin", (STK, "clinical+volume")),
    ("Clinical + size (LR), step 16", "clin", (S16, "clinical + size (LR)")),
    ("Radiomics 2.0 + kinetic, image only", "img", (S11, "radiomics2+kin16|image|raw")),
    ("Radiomics 2.0 + kinetic, ComBat", "img", (S11, "radiomics2|image|combat")),
    ("DINOv2 on all slices, image only", "img", (S11, "vit_all|image|raw")),
    ("Slice transformer (no aux), image only", "img", (S12, "mst_noaux")),
    ("Slice mean (frozen DINOv2), image only", "img", (S12, "mean")),
    ("SimCLR 3D (random weights), image only", "img", (SSL, "random3d|image|raw")),
    ("SimCLR 3D, image only (ComBat)", "img", (SSL, "ssl3d|image|combat")),
    ("Kinetic-map SimCLR probe, image only", "img", (S15, "SSL probe: image only")),
    ("Residual 3D CNN (image part only)", "img", (S14, "image_residual")),
    ("Paper-style ViT, image only", "img", (S16, "paper ViT: image only")),
    ("Fixed ViT, image only", "img", (S16, "fixed ViT: image only")),
    ("DINOv2 all slices + subtype", "fus", (S11, "vit_all|+subtype|raw")),
    ("SimCLR 3D + subtype (ComBat)", "fus", (SSL, "ssl3d|+subtype|combat")),
    ("Clinical + volume + SimCLR score", "fus", (STK, "clinical+volume+s13_ssl3d")),
    ("Clinical offset + residual 3D CNN", "fus", (S14, "offset+image")),
    ("Kinetic-map SimCLR probe + clinical", "fus", (S15, "SSL probe: clinical + image")),
    ("Clinical + size + fixed ViT (LR)", "fus", (S16, "clinical + size + fixed ViT (LR)")),
]
FAM_COL = {"ref": MUTED, "clin": ORANGE, "img": AQUA, "fus": BLUE}
FAM_NAME = {"ref": "reference", "clin": "clinical only", "img": "image only", "fus": "image + clinical"}


def zoo_table():
    rows = []
    for label, fam, (pair, c) in ZOO:
        yo, po = lab(pair, "oof"), col(pair, c, "oof")
        yv, pv = lab(pair, "val"), col(pair, c, "val")
        a, lo, hi = auc_ci(yo, po)
        b, lo2, hi2 = auc_ci(yv, pv)
        rows.append(dict(label=label, fam=fam, oof=a, oof_lo=lo, oof_hi=hi, val=b, val_lo=lo2, val_hi=hi2))
    z = pd.DataFrame(rows)
    z.to_csv(OUT / "model_zoo_recomputed.csv", index=False)
    log("ZOO recomputed from saved predictions:\n" + z.round(3).to_string())
    return z


def fig_zoo(z):
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 5.1), sharey=True)
    y = np.arange(len(z))[::-1]
    ref = z.iloc[0]
    for j, (k, title) in enumerate([("oof", "(a) Out-of-fold (n = 1,098)"), ("val", "(b) Validation (n = 177)")]):
        for i, r in z.iterrows():
            c = FAM_COL[r.fam]
            ax[j].plot([r[f"{k}_lo"], r[f"{k}_hi"]], [y[i], y[i]], color=c, lw=1.6, solid_capstyle="butt")
            ax[j].plot(r[k], y[i], "o", color=c, ms=4.8, mec="white", mew=0.8)
        ax[j].axvline(ref[k], color=MUTED, ls="--", lw=0.8)
        ax[j].axvline(0.5, color="#9a9a9a", ls=":", lw=0.8)
        ax[j].set_title(title)
        ax[j].set_xlabel("AUC (95% bootstrap CI)")
        ax[j].set_xlim(0.40, 0.80)
        ax[j].grid(axis="y", visible=False)
    ax[0].set_yticks(y, z.label)
    handles = [plt.Line2D([], [], color=FAM_COL[f], marker="o", lw=1.6, ms=4.5, label=FAM_NAME[f]) for f in ["ref", "clin", "img", "fus"]]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), columnspacing=1.5)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.03, 1, 1))
    save(fig, "fig_model_zoo")


def fig_image_only_ceiling(z):
    img = z[z.fam == "img"].sort_values("oof")
    clin = z[z.fam == "clin"]
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    y = np.arange(len(img))
    for i, (_, r) in enumerate(img.iterrows()):
        ax.plot([r.oof_lo, r.oof_hi], [i, i], color=AQUA, lw=1.5)
        ax.plot(r.oof, i, "o", color=AQUA, ms=5, mec="white")
    ax.set_yticks(y, img.label)
    ax.axvspan(img.oof.min(), img.oof.max(), color=AQUA, alpha=0.08, lw=0)
    ref = z.iloc[0]
    ax.axvline(ref.oof, color=MUTED, ls="--", lw=0.9)
    ax.text(ref.oof, -0.45, " subtype\n lookup", color=MUTED, fontsize=7, va="bottom")
    cv = z[z.label == "Clinical + volume (LR)"].iloc[0]
    ax.axvline(cv.oof, color=ORANGE, ls="--", lw=0.9)
    ax.text(cv.oof, -0.45, " clinical\n + volume", color=ORANGE, fontsize=7, va="bottom")
    ax.axvline(0.5, color="#9a9a9a", ls=":", lw=0.8)
    ax.set_xlim(0.45, 0.78)
    ax.set_xlabel("out-of-fold AUC, 1,098 training patients (95% bootstrap CI)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_image_only_ceiling")


def fig_subgroups():
    ref = pd.read_csv(FR / S13 / "stacking/results.csv").set_index("model")
    sl = pd.read_csv(FR / S13 / "ssl3d/results.csv")
    rows = [("Subtype lookup", ref.loc["subtype_lookup"]), ("Clinical + volume", ref.loc["clinical+volume"]),
            ("Clin. + vol. + SimCLR", ref.loc["clinical+volume+s13_ssl3d"]),
            ("SimCLR image only", sl[(sl.set == "ssl3d") & (sl["mode"] == "image") & (sl.combat == True)].iloc[0])]
    groups = [("HR+/\nHER2-", "oof_hrpos_her2neg", "val_hrpos_her2neg"), ("HER2+", "oof_her2pos", "val_her2pos"), ("TN", "oof_tn", "val_tn"),
              ("I-SPY1", "oof_ispy1", "val_ispy1"), ("I-SPY2", "oof_ispy2", "val_ispy2"), ("Duke", "oof_duke", "val_duke")]
    cols = [MUTED, ORANGE, BLUE, AQUA]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
    for j, which in enumerate(["oof", "val"]):
        for k, (name, r) in enumerate(rows):
            v = [r[g[1 + j]] for g in groups]
            ax[j].bar(np.arange(6) + (k - 1.5) * 0.2, v, 0.19, color=cols[k], label=name)
        ax[j].axhline(0.5, color="#9a9a9a", ls=":", lw=0.9)
        ax[j].set_xticks(range(6), [g[0] for g in groups], fontsize=7.5)
        ax[j].set_ylim(0.3, 0.85)
        ax[j].set_title(f"({'ab'[j]}) {'Out-of-fold' if which == 'oof' else 'Validation'}: AUC within subtype / cohort")
        ax[j].grid(axis="x", visible=False)
    ax[0].set_ylabel("AUC (0.5 = chance)")
    ax[0].legend(ncol=2, loc="upper left", fontsize=6.6, handlelength=1)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_subgroups")


def fig_paired_forest():
    paths = {"11": "step11/results/vaib/step11/scores/comparisons.csv", "12": "step12/results/vaib/step12/mst/comparisons.csv",
             "13a": S13 + "ssl3d/comparisons.csv", "13b": S13 + "stacking/comparisons.csv", "14": "step14/results/vaib/step14/resid3d/comparisons.csv",
             "15": "step15/results/vaib/step15/comparisons.csv", "16": "step16/results/vaib/step16/comparisons.csv"}
    allc = []
    for k, p in paths.items():
        d = pd.read_csv(FR / p)
        d["step"] = k
        allc.append(d)
    allc = pd.concat(allc, ignore_index=True)
    pick = [
        ("11", "step-9 norm -> N4 + Nyul (image)", "N4 + Nyul instead of step-9 normalisation (image)"),
        ("11", "tumour -> + rings (image)", "+ peritumoral rings (image)"),
        ("11", "+ rings -> + habitats (image)", "+ habitats (image)"),
        ("11", "ViT 8 mid slices (step 10) -> all slices (+subtype)", "ViT: all slices vs 8 mid slices (+subtype)"),
        ("11", "radiomics2: no ComBat -> ComBat (image)", "ComBat on radiomics 2.0 (image)"),
        ("11", "radiomics2+kin16 -> + ViT (+subtype)", "radiomics + ViT vs radiomics (+subtype)"),
        ("12", "mean -> MST", "slice mean -> transformer"),
        ("12", "MST without -> with HR/HER2 heads", "auxiliary HR/HER2 heads"),
        ("13a", "random weights -> SimCLR (image)", "SimCLR vs random weights (image)"),
        ("13b", "subtype lookup -> clinical", "lookup -> clinical (10 variables)"),
        ("13b", "clinical -> + volume", "clinical -> + tumour volume"),
        ("13b", "clinical+volume -> clinical+volume+s13_ssl3d", "clinical + volume -> + SimCLR score"),
        ("13b", "all_images -> per_subtype", "stack: per-subtype models"),
        ("14", "clinical offset -> offset + image", "clinical offset -> + residual 3D CNN"),
        ("15", "clinical -> clinical + SimCLR image (probe)", "clinical -> + kinetic-map SimCLR probe"),
        ("16", "clinical (LR) -> clinical + size (LR)", "clinical -> + tumour size (LR)"),
        ("16", "clinical + size -> + fixed ViT (LR)", "clinical + size -> + fixed ViT (LR)"),
        ("16", "clinical + size -> + paper ViT (RF, the paper's pipeline)", "clinical + size -> + paper ViT (RF)"),
    ]
    rows = []
    for st, key, lbl in pick:
        r = allc[(allc.step == st) & (allc.comparison == key)]
        if r.empty:
            log(f"FOREST missing: {st} {key}")
            continue
        r = r.iloc[0]
        rows.append((f"{lbl}  [step {st}]", r.oof_diff, r.oof_ci_lo, r.oof_ci_hi, r.oof_p))
    d = pd.DataFrame(rows, columns=["label", "diff", "lo", "hi", "p"])
    d.to_csv(OUT / "paired_comparisons_selected.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    y = np.arange(len(d))[::-1]
    for i, r in d.iterrows():
        sig = r.p < 0.05
        c = BLUE if sig else MUTED
        ax.plot([r.lo, r.hi], [y[i], y[i]], color=c, lw=1.6)
        ax.plot(r["diff"], y[i], "o", color=c if sig else "white", mec=c, ms=5, mew=1.2)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, d.label, fontsize=7.0)
    ax.set_xlabel("paired difference in OOF AUC (b - a), 95% CI")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.11, 0.11)
    handles = [plt.Line2D([], [], color=BLUE, marker="o", lw=1.6, ms=5, label="p < 0.05 (uncorrected)"),
               plt.Line2D([], [], color=MUTED, marker="o", mfc="white", lw=1.6, ms=5, label="p >= 0.05")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2)
    fig.tight_layout()
    save(fig, "fig_paired_forest")


def fig_combat():
    a = pd.read_csv(FR / "step9/results/vaib/step9/features_cohort/harmonisation_check.csv")
    b = pd.read_csv(FR / "step10/results/vaib/step10/deep_combat/harmonisation_check.csv")
    rows = [("Hand-crafted\n(3D + temporal),\nvolume reference", a.iloc[0]), ("Hand-crafted\n(all sets),\nper-slice reference", a.iloc[3])]
    for lbl, key in [("DINOv2 features,\njoint-wide norm.", "deep:dinov2_b|joint_wide|tumor|gap"), ("MAE features,\njoint-wide norm.", "deep:mae|joint_wide|tumor|gap")]:
        rows.append((lbl, b[b.set == key].iloc[0]))
    fig, ax = plt.subplots(figsize=(5.8, 2.7))
    x = np.arange(len(rows))
    ax.bar(x - 0.19, [r[1].before_combat for r in rows], 0.36, color=ORANGE, label="before ComBat")
    ax.bar(x + 0.19, [r[1].after_combat for r in rows], 0.36, color=BLUE, label="after ComBat")
    for i, r in enumerate(rows):
        ax.text(i - 0.19, r[1].before_combat + 0.012, f"{r[1].before_combat:.2f}", ha="center", fontsize=7)
        ax.text(i + 0.19, r[1].after_combat + 0.012, f"{r[1].after_combat:.2f}", ha="center", fontsize=7)
    ax.axhline(0.5, color="#9a9a9a", ls=":", lw=0.9)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=7)
    ax.set_ylim(0.3, 1.08)
    ax.set_ylabel("AUC of recognising the cohort\n(macro one-vs-rest)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)   # above the bars, so it cannot cover a value label
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_combat_check")


def fig_curves():
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.5))
    runs = [("B3 ViT, cache v1", ROOT / "results/B/b3_vit_s0_1009-1616_a10edc6/log.csv", ORANGE, "-"),
            ("B3 ViT, cache v2", ROOT / "results/A/b3_vit_s0_1019-0302_2b57e15/log.csv", BLUE, "-")]
    for name, p, c, ls in runs:
        d = pd.read_csv(p)
        ax[0].plot(d.epoch, d.train_loss, color=c, ls=ls, lw=1.4, label=name)
        ax[1].plot(d.epoch, d.val_auc, color=c, ls=ls, lw=1.4, label=name)
    for name, p, c, ls in [("F1 concat fusion (v1)", ROOT / "results/C/f1_concat_s0_1009-1624_a10edc6/log.csv", AQUA, "-"),
                           ("F2 attention fusion (v1)", ROOT / "results/A/f2_attn_s0_1009-1605_a10edc6/log.csv", VIOLET, "-")]:
        d = pd.read_csv(p)
        ax[1].plot(d.epoch, d.val_auc, color=c, ls=ls, lw=1.4, label=name)
    ax[0].set_title("(a) Training loss, image-only ViT")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("loss (0.5 BCE + 0.5 focal)")
    ax[0].legend(handlelength=1.4, loc="lower left")
    ax[1].axhline(0.5, color="#9a9a9a", ls=":", lw=0.8)
    ax[1].set_title("(b) Validation AUC per epoch")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("validation AUC")
    ax[1].legend(fontsize=6.2, handlelength=1.4, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    # step 7 fusion seeds + the best image-only candidate (train loss vs val)
    base = FR / "step7/results/vaib/step7"
    for s, ls_ in zip(range(3), ["-", "--", ":"]):
        d = pd.read_csv(base / f"step7_fusion_s{s}/log.csv")
        ax[2].plot(d.epoch, d.val_auc, color=VIOLET, ls=ls_, lw=1.4, label=f"fusion, seed {s}")
    d = pd.read_csv(base / "step7_cand_dinov2_b_sub_tumour_crop_probe_1_s0/log.csv")
    ax[2].plot(d.epoch, d.val_auc, color=MUTED, lw=1.3, ls="--", label="ViT-only (best probe setting)")
    ax[2].axhline(0.5, color="#9a9a9a", ls=":", lw=0.8)
    ax[2].set_title("(c) Step 7: fusion vs image-only")
    ax[2].set_xlabel("epoch")
    ax[2].set_ylabel("validation AUC")
    ax[2].legend(fontsize=6.2, handlelength=1.4, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_curves_vit")

    fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.4))
    ss = [("step 13 (150 epochs)", FR / S13 / "ssl3d/ssl_loss.csv", BLUE), ("step 14 (100 epochs)", FR / "step14/results/vaib/step14/resid3d/ssl_loss.csv", ORANGE),
          ("step 15 (300 epochs)", FR / "step15/results/vaib/step15/ssl_loss.csv", AQUA)]
    for name, p, c in ss:
        d = pd.read_csv(p)
        ax[0].plot(d.epoch, d.loss, color=c, lw=1.4, label=name)
        log(f"SSL {name}: first loss {d.loss.iloc[0]:.4f}, last {d.loss.iloc[-1]:.4f}, epochs {len(d)}, minutes {d.minutes.iloc[-1]:.1f}")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("SimCLR epoch")
    ax[0].set_ylabel("NT-Xent loss (log scale)")
    ax[0].set_title("(a) Self-supervised pretraining")
    ax[0].legend(handlelength=1.4)
    # step 16 ViT inner-validation AUC by epoch
    v = pd.read_csv(FR / "step16/results/vaib/step16/vit_epochs.csv")
    for var, c, nm in [("paper", ORANGE, "paper-style input"), ("fixed", BLUE, "fixed input")]:
        t = v[v.variant == var].groupby("epoch").agg(a=("inner_auc", "mean"), l=("loss", "mean"), n=("fold", "size"))
        t = t[t.n >= 3]
        ax[1].plot(t.index, t.a, color=c, lw=1.4, label=nm)
        ax[2].plot(t.index, t.l, color=c, lw=1.4, label=nm)
    ax[1].set_title("(b) Step 16 ViT: inner-split AUC")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("AUC (mean over folds)")
    ax[1].legend(handlelength=1.4, loc="lower center")
    ax[2].set_title("(c) Step 16 ViT: training loss")
    ax[2].set_xlabel("epoch")
    ax[2].set_ylabel("loss (mean over folds)")
    ax[2].legend(handlelength=1.4, loc="lower left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_curves_ssl_vit16")


def fig_probe():
    d = pd.read_csv(ROOT / "results/vaib/step04_frozen_probe/probe_results.csv")
    d = d[d.backbone.isin(["dinov2_b", "mae"])]
    g = d.groupby(["norm", "backbone"]).cv_auc.max().unstack()
    g = g.sort_values("dinov2_b")
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    y = np.arange(len(g))
    ax.barh(y + 0.19, g.dinov2_b, 0.36, color=BLUE, label="DINOv2 ViT-B/14")
    ax.barh(y - 0.19, g.mae, 0.36, color=ORANGE, label="MAE ViT-B/16")
    ax.axvline(0.552, color=MUTED, ls="--", lw=0.9)
    ax.text(0.553, len(g) - 0.45, " cohort-only\n floor 0.552", fontsize=6.8, color=MUTED, va="top")
    ax.set_yticks(y, g.index)
    ax.set_xlim(0.5, 0.63)
    ax.set_xlabel("best 5-fold CV AUC on 1,098 training patients (over crop and pooling)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_probe_norms")
    log("PROBE top setting:\n" + pd.read_csv(ROOT / "results/vaib/step04_frozen_probe/probe_results.csv").head(3)[["backbone", "norm", "crop", "pool", "cv_auc", "val_auc"]].to_string())


def fig_progress():
    """Best validation AUC and best OOF AUC reached by each stage (values from the saved prediction files)."""
    stages = [
        ("Clinical lookup\n(subtype)", STK, "subtype_lookup"),
        ("Clinical LR\n(10 vars.)", STK, "clinical"),
        ("+ volume", STK, "clinical+volume"),
        ("+ SimCLR\nscore", STK, "clinical+volume+s13_ssl3d"),
    ]
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    for k, (lbl, pair, c) in enumerate(stages):
        a = roc_auc_score(lab(pair, "oof"), col(pair, c, "oof"))
        b = roc_auc_score(lab(pair, "val"), col(pair, c, "val"))
        ax.bar(k - 0.19, a, 0.36, color=BLUE, label="out-of-fold" if k == 0 else None)
        ax.bar(k + 0.19, b, 0.36, color=ORANGE, label="validation" if k == 0 else None)
        ax.text(k - 0.19, a + 0.006, f"{a:.3f}", ha="center", fontsize=6.8)
        ax.text(k + 0.19, b + 0.006, f"{b:.3f}", ha="center", fontsize=6.8)
    ax.set_xticks(range(len(stages)), [s[0] for s in stages], fontsize=7)
    ax.set_ylim(0.5, 0.75)
    ax.set_ylabel("AUC")
    ax.legend(ncol=2, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_ladder")


# =============================================================================================== steps 17 / 18 (parsed printed tables)
def table_after(text, header_regex, nlines=None, stop_blank=True):
    """Return the whitespace-aligned table printed after the first line matching header_regex."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if re.search(header_regex, ln):
            j = i + 1
            block = []
            while j < len(lines) and lines[j].strip() != "":
                block.append(lines[j])
                j += 1
            return block
    raise KeyError(header_regex)


def read_block(block):
    return pd.read_fwf(io.StringIO("\n".join(block)), infer_nrows=200)


def fig_step17():
    t = (EXT / "step17_notebook_stdout.txt").read_text(encoding="utf-8")
    g = read_block(table_after(t, r"=== Per group: AUC, calibration"))
    g = g[(g.set == "oof")]
    # fairness figure: AUC with 95% CI by group (OOF)
    order = [("cohort", "duke", "Duke"), ("cohort", "ispy1", "I-SPY1"), ("cohort", "ispy2", "I-SPY2"), ("subtype", "HR+/HER2-", "HR+/HER2-"),
             ("subtype", "HER2+", "HER2+"), ("subtype", "TN", "TN"), ("age", "<50", "age < 50"), ("age", ">=50", "age >= 50"),
             ("menopause", "pre", "pre-menopausal"), ("menopause", "post", "post-menopausal"), ("menopause", "unknown", "menopause unknown"),
             ("race", "white", "race: white"), ("race", "black", "race: black"), ("race", "other/unknown", "race: other/unknown")]
    rows = []
    for grp, val, nm in order:
        r = g[(g.grouping == grp) & (g.group == val)].iloc[0]
        rows.append((nm, grp, r.n, r.auc, r.auc_ci_lo, r.auc_ci_hi, r.tpr, r.fpr, r.observed_rate, r.mean_predicted, r.cal_slope))
    d = pd.DataFrame(rows, columns=["name", "grp", "n", "auc", "lo", "hi", "tpr", "fpr", "obs", "pred", "slope"])
    d.to_csv(OUT / "step17_group_metrics_oof.csv", index=False)
    colmap = {"cohort": AQUA, "subtype": BLUE, "age": ORANGE, "menopause": VIOLET, "race": YELLOW}
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 3.6), sharey=True, gridspec_kw={"width_ratios": [1.2, 1, 1]})
    y = np.arange(len(d))[::-1]
    for i, r in d.iterrows():
        c = colmap[r.grp]
        ax[0].plot([r.lo, r.hi], [y[i], y[i]], color=c, lw=1.6)
        ax[0].plot(r.auc, y[i], "o", color=c, ms=4.8, mec="white")
        ax[1].barh(y[i] + 0.18, 100 * r.obs, 0.32, color="#9a9a9a")
        ax[1].barh(y[i] - 0.18, 100 * r.pred, 0.32, color=c)
        ax[2].barh(y[i] + 0.18, 100 * r.tpr, 0.32, color=c)
        ax[2].barh(y[i] - 0.18, 100 * r.fpr, 0.32, color="#9a9a9a")
    ax[0].axvline(0.5, color="#9a9a9a", ls=":", lw=0.8)
    ax[0].set_yticks(y, d.name)
    ax[0].set_xlim(0.45, 0.95)
    ax[0].set_xlabel("AUC (95% CI)")
    ax[0].set_title("(a) AUC, 95% CI")
    ax[1].set_xlabel("pCR rate (%)")
    ax[1].set_title("(b) Observed vs predicted")     # colours are explained in the caption; shorter titles stop (b) and (c) overlapping
    ax[2].set_xlabel("rate at Youden threshold (%)")
    ax[2].set_title("(c) TPR vs FPR")
    for a in ax:
        a.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_fairness_groups")
    # grouped importance
    gi = read_block(table_after(t, r"=== What each kind of input is worth"))
    gi.to_csv(OUT / "step17_grouped_importance.csv", index=False)
    return d


def fig_step18():
    t = (EXT / "step18_notebook_stdout.txt").read_text(encoding="utf-8")
    # robustness: parse only the oof rows via regex (text contains spaces)
    rows = []
    for ln in t.splitlines():
        m = re.match(r"^oof\s+(input noise|score noise|missing data|receptor error|combined)\s+(.+?)\s+(\d\.\d{3})\s+(\d\.\d{3})\s+(-?\d\.\d{3})\s+(-?\d\.\d{3})\s+(-?\d\.\d{3})\s+(\d\.\d{3})\s+(\d\.\d{3})\s+(\d\.\d{3})\s*$", ln)
        if m:
            rows.append((m.group(1), m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5)), float(m.group(6)), float(m.group(7)), float(m.group(8)), float(m.group(9))))
    r = pd.DataFrame(rows, columns=["family", "perturbation", "clean", "pert", "change", "lo", "hi", "p", "flips_pct"])
    r = r.drop_duplicates("perturbation")
    r.to_csv(OUT / "step18_robustness_oof.csv", index=False)
    log(f"STEP18 parsed {len(r)} OOF perturbation rows")
    r = r.sort_values("change")
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.5), gridspec_kw={"width_ratios": [1.4, 1]})
    y = np.arange(len(r))
    cm = {"input noise": BLUE, "score noise": AQUA, "missing data": YELLOW, "receptor error": ORANGE, "combined": VIOLET}
    for i, (_, q) in enumerate(r.iterrows()):
        ax[0].plot([q.lo, q.hi], [i, i], color=cm[q.family], lw=1.5)
        ax[0].plot(q.change, i, "o", color=cm[q.family], ms=4.5, mec="white")
    ax[0].axvline(0, color=INK, lw=0.8)
    lbl = [re.sub(r"realistic mix: ", "combined: ", s) for s in r.perturbation]
    ax[0].set_yticks(y, lbl, fontsize=6.6)
    ax[0].set_xlabel("change in out-of-fold AUC (paired 95% CI)")
    ax[0].set_title("(a) AUC change under perturbation")
    ax[0].grid(axis="y", visible=False)
    ax[1].barh(y, 100 * r.flips_pct, 0.6, color=[cm[f] for f in r.family])
    ax[1].set_yticks(y, [""] * len(y))
    ax[1].set_xlabel("patients whose call flips (%)")
    ax[1].set_title("(b) Flipped calls")
    ax[1].grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], color=c, marker="o", lw=1.5, ms=4.5, label=k) for k, c in cm.items()]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04), fontsize=7)
    fig.tight_layout(w_pad=0.5, rect=(0, 0.04, 1, 1))
    save(fig, "fig_robustness")

    # thresholds / net benefit (OOF)
    th = read_block(table_after(t, r"=== Operating characteristics across thresholds"))
    th.to_csv(OUT / "step18_thresholds.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.5))
    for which, ls, a_ in [("oof", "-", 1.0), ("val", "--", 0.9)]:
        d = th[th.set == which]
        ax[0].plot(d.threshold, d.sensitivity, color=BLUE, ls=ls, lw=1.4, label=f"sensitivity ({which})")
        ax[0].plot(d.threshold, d.specificity, color=ORANGE, ls=ls, lw=1.4, label=f"specificity ({which})")
        ax[2].plot(d.threshold, d.net_benefit, color=BLUE, ls=ls, lw=1.4, label=f"model ({which})")
        ax[2].plot(d.threshold, d.net_benefit_treat_all, color=MUTED, ls=ls, lw=1.0, label=f"flag everybody ({which})")
        ax[1].plot(d.threshold, d.PPV, color=AQUA, ls=ls, lw=1.4, label=f"PPV ({which})")
        ax[1].plot(d.threshold, d.NPV, color=VIOLET, ls=ls, lw=1.4, label=f"NPV ({which})")
    ax[0].set_title("(a) Sensitivity / specificity")
    ax[1].set_title("(b) Predictive values")
    ax[2].set_title("(c) Net benefit")
    ax[2].axhline(0, color=INK, lw=0.6)
    ax[2].set_ylim(-0.1, 0.25)
    ax[1].set_ylim(0.2, 1.0)
    for a in ax:
        a.set_xlabel("probability threshold")
        a.legend(fontsize=5.8, handlelength=1.4, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    fig.tight_layout(w_pad=0.9)
    save(fig, "fig_thresholds")

    # zones and learning curve
    z = read_block(table_after(t, r"=== Three-zone policy"))
    z = z[(z.scope == "all")]
    z.to_csv(OUT / "step18_zones.csv", index=False)
    lc = read_block(table_after(t, r"=== Does more training data help"))
    ul = read_block(table_after(t, r"=== Does uncertainty flag errors"))
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.5))
    zn = ["unlikely pCR (low risk)", "uncertain: defer", "likely pCR (high)"]
    zlbl = ["unlikely\npCR", "uncertain\n(defer)", "likely\npCR"]
    for k, (which, c) in enumerate([("oof", BLUE), ("val", ORANGE)]):
        d = z[z.set == which].set_index("zone").loc[zn]
        ax[0].bar(np.arange(3) + (k - 0.5) * 0.36, 100 * d.observed_pCR_rate, 0.34, color=c, label=("out-of-fold" if which == "oof" else "validation"))
        ax[0].errorbar(np.arange(3) + (k - 0.5) * 0.36, 100 * d.observed_pCR_rate, yerr=[100 * (d.observed_pCR_rate - d.ci_lo), 100 * (d.ci_hi - d.observed_pCR_rate)], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        for i, (n, s) in enumerate(zip(d.n, d.share_of_patients)):
            ax[0].text(i + (k - 0.5) * 0.36, 2, f"{int(n)}", ha="center", fontsize=6, color="white")
    ax[0].set_xticks(range(3), zlbl)
    ax[0].set_ylabel("observed pCR rate (%)")
    ax[0].set_title("(a) Three zones (Wilson 95% CI)")
    ax[0].legend(loc="upper left", handlelength=1)
    ax[0].grid(axis="x", visible=False)
    ax[1].errorbar(lc.training_fraction * 100, lc.auc_mean, yerr=lc.auc_sd_over_subsamples.fillna(0), color=BLUE, marker="o", ms=4, lw=1.3, capsize=2)
    ax[1].set_xlabel("share of the training data used (%)")
    ax[1].set_ylabel("out-of-fold AUC")
    ax[1].set_title("(b) Learning curve")
    ax[1].set_ylim(0.65, 0.75)
    uo = ul[ul.set == "oof"].iloc[:5]
    ax[2].bar(range(5), 100 * uo.error_rate.astype(float), 0.6, color=BLUE)
    ax[2].set_xticks(range(5), ["lowest", "2", "3", "4", "highest"])
    ax[2].set_xlabel("model-uncertainty quintile")
    ax[2].set_ylabel("error rate (%)")
    ax[2].set_title("(c) Does uncertainty flag errors?")
    ax[2].grid(axis="x", visible=False)
    fig.tight_layout(w_pad=0.9)
    save(fig, "fig_policy_uncertainty")


def main():
    data_figures()
    verify_main()
    fig_roc_pr()
    fig_calibration()
    ty, ts = fig_confusion()
    log(f"CONF thresholds from OOF: Youden {ty:.4f}, spec>=90% {ts:.4f}")
    z = zoo_table()
    fig_zoo(z)
    fig_image_only_ceiling(z)
    fig_subgroups()
    fig_paired_forest()
    fig_combat()
    fig_curves()
    fig_probe()
    fig_progress()
    fig_step17()
    fig_step18()
    # independent paired bootstrap of the headline comparison (cf. step 13 comparisons.csv: +0.016, CI 0.003-0.029, p 0.028)
    est, lo, hi, p = paired_diff(lab(STK, "oof"), col(STK, "clinical+volume", "oof"), col(STK, "clinical+volume+s13_ssl3d", "oof"))
    log(f"VERIFY paired OOF diff stack - clinical+volume: {est:+.4f} CI [{lo:+.4f}, {hi:+.4f}] p {p:.3f}  (logged: +0.016 [0.003, 0.029] p 0.028)")
    est, lo, hi, p = paired_diff(lab(S15, "val"), col(S15, "clinical (LR)", "val"), col(S15, "SSL probe: clinical + image", "val"))
    log(f"VERIFY paired VAL diff step15 SSL probe clin+img - clinical: {est:+.4f} CI [{lo:+.4f}, {hi:+.4f}] p {p:.3f}  (logged: +0.046 p 0.160)")
    (OUT / "verification_log.txt").write_text("\n".join(LOG), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
