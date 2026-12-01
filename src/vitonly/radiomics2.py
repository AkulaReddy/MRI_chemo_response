"""Radiomics 2.0 (step 11): the step-9 tumour features with a better intensity normalisation, plus the regions
around and inside the tumour that step 9 ignored.

    python -m src.vitonly.radiomics2 --out runs/r2 [--jobs 4] [--limit 40] [--no-n4]

What changes against step 9, and why
1. Intensity normalisation = N4 bias-field correction + Nyul piecewise-linear histogram standardisation.
   Step 9 divided every intensity by one number per patient (the mean pre-contrast foreground), which leaves the
   coil's smooth brightness gradient (bias field) inside the image and does not align the intensity histograms of
   different scanners. N4 + piecewise-linear histogram normalisation is the combination that made breast-MRI
   radiomics most robust to the scanner in a pCR study (arXiv 2406.01736 / Eur J Radiol 2025).
     N4    one bias field per patient, estimated on the pre-contrast slab (foreground voxels, SimpleITK, in-plane
           shrink 4) and divided out of all three phases. The same field for every phase keeps the contrast
           uptake; PE and SER are ratios of phases, so N4 does not change them at all.
     Nyul  landmarks = the 1, 10, 20, ..., 90, 99th percentiles of the corrected pre-contrast foreground; the
           standard scale = their mean over the TRAINING patients (rescaled to 0-100); every patient is mapped
           piecewise-linearly onto it. One mapping per patient, learned from the pre-contrast image and applied to
           all three phases, so the enhancement is kept (normalising each phase on its own erases it: step 10's
           per_phase / slice_phase rows).
2. A cleaner tumour mask, the same rule for every cohort (roi.py): PE >= 0.7 in the box, largest components,
   holes filled. On I-SPY its Dice with the shipped mask is written to qc.csv.
3. Peritumoral rings 0-3, 3-6, 6-9, 9-12 mm around the tumour (in-plane, per slice: the caches keep only 2 slices
   above and below the tumour). Braman et al. 2017 (pre-treatment DCE-MRI, pCR): intra + peritumoral features
   reached AUC 0.74 on an independent test set, and non-pCR showed more peritumoral heterogeneity in HR+/HER2-.
4. Habitats: the tumour voxels split into kinetic sub-regions (BI-RADS curve type persistent / plateau / washout x
   enhancement moderate / strong, plus non-enhancing filled holes), their volume fractions, entropy, rim-vs-core
   location and fragmentation. Habitat (sub-region) imaging of DCE-MRI separated pCR from non-pCR with external
   validation in a two-centre study. Fixed, published thresholds: nothing is fitted, so nothing can leak.

Feature blocks (column prefixes):
    kin_   the 16 step-9 kinetic numbers (unchanged, the step-9 best family)
    t9_    3D tumour features with the STEP-9 normalisation (r = mean pre-contrast foreground), cleaned ROI
    tn_    the same 3D tumour features with N4 + Nyul       -> t9_ vs tn_ isolates the normalisation
    peri_  peritumoral rings
    hab_   habitats
    vol_   tumour size from the cleaned ROI (also used for stacking in step 13)
    qc_    quality columns, never used as features
Outputs in --out: features.csv, qc.csv, nyul_scale.json, extraction_errors.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

import src

src.hide_broken_torchaudio()
from src.data.metadata import patient_table  # noqa: E402

from . import radiomics  # noqa: E402
from .kinetics import FEATURES as KIN_FEATURES, kinetic_features  # noqa: E402
from .rcv import SUBTYPE_OF  # noqa: E402
from .roi import dice_vs_mask, pe_map, tumour_roi, volume_features  # noqa: E402
from .slabs import cache_label, find_caches, load_slab, raw  # noqa: E402

LANDMARKS = (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99)
RINGS_MM = ((0, 3), (3, 6), (6, 9), (9, 12))
RING_FO_MAPS = ("pe", "early", "washin")
RIM_MM = 3.0
STRONG_PE = 1.5
HABITATS = [f"{lvl}_{cur}" for lvl in ("moderate", "strong") for cur in ("persistent", "plateau", "washout")]
FIELD_STRIDE = 4
T0 = time.time()


def log(msg):
    print(f"[radiomics2 {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


# ------------------------------------------------------------------------------------------- normalisation
def foreground(pre: np.ndarray) -> np.ndarray:
    """Same rule as slabs._fg_stats: pre-contrast > 10% of its 99.5th percentile (excludes air / padding)."""
    return pre > 0.1 * np.percentile(pre, 99.5)


def n4_log_field(pre: np.ndarray, sxy: float, sz: float, shrink: int = 4, iters=(50, 40, 30)):
    """log bias field (S, H, W) float32 of the pre-contrast slab, or None (no SimpleITK / too few slices / fail).
    3 fitting levels on a 4x in-plane shrunk image: about 3 s for a 40-slice slab on one core."""
    try:
        import SimpleITK as sitk
    except ImportError:
        return None
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)     # patients run in parallel processes instead
    if pre.shape[0] < 4:
        return None
    fg = foreground(pre)
    if fg.sum() < 500:
        return None
    img = sitk.GetImageFromArray(np.maximum(pre, 1e-3 * np.percentile(pre, 99.5) + 1e-6).astype(np.float32))
    img.SetSpacing((float(sxy), float(sxy), float(sz)))
    mask = sitk.GetImageFromArray(fg.astype(np.uint8))
    mask.CopyInformation(img)
    small = sitk.Shrink(img, [shrink, shrink, 1])
    small_mask = sitk.Shrink(mask, [shrink, shrink, 1])
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([int(i) for i in iters])
    n4.Execute(small, small_mask)
    field = sitk.GetArrayFromImage(n4.GetLogBiasFieldAsImage(img)).astype(np.float32)
    return field if np.isfinite(field).all() else None


def upsample_field(small: np.ndarray, shape) -> np.ndarray:
    f = ndimage.zoom(small.astype(np.float32), (1, shape[1] / small.shape[1], shape[2] / small.shape[2]), order=1)
    out = np.zeros(shape, np.float32)
    s = tuple(slice(0, min(a, b)) for a, b in zip(shape, f.shape))
    out[s] = f[s]
    if f.shape[1] < shape[1]:
        out[:, f.shape[1]:] = out[:, f.shape[1] - 1:f.shape[1]]
    if f.shape[2] < shape[2]:
        out[:, :, f.shape[2]:] = out[:, :, f.shape[2] - 1:f.shape[2]]
    return out


def _increasing(L: np.ndarray) -> np.ndarray:
    L = np.maximum.accumulate(np.asarray(L, float))
    eps = 1e-6 * max(abs(L[-1] - L[0]), 1.0)
    return L + eps * np.arange(len(L))


def nyul_scale(landmarks: np.ndarray) -> np.ndarray:
    """Standard scale: every training patient's landmarks rescaled to 0-100, then averaged."""
    L = np.asarray(landmarks, float)
    span = np.maximum(L[:, -1] - L[:, :1].ravel(), 1e-6)[:, None]
    return _increasing(((L - L[:, :1]) / span * 100).mean(0))


def nyul_map(x: np.ndarray, L: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Piecewise-linear map of x from this patient's landmarks L onto the standard scale s; linear
    extrapolation beyond the first / last landmark with the end segments' slopes."""
    L, s = _increasing(L), np.asarray(s, float)
    y = np.interp(x, L, s)
    lo, hi = x < L[0], x > L[-1]
    y[lo] = s[0] + (x[lo] - L[0]) * (s[1] - s[0]) / (L[1] - L[0])
    y[hi] = s[-1] + (x[hi] - L[-1]) * (s[-1] - s[-2]) / (L[-1] - L[-2])
    return y.astype(np.float32)


# ---------------------------------------------------------------------------------------------- features
def ring_names():
    names = []
    for a, b in RINGS_MM:
        p = f"peri_{a}_{b}mm"
        names += [f"{p}_{m}_{s}" for m in RING_FO_MAPS for s in radiomics.FO]
        names += [f"{p}_frac_enh", f"{p}_frac_strong", f"{p}_frac_washout", f"{p}_ratio_pe", f"{p}_ratio_early"]
    for a, b in RINGS_MM[:2]:
        names += [f"peri_{a}_{b}mm_glcm_early_{s}" for s in radiomics.GLCM]
    return names


HAB_NAMES = ([f"hab_frac_{h}" for h in HABITATS] + ["hab_frac_nonenh", "hab_entropy",
             "hab_washout_rim", "hab_washout_core", "hab_strong_rim", "hab_strong_core",
             "hab_washout_log_ncomp", "hab_washout_largest_frac"])


def ring_features(roi_full, tissue, maps, sxy, roi_means):
    """roi_full (S, H, W) tumour mask on whole planes; tissue (S, H, W) non-air; maps: pe, ser, early, washin."""
    dist = np.full(roi_full.shape, np.inf, np.float32)
    for z in range(roi_full.shape[0]):
        if roi_full[z].any():
            dist[z] = ndimage.distance_transform_edt(~roi_full[z], sampling=(sxy, sxy))
    out = []
    rings = []
    for a, b in RINGS_MM:
        ring = (dist > a) & (dist <= b) & tissue & ~roi_full
        rings.append(ring)
        for m in RING_FO_MAPS:
            out += radiomics.first_order(maps[m][ring])
        pe = maps["pe"][ring]
        enh = pe >= 0.7
        ser = maps["ser"][ring][enh]
        out += [float(enh.mean()) if pe.size else np.nan, float((pe >= STRONG_PE).mean()) if pe.size else np.nan,
                float((ser > 1.1).mean()) if ser.size else 0.0,
                float(pe.mean() / roi_means["pe"]) if pe.size and roi_means["pe"] else np.nan,
                float(maps["early"][ring].mean() / roi_means["early"]) if pe.size and roi_means["early"] else np.nan]
    for ring in rings[:2]:
        out += radiomics.glcm_features(radiomics.quantise(maps["early"], ring), radiomics.DIRS_2D)
    return out


def habitat_features(roi, pe, ser, sxy):
    """roi (S, h, w) cleaned tumour mask (holes filled), pe / ser on the same grid."""
    n = max(int(roi.sum()), 1)
    p, s = pe[roi], ser[roi]
    enh = p >= 0.7
    lvl = np.where(p >= STRONG_PE, "strong", "moderate")
    cur = np.where(s > 1.1, "washout", np.where(s >= 0.9, "plateau", "persistent"))
    fr = [float((enh & (lvl == h.split("_")[0]) & (cur == h.split("_")[1])).sum() / n) for h in HABITATS]
    nonenh = float((~enh).sum() / n)
    q = np.asarray(fr + [nonenh])
    q = q[q > 0]
    entropy = float(-(q * np.log2(q)).sum())
    d_in = np.zeros(roi.shape, np.float32)
    for z in range(roi.shape[0]):
        if roi[z].any():
            d_in[z] = ndimage.distance_transform_edt(roi[z], sampling=(sxy, sxy))
    rim, core = roi & (d_in <= RIM_MM), roi & (d_in > RIM_MM)
    wash = roi & (pe >= 0.7) & (ser > 1.1)
    strong = roi & (pe >= STRONG_PE)

    def frac(a, region):
        return float(a[region].mean()) if region.any() else np.nan
    lab, ncomp = ndimage.label(wash, structure=np.ones((3, 3, 3), bool))
    largest = float(np.bincount(lab.ravel())[1:].max() / wash.sum()) if ncomp else 0.0
    return fr + [nonenh, entropy, frac(wash, rim), frac(wash, core), frac(strong, rim), frac(strong, core),
                 float(np.log1p(ncomp)), largest]


def _pass1(path, sxy, sz, use_n4):
    """N4 log field (stored at 1/4 in-plane resolution) and Nyul landmarks of one patient."""
    try:
        slab = load_slab(path)
        sxy, sz = slab.get("spacing_xy") or sxy, slab.get("spacing_z") or sz
        pre = raw(slab)[..., 0]
        field = n4_log_field(pre, sxy, sz) if use_n4 else None
        corr = pre * np.exp(-field) if field is not None else pre
        lm = np.percentile(corr[foreground(corr)], LANDMARKS).astype(np.float32)
        small = field[:, ::FIELD_STRIDE, ::FIELD_STRIDE].astype(np.float16) if field is not None else None
        return {"landmarks": lm, "field": small, "n4": field is not None}, None
    except Exception as e:
        return None, f"pass1 {type(e).__name__}: {e} | {traceback.format_exc(limit=2).splitlines()[-1]}"


def _pass2(path, sxy, sz, p1, scale):
    try:
        slab = load_slab(path)
        sxy, sz = slab.get("spacing_xy") or sxy, slab.get("spacing_z") or sz
        x = raw(slab)
        if p1["field"] is not None:
            xc = x * np.exp(-upsample_field(p1["field"], x.shape[:3]))[..., None]
        else:
            xc = x
        t0, t1 = slab["t0"], max(slab["t1"], slab["t0"] + 1)
        y0, y1, x0, x1 = slab["bbox"]
        roi, pe_box, r = tumour_roi(slab, x=x[t0:t1])
        pre, early, late = (x[t0:t1, ..., k] for k in range(3))
        pe = pe_map(pre, early, r)
        ser = np.clip((early - pre) / np.maximum(late - pre, 0.05 * r), 0, 5)
        pre_n, early_n, late_n = (nyul_map(xc[t0:t1, ..., k], p1["landmarks"], scale) for k in range(3))
        box = (slice(None), slice(y0, y1), slice(x0, x1))
        t9 = {"pre": pre / r, "early": early / r, "late": late / r, "pe": pe, "ser": ser,
              "washin": (early - pre) / r, "washout": (late - early) / r}
        tn = {"pre": pre_n, "early": early_n, "late": late_n, "pe": pe, "ser": ser,
              "washin": early_n - pre_n, "washout": late_n - early_n}
        f = {}
        names3d = radiomics.feature_names("3d")
        for prefix, maps in (("t9_", t9), ("tn_", tn)):
            vals = radiomics.features_3d({k: v[box] for k, v in maps.items()}, roi, sxy, sz)
            f.update({prefix + n[3:]: float(v) for n, v in zip(names3d, vals)})
        roi_full = np.zeros(pre.shape, bool)
        roi_full[box] = roi
        tissue = foreground(xc[..., 0])[t0:t1]
        roi_means = {"pe": float(pe[roi_full].mean()), "early": float(early_n[roi_full].mean())}
        rf = ring_features(roi_full, tissue, {"pe": pe, "ser": ser, "early": early_n, "washin": early_n - pre_n},
                           sxy, roi_means)
        f.update({n: float(v) for n, v in zip(ring_names(), rf)})
        f.update({n: float(v) for n, v in zip(HAB_NAMES, habitat_features(roi, pe[box], ser[box], sxy))})
        f.update({f"kin_{k}": float(v) for k, v in zip(KIN_FEATURES, kinetic_features(slab, sxy, sz))})
        f.update(volume_features(slab, sxy, sz, roi=roi))
        d_clean, d_raw = dice_vs_mask(slab, roi, pe_box)
        f.update({"qc_dice_clean": d_clean, "qc_dice_step9": d_raw, "qc_n4": float(p1["field"] is not None),
                  "qc_n_slices": float(t1 - t0)})
        return f, None
    except Exception as e:
        return None, f"pass2 {type(e).__name__}: {e} | {traceback.format_exc(limit=2).splitlines()[-1]}"


def extract(table, caches, is_train, jobs=4, use_n4=True, chunk=100):
    """features DataFrame (one row per patient, NaN row on error), scale, errors."""
    from joblib import Parallel, delayed
    paths = [Path(caches[r.cohort]) / f"{r.pid}.npz" for r in table.itertuples()]
    sp = list(zip(table.xy_spacing.to_numpy(float), table.slice_thick.to_numpy(float)))
    errors, p1 = [], [None] * len(table)
    t = time.time()
    for s in range(0, len(table), chunk):
        res = Parallel(n_jobs=jobs)(delayed(_pass1)(paths[i], *sp[i], use_n4) for i in range(s, min(s + chunk, len(table))))
        for i, (out, err) in zip(range(s, s + len(res)), res):
            p1[i] = out
            if err:
                errors.append({"pid": table.pid.iloc[i], "cohort": table.cohort.iloc[i], "error": err})
                log(f"  ERROR {table.pid.iloc[i]}: {err}")
        done = min(s + chunk, len(table))
        el = time.time() - t
        log(f"  pass 1 (N4 + landmarks): {done}/{len(table)} patients, {el / 60:.1f} min, "
            f"eta {el / done * (len(table) - done) / 60:.1f} min, {len(errors)} errors")
    ok_tr = [p1[i]["landmarks"] for i in range(len(table)) if p1[i] is not None and is_train[i]]
    if not ok_tr:
        raise SystemExit("pass 1 failed for every training patient: see the errors above")
    scale = nyul_scale(np.stack(ok_tr))
    n4_ok = sum(1 for p in p1 if p is not None and p["n4"])
    log(f"  N4 bias correction applied to {n4_ok}/{len(table)} patients"
        + ("" if n4_ok else " (SimpleITK missing or --no-n4: Nyul runs on the uncorrected images)"))
    log(f"  Nyul standard scale from {len(ok_tr)} training patients: " + ", ".join(f"{v:.1f}" for v in scale))
    rows = []
    t = time.time()
    for s in range(0, len(table), chunk):
        idx = [i for i in range(s, min(s + chunk, len(table))) if p1[i] is not None]
        res = Parallel(n_jobs=jobs)(delayed(_pass2)(paths[i], *sp[i], p1[i], scale) for i in idx)
        for i, (f, err) in zip(idx, res):
            if err:
                errors.append({"pid": table.pid.iloc[i], "cohort": table.cohort.iloc[i], "error": err})
                log(f"  ERROR {table.pid.iloc[i]}: {err}")
            rows.append({"pid": table.pid.iloc[i], **(f or {})})
        rows += [{"pid": table.pid.iloc[i]} for i in range(s, min(s + chunk, len(table))) if p1[i] is None]
        done = min(s + chunk, len(table))
        el = time.time() - t
        log(f"  pass 2 (features): {done}/{len(table)} patients, {el / 60:.1f} min, "
            f"eta {el / done * (len(table) - done) / 60:.1f} min, {len(errors)} errors")
    return pd.DataFrame(rows), scale, errors


def load_table(cache_root, prefer, cohorts, limit=0, labeled_only=True, splits=("train", "val")):
    roots = cache_root or (["/kaggle/input", "/kaggle/working"] if os.path.isdir("/kaggle/input") else ["data/cache"])
    caches = find_caches(roots, prefer)
    cohorts = [c for c in cohorts if c in caches]
    if not cohorts:
        raise SystemExit(f"no caches under {roots}: attach mnj-cache2-* / mnj-cache-v2 / mnj-cache-*")
    parts = []
    for sp in splits:
        t = patient_table([sp], cohorts, labeled_only=labeled_only, cache_dirs=caches)
        if limit:
            t = t.sample(min(limit, len(t)), random_state=0)
        parts.append(t)
    table = pd.concat(parts).reset_index(drop=True)
    return table, caches, cohorts


def meta_frame(table, is_train):
    return pd.DataFrame({"pid": table.pid.values, "cohort": table.cohort.values,
                         "split": np.where(is_train, "train", "val"), "label": table.pCR.values,
                         "subtype": table.HR_HER2_STATUS.map(SUBTYPE_OF).fillna("unknown").values})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/radiomics2")
    ap.add_argument("--cohorts", nargs="*", default=["ispy1", "ispy2", "duke"])
    ap.add_argument("--cache-root", nargs="*", default=None)
    ap.add_argument("--prefer", default="v2", choices=["v1", "v2", "raw", "uint8"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="patients per split (debug)")
    ap.add_argument("--no-n4", action="store_true", help="skip N4 (Nyul on the uncorrected images)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"step 1/3: caches and patients | args {vars(a)}")
    table, caches, cohorts = load_table(a.cache_root, a.prefer, a.cohorts, a.limit)
    for c in cohorts:
        log(f"  cache {c}: {cache_label(caches[c])} at {caches[c]}")
    is_train = (table.split == "train").to_numpy()
    log(f"  train {int(is_train.sum())} | val {int((~is_train).sum())} patients")
    if not a.no_n4:
        try:
            import SimpleITK  # noqa: F401
        except ImportError:
            log("  WARNING: SimpleITK is not installed: N4 is skipped (pip install SimpleITK)")
    log("step 2/3: extraction (pass 1: N4 + Nyul landmarks; pass 2: all features)")
    df, scale, errors = extract(table, caches, is_train, a.jobs, not a.no_n4)
    log("step 3/3: write the tables")
    meta = meta_frame(table, is_train)
    df = meta[["pid"]].merge(df, on="pid", how="left")
    qc_cols = [c for c in df.columns if c.startswith("qc_")]
    full = pd.concat([meta, df.drop(columns="pid")], axis=1)
    full.drop(columns=qc_cols).to_csv(out / "features.csv", index=False)
    full[["pid", "cohort", "split"] + qc_cols].to_csv(out / "qc.csv", index=False)
    json.dump({"landmarks_pct": list(LANDMARKS), "scale": [float(v) for v in scale]}, open(out / "nyul_scale.json", "w"))
    pd.DataFrame(errors, columns=["pid", "cohort", "error"]).to_csv(out / "extraction_errors.csv", index=False)
    blocks = {p: [c for c in df.columns if c.startswith(p)] for p in ("kin_", "t9_", "tn_", "peri_", "hab_", "vol_")}
    log("  feature blocks: " + ", ".join(f"{p} {len(c)}" for p, c in blocks.items()))
    if "qc_dice_clean" in df and df.qc_dice_clean.notna().any():
        log(f"  tumour mask check on I-SPY ({int(df.qc_dice_clean.notna().sum())} patients): Dice with the shipped "
            f"mask: cleaned ROI {df.qc_dice_clean.mean():.3f} (median {df.qc_dice_clean.median():.3f}) vs step-9 "
            f"threshold ROI {df.qc_dice_step9.mean():.3f}")
    log(f"  {len(errors)} errors -> extraction_errors.csv | done -> {out}")
    return full


if __name__ == "__main__":
    main()
