"""One tumour mask rule for every cohort (steps 11-13): the "our own masks" used for tumour volume, radiomics
regions and slice weights.

BreastDCEDL gives I-SPY a 3D mask (semi-automatic: a manual box + the PE >= 70% enhancement threshold) and Duke
only a box. Using the I-SPY masks for I-SPY and the box for Duke would give the two cohorts different ROIs, and
the model could learn the cohort from the ROI. Step 9 therefore used the I-SPY rule everywhere: voxels inside the
tumour box and slices with percent enhancement PE = (early - pre) / pre >= 0.7. That raw threshold keeps specks
of enhancing parenchyma and vessels inside the box, so here it is cleaned the same way for every patient:

    1. PE >= 0.7 inside the box and tumour slices (top 10% of the box if fewer than 10 voxels pass, as step 9)
    2. 3D connected components (26-connectivity): keep the largest one and any other one >= 25% of its size
       (multifocal disease), drop the rest
    3. fill holes slice by slice (necrotic / non-enhancing centres belong to the tumour)

PE is a ratio of phases, so it does not depend on the scanner gain or on N4 bias correction. On I-SPY the result
can be compared with the shipped mask (`dice_vs_mask`): that is the quality check reported in step 11.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .slabs import raw

PE_THR = 0.7
KEEP_FRAC = 0.25


def pe_map(pre, early, r):
    """Percent enhancement, with the denominator floored at 20% of the reference (as kinetics.py)."""
    return (early - pre) / np.maximum(pre, 0.2 * r)


def threshold_roi(pe: np.ndarray, thr: float = PE_THR) -> np.ndarray:
    roi = pe >= thr
    if roi.sum() < 10:                                      # weakly enhancing tumour: top 10% of the box
        roi = pe >= np.quantile(pe, 0.9)
    return roi


def clean_roi(roi: np.ndarray, keep_frac: float = KEEP_FRAC) -> np.ndarray:
    """Largest 3D component (+ components >= keep_frac of it), holes filled per slice. Falls back to the
    input if cleaning leaves fewer than 10 voxels."""
    lab, n = ndimage.label(roi, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return roi
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.flatnonzero(sizes >= keep_frac * sizes.max()) + 1
    out = np.isin(lab, keep)
    out = np.stack([ndimage.binary_fill_holes(s) for s in out])
    return out if out.sum() >= 10 else roi


def tumour_roi(slab, x=None):
    """(roi, pe, r) over the tumour box x tumour slices. roi (S, h, w) bool, cleaned; pe (S, h, w) float32.
    `x` = raw(slab, slice(t0, t1)) if the caller already decoded it."""
    t0, t1 = slab["t0"], max(slab["t1"], slab["t0"] + 1)
    y0, y1, x0, x1 = slab["bbox"]
    if x is None:
        x = raw(slab, slice(t0, t1))
    x = x[:, y0:y1, x0:x1]
    r = max(float(slab["stats"]["fg"][0, 0]), 1e-6)
    pe = pe_map(x[..., 0], x[..., 1], r).astype(np.float32)
    return clean_roi(threshold_roi(pe)), pe, r


def roi_area_per_slice(slab, idx) -> np.ndarray:
    """Cleaned-ROI pixels on each requested slab slice (0 outside the tumour slice range)."""
    roi, _, _ = tumour_roi(slab)
    area = np.zeros(len(idx), np.float32)
    for j, s in enumerate(idx):
        k = int(s) - slab["t0"]
        if 0 <= k < roi.shape[0]:
            area[j] = roi[k].sum()
    return area


def volume_features(slab, spacing_xy: float, slice_thick: float, roi=None) -> dict:
    """Tumour size from the cleaned ROI, comparable across cohorts (the CSV `tum_vol` is a real volume for
    I-SPY but a 5-level size class for Duke)."""
    if roi is None:
        roi, _, _ = tumour_roi(slab)
    sxy = slab.get("spacing_xy") or spacing_xy
    sz = slab.get("spacing_z") or slice_thick
    vox = sxy * sxy * sz
    n = int(roi.sum())
    zs, ys, xs = np.nonzero(roi)
    diam = max((ys.max() - ys.min() + 1) * sxy, (xs.max() - xs.min() + 1) * sxy, (zs.max() - zs.min() + 1) * sz) if n else 0.0
    return {"vol_log_mm3": float(np.log(n * vox + 1)), "vol_box_log_mm3": float(np.log(roi.size * vox + 1)),
            "vol_roi_frac": float(n / roi.size), "vol_max_diam_mm": float(diam),
            "vol_n_components": float(ndimage.label(roi, structure=np.ones((3, 3, 3), bool))[1])}


def _dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def dice_vs_mask(slab, roi=None, pe=None):
    """Dice of the cleaned and of the uncleaned (step 9) ROI with the shipped I-SPY mask inside the box x tumour
    slices; (nan, nan) when the slab has no mask (Duke)."""
    if slab.get("mask") is None:
        return float("nan"), float("nan")
    t0, t1 = slab["t0"], max(slab["t1"], slab["t0"] + 1)
    y0, y1, x0, x1 = slab["bbox"]
    m = slab["mask"][t0:t1, y0:y1, x0:x1] > 0
    if roi is None or pe is None:
        roi, pe, _ = tumour_roi(slab)
    return _dice(roi, m), _dice(threshold_roi(pe), m)
