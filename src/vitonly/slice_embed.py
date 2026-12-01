"""Frozen-backbone embeddings of EVERY tumour slice (steps 11 and 12).

    python -m src.vitonly.slice_embed --out runs/emb --backbone dinov2_b --norm sub --n-aug 0

Step 10 fed the ViT 8 slices from the central 60% of the tumour and averaged them: the tumour edge (where the
peritumoral signal is) and most of the 3D extent were thrown away, and a thin edge slice counted as much as the
largest one. Here every tumour slice is embedded (up to --max-slices, evenly spaced), and each slice keeps
    pos   its relative position in the tumour (0 = first tumour slice, 1 = last)
    area  its tumour area from the cleaned ROI (roi.py), for area-weighted pooling (step 11) or as a token
          feature of the slice transformer (step 12)
Input normalisation `sub` (log pre / wash-in / wash-out channels): the best CV setting of the 74-setting probe
(DINOv2 + sub + tumour crop + gap, CV 0.609), and it shows the contrast kinetics directly.
--n-aug K adds K augmented views of every slice (crop scale 1.3-2.1x the tumour box, flips, 90-degree
rotations, +-10% contrast / brightness per channel; the same transform for all slices of one view), so a model
trained on the frozen embeddings (step 12) still sees augmentation.
Output: slices_<backbone>_<norm>.npz with pid, offsets (patient p's slices are rows offsets[p]:offsets[p+1]),
emb (n_slices, 1 + K, D) float16 (view 0 = un-augmented), pos, area.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import src

src.hide_broken_torchaudio()
from src.data.transforms import eval_transform  # noqa: E402

from .norms import make_views  # noqa: E402
from .radiomics2 import load_table  # noqa: E402
from .roi import roi_area_per_slice  # noqa: E402
from .slabs import cache_label, load_slab, raw  # noqa: E402

T0 = time.time()


def log(msg):
    print(f"[slice_embed {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


def tumour_slices(slab, max_slices: int) -> np.ndarray:
    t0, t1 = slab["t0"], max(slab["t1"], slab["t0"] + 1)
    idx = np.arange(t0, t1)
    if len(idx) > max_slices:
        idx = idx[np.unique(np.linspace(0, len(idx) - 1, max_slices).round().astype(int))]
    return idx


def augment(t: torch.Tensor, rng) -> torch.Tensor:
    """(S, 3, H, W) uint8 -> the same random flip / rotation / intensity change for every slice."""
    if rng.random() < 0.5:
        t = t.flip(-1)
    if rng.random() < 0.5:
        t = t.flip(-2)
    t = torch.rot90(t, int(rng.integers(4)), dims=(-2, -1))
    a = torch.tensor(1 + rng.uniform(-0.1, 0.1, 3), dtype=torch.float32)[None, :, None, None]
    b = torch.tensor(rng.uniform(-10, 10, 3), dtype=torch.float32)[None, :, None, None]
    return (t.float() * a + b).clamp_(0, 255).round_().to(torch.uint8)


class SliceViews(Dataset):
    def __init__(self, table, caches, norm="sub", crop="tumor", n_aug=0, max_slices=32, zoom=1.6, seed=0):
        self.t = table.reset_index(drop=True)
        self.paths = [Path(caches[c]) / f"{p}.npz" for p, c in zip(self.t.pid, self.t.cohort)]
        self.spacing = self.t.xy_spacing.to_numpy(float)
        self.norm, self.crop, self.n_aug, self.max_slices, self.zoom, self.seed = norm, crop, n_aug, max_slices, zoom, seed

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        slab = load_slab(self.paths[i])
        idx = tumour_slices(slab, self.max_slices)
        t0, t1 = slab["t0"], max(slab["t1"], slab["t0"] + 1)
        xr = raw(slab, idx)
        views = [make_views(slab, idx, self.norm, self.crop, self.spacing[i], zoom=self.zoom, x_raw=xr)]
        rng = np.random.default_rng(self.seed * 100003 + i)
        for _ in range(self.n_aug):
            v = make_views(slab, idx, self.norm, self.crop, self.spacing[i], zoom=float(rng.uniform(1.3, 2.1)), x_raw=xr)
            views.append(augment(v, rng))
        return {"images": torch.stack(views), "index": torch.tensor(i),
                "pos": torch.from_numpy(((idx - t0 + 0.5) / (t1 - t0)).astype(np.float32)),
                "area": torch.from_numpy(roi_area_per_slice(slab, idx))}


def extract(table, caches, backbone="dinov2_b", norm="sub", crop="tumor", n_aug=0, max_slices=32, pool="gap",
            batch=192, workers=4, cpu=False):
    from .fm_zoo import make
    dev = torch.device("cuda:0" if torch.cuda.is_available() and not cpu else "cpu")
    if dev.type == "cpu" and not cpu and not backbone.startswith("tiny"):
        raise SystemExit(
            "No GPU is available, and a ViT on every tumour slice would take about 12 hours on the CPU "
            "(about 4 images/s instead of several hundred).\n"
            "Kaggle: Session options (right panel) -> Accelerator -> GPU T4 x2, then Run All again. "
            "(Only for a quick DEBUG check on the CPU: pass --cpu.)")
    log(f"device: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU (slow)'}")
    m = make(backbone).to(dev)              # any encoder of the step-16 zoo (fm_zoo.py) or backbones.SPECS
    if dev.type == "cuda":
        m = m.half()
    batch = min(batch, getattr(m, "batch", batch))   # MedSAM runs at 1024 px: a smaller batch
    ds = SliceViews(table, caches, norm, crop, n_aug, max_slices)
    loader = DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None)
    embs, poss, areas, counts = [None] * len(ds), [None] * len(ds), [None] * len(ds), np.zeros(len(ds), int)
    t = time.time()
    with torch.no_grad():
        for it, item in enumerate(loader):
            i = int(item["index"])
            imgs = item["images"]                                   # (V, S, 3, 240, 240) uint8
            v, s = imgs.shape[:2]
            x = eval_transform(imgs.to(dev, non_blocking=True).flatten(0, 1).unsqueeze(0), m.mean, m.std)[0]
            x = x.half() if dev.type == "cuda" else x
            f = torch.cat([m(x[k:k + batch])[pool] for k in range(0, len(x), batch)]).float()
            embs[i] = f.view(v, s, -1).transpose(0, 1).cpu().numpy().astype(np.float16)   # (S, V, D)
            poss[i], areas[i], counts[i] = item["pos"].numpy(), item["area"].numpy(), s
            if (it + 1) in (5, 25) or (it + 1) % 100 == 0 or it + 1 == len(ds):   # early lines show a bad setup at once
                el = time.time() - t
                log(f"  {it + 1}/{len(ds)} patients, {el / 60:.1f} min, eta {el / (it + 1) * (len(ds) - it - 1) / 60:.1f} min")
    offsets = np.r_[0, np.cumsum(counts)]
    return {"pid": table.pid.astype(str).values, "offsets": offsets, "emb": np.concatenate(embs),
            "pos": np.concatenate(poss), "area": np.concatenate(areas)}


def load(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def pooled(d, table, how="area", view=0, mid_frac=0.6, k=8):
    """(n_patients, D) patient vectors aligned to `table` (NaN rows for patients without embeddings):
    mean      every tumour slice equally
    area      weighted by the slice's tumour area (an edge sliver counts little)
    mid8      step 10's choice: k evenly spaced slices from the central 60% of the tumour, plain mean"""
    pos = {p: i for i, p in enumerate(d["pid"].astype(str))}
    D = d["emb"].shape[-1]
    out = np.full((len(table), D), np.nan, np.float32)
    for r, p in enumerate(table.pid.astype(str)):
        if p not in pos:
            continue
        a, b = d["offsets"][pos[p]], d["offsets"][pos[p] + 1]
        e = d["emb"][a:b, view].astype(np.float32)
        if how == "mean":
            out[r] = e.mean(0)
        elif how == "area":
            w = d["area"][a:b].astype(np.float64) + 1.0
            out[r] = (e * (w / w.sum())[:, None]).sum(0)
        elif how == "mid8":
            n = len(e)
            cut = int(np.floor(n * (1 - mid_frac) / 2))
            sel = np.arange(cut, max(n - cut, cut + 1))
            if len(sel) > k:
                sel = sel[np.unique(np.linspace(0, len(sel) - 1, k).round().astype(int))]
            out[r] = e[sel].mean(0)
        else:
            raise ValueError(f"unknown pooling {how!r}: mean | area | mid8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/slice_embed")
    ap.add_argument("--backbone", default="dinov2_b")
    ap.add_argument("--norm", default="sub")
    ap.add_argument("--crop", default="tumor")
    ap.add_argument("--pool", default="gap", choices=["gap", "cls"])
    ap.add_argument("--n-aug", type=int, default=0)
    ap.add_argument("--max-slices", type=int, default=32)
    ap.add_argument("--cohorts", nargs="*", default=["ispy1", "ispy2", "duke"])
    ap.add_argument("--cache-root", nargs="*", default=None)
    ap.add_argument("--prefer", default="v2", choices=["v1", "v2", "raw", "uint8"])
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table, caches, cohorts = load_table(a.cache_root, a.prefer, a.cohorts, a.limit)
    log(f"{len(table)} patients (train + val) | caches " + ", ".join(f"{c}: {cache_label(caches[c])}" for c in cohorts)
        + f" | {a.backbone}, norm {a.norm}, crop {a.crop}, {1 + a.n_aug} view(s), up to {a.max_slices} slices")
    d = extract(table, caches, a.backbone, a.norm, a.crop, a.n_aug, a.max_slices, a.pool, a.batch, a.workers, a.cpu)
    path = out / f"slices_{a.backbone}_{a.norm}.npz"
    np.savez(path, **d)
    n = np.diff(d["offsets"])
    log(f"done -> {path}: {len(n)} patients, {int(n.sum())} slices (per patient median {int(np.median(n))}, "
        f"min {int(n.min())}, max {int(n.max())}), embedding {d['emb'].shape[1:]}")
    return path


if __name__ == "__main__":
    main()
