"""Synthetic I-SPY1 / I-SPY2 / Duke caches for real train/val patient IDs (steps 11-13 tests and dry runs).

    python tests/synthetic_caches.py <out_dir> [--train 30] [--val 12] [--unlabeled 20]

I-SPY1 and Duke are written in the uint8 format (v1, scripts/build_cache.py), I-SPY2 in the raw float16 format
(v2, scripts/build_cache_v2.py), so both loaders are exercised. Each patient: a smooth bias field over breast-like
tissue, an enhancing tumour whose enhancement and wash-out depend on pCR (so models can learn something), I-SPY
masks, Duke boxes only. Unlabeled Duke patients are added for the self-supervised step.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _patient(rng, pcr, s, plane=240):
    zz, yy, xx = np.meshgrid(np.arange(s), np.arange(plane), np.arange(plane), indexing="ij")
    tissue = 200 + 40 * np.sin(xx / 17.0) * np.cos(yy / 23.0) + rng.normal(0, 15, (s, plane, plane))
    tissue[:, :, : plane // 6] = 5                                       # air at one side
    bias = np.exp(0.25 * (xx - plane / 2) / plane + 0.15 * (yy - plane / 2) / plane)
    cy, cx = plane // 2 + rng.integers(-15, 15), plane // 2 + rng.integers(-15, 15)
    ry, rx = rng.integers(10, 22), rng.integers(10, 22)
    rz = max(2, s // 2 - 2)
    tum = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 + ((zz - s / 2) / rz) ** 2 <= 1
    pre = tissue.copy()
    pe = (2.2 if pcr else 1.2) + rng.normal(0, 0.3)
    early = tissue * (1 + 0.15 * rng.random()) + tum * tissue * pe
    late = tissue * (1 + 0.2 * rng.random()) + tum * tissue * pe * (0.8 if pcr else 1.15)
    ring = (((yy - cy) / (ry + 6)) ** 2 + ((xx - cx) / (rx + 6)) ** 2 <= 1) & ~tum
    early = early + ring * tissue * (0.1 if pcr else 0.5)
    x = np.stack([pre, early, late], -1) * bias[..., None]
    zs = np.flatnonzero(tum.any((1, 2)))
    ys, xs = np.flatnonzero(tum.any((0, 2))), np.flatnonzero(tum.any((0, 1)))
    return np.maximum(x, 0).astype(np.float32), tum, (int(zs[0]), int(zs[-1]) + 1), (int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1)


def make_caches(root, n_train=30, n_val=12, n_unlabeled=20, seed=0):
    from src.data.metadata import load_split
    from src.vitonly.slabs import PCTS
    split = load_split()
    root = Path(root)
    rng = np.random.default_rng(seed)
    dirs = {}
    for cohort, fmt in (("ispy1", "v1"), ("ispy2", "v2"), ("duke", "v1")):
        d = root / f"cache_{cohort}"
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        sel = []
        for sp, n in (("train", n_train), ("val", n_val)):
            sel += list(split[(split.cohort == cohort) & (split.split == sp) & split.labeled].pid.head(n))
            if cohort == "duke" and n_unlabeled:
                sel += list(split[(split.cohort == cohort) & (split.split == sp) & ~split.labeled].pid.head(n_unlabeled // 2))
        for pid in sel:
            pcr = split.loc[pid, "pCR"] == 1 if split.loc[pid, "labeled"] else bool(rng.integers(2))
            s = int(rng.integers(8, 17))
            plane = 240 if fmt == "v1" else 256
            x, tum, (z0, z1), bbox = _patient(rng, pcr, s, plane)
            arrays = {"t0": z0, "t1": z1, "bbox": np.array(bbox)}
            if fmt == "v1":
                lo, hi = np.percentile(x, [0.5, 99.5])
                arrays.update(rgb=np.clip((x - lo) / (hi - lo) * 255, 0, 255).round().astype(np.uint8),
                              clip=np.array([lo, hi], np.float32))
            else:
                scale = float(np.percentile(x, 99.9))
                fg = x[..., 0] > 0.1 * np.percentile(x[..., 0], 99.5)
                arrays.update(phases=(x / scale).astype(np.float16), scale=np.float32(scale),
                              clip_v1=np.percentile(x, [0.5, 99.5]).astype(np.float32),
                              vol_pct=np.stack([np.percentile(x[..., k], PCTS) for k in range(3)]).astype(np.float32),
                              fg_stats=np.array([[x[..., k][fg].mean(), x[..., k][fg].std(), np.median(x[..., k][fg])]
                                                 for k in range(3)], np.float32),
                              joint_p999=np.float32(scale), spacing=np.array([0.7, 2.0], np.float32))
            if cohort != "duke":
                arrays["mask"] = tum.astype(np.uint8)
            np.savez_compressed(d / f"{pid}.npz", **arrays)
            rows.append(f"{pid},{cohort},ok")
        (d / "cache_index.csv").write_text("pid,cohort,status\n" + "\n".join(rows) + "\n")
        meta = {"cohort": cohort, "format": fmt} if fmt == "v2" else {"cohort": cohort, "builder_version": 1}
        (d / "cache_meta.json").write_text(json.dumps(meta))
        dirs[cohort] = d
    return dirs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=30)
    ap.add_argument("--val", type=int, default=12)
    ap.add_argument("--unlabeled", type=int, default=20)
    a = ap.parse_args()
    for c, d in make_caches(a.out, a.train, a.val, a.unlabeled).items():
        print(c, d, len(list(Path(d).glob("*.npz"))), "patients")
