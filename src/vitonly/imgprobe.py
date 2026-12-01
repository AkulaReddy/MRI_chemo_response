"""A frozen-encoder image score that can be re-computed on a modified image (steps 17-18).

To ask "what does the image model look at?" (step 17: occlusion) and "does it survive noise, a different scanner,
a missing phase?" (step 18: perturbation) we need to score a modified volume. The step-13 / step-14 scores come out
of cross-validated pipelines (ComBat, PCA, subtype modes) that cannot be re-applied to a new image, so here we use the
simplest faithful stand-in: the step-13 SimCLR 3D encoder (frozen, `encoder_ssl.pt`) -> standardise -> 32 whitened PCA
components -> L2 logistic regression. It is trained on train patients only, and a train patient is always scored by a
probe fitted WITHOUT that patient (5-fold cross-fitting), val patients by the probe fitted on all train.

Input to the encoder: 16 tumour slices x 96 x 96 x 3 `sub` channels (log pre, wash-in, wash-out) scaled to [0, 1]
(ssl3d.py). All perturbations act on that tensor.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import ssl3d

CHANNELS = ("pre-contrast (log)", "early wash-in", "late wash-out")


# ------------------------------------------------------------------------------------------------ encoder, volumes
def load_encoder(path, dev):
    sd = torch.load(path, map_location="cpu")
    width = int(sd["stem.0.weight"].shape[0])
    enc = ssl3d.Encoder3D(width)
    enc.load_state_dict(sd)
    return enc.to(dev).eval()


def volumes(table, caches, workers=4, cache_file=None):
    """(N, 3, 16, 96, 96) uint8 tumour volumes of the table's patients (+ ok mask); optionally cached on disk."""
    pids = table.pid.astype(str).to_numpy()
    if cache_file and Path(cache_file).exists():
        z = np.load(cache_file, allow_pickle=True)
        if len(z["pid"]) == len(pids) and (z["pid"].astype(str) == pids).all():
            return torch.from_numpy(z["x"]), z["ok"]
    X, ok = ssl3d.build_volumes(table, caches, workers)
    if cache_file:
        np.savez(cache_file, pid=pids, x=X.numpy(), ok=ok)
    return X, ok


@torch.no_grad()
def embed_float(enc, x, dev, batch=32):
    """x (N, 3, D, H, W) float in [0, 1] (CPU) -> (N, dim) float32."""
    out = []
    for s in range(0, len(x), batch):
        out.append(enc(x[s:s + batch].to(dev).float()).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, enc.dim), np.float32)


# ---------------------------------------------------------------------------------------------------------- probe
class ProbeSet:
    """Cross-fitted logistic-regression probes on frozen embeddings."""

    def __init__(self, E, y, is_train, strata, folds=5, seed=0, C=0.1, n_pc=32):
        from sklearn.model_selection import StratifiedKFold
        self.C, self.n_pc = C, n_pc
        tr = np.flatnonzero(is_train)
        self.fold = np.full(len(E), -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k, (_, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(tr, strata[tr])):
                self.fold[tr[b]] = k
        self.models = {k: self._fit(E[tr[self.fold[tr] != k]], y[tr[self.fold[tr] != k]]) for k in range(folds)}
        self.models[-1] = self._fit(E[tr], y[tr])

    def _fit(self, E, y):
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(E)
        Z = sc.transform(E)
        k = max(1, min(self.n_pc, len(E) - 1, E.shape[1]))
        pca = PCA(n_components=k, whiten=True, random_state=0).fit(Z)
        lr = LogisticRegression(C=self.C, max_iter=3000).fit(pca.transform(Z), y)
        return sc, pca, lr

    def score(self, E, rows):
        """Logit of P(pCR) for embeddings E of patients `rows` (indices into the table), each by its own probe."""
        out = np.zeros(len(rows))
        f = self.fold[rows]
        for k in set(f.tolist()):
            m = f == k
            sc, pca, lr = self.models[k]
            out[m] = lr.decision_function(pca.transform(np.clip(sc.transform(E[m]), -10, 10)))
        return out


# ------------------------------------------------------------------------------------------------ perturbations
def _gauss_kernel(sigma):
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum(), r


def _blur(x, sigma):
    B, C, D, H, W = x.shape
    k, r = _gauss_kernel(sigma)
    y = x.reshape(B * C * D, 1, H, W)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return y.reshape(B, C, D, H, W)


def _noise(x, g, s):
    return (x + s * torch.randn(x.shape, generator=g)).clamp(0, 1)


def _bias(x, g, amp):
    B, _, D, H, W = x.shape
    th = torch.rand(B, generator=g) * 2 * math.pi
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    ramp = torch.cos(th)[:, None, None] * xx + torch.sin(th)[:, None, None] * yy        # (B, H, W) in about [-1.4, 1.4]
    return (x * (1 + amp * ramp / 1.41)[:, None, None]).clamp(0, 1)


def _shift_phases(x, k):
    y = x.clone()
    y[:, 1:] = torch.roll(x[:, 1:], shifts=k, dims=4)          # wash-in / wash-out move, pre-contrast stays
    return y


def _drop_slices(x, g, frac):
    B, _, D, _, _ = x.shape
    keep = (torch.rand(B, 1, D, 1, 1, generator=g) >= frac).float()
    return x * keep


def _low_res(x):
    B, C, D, H, W = x.shape
    y = F.avg_pool3d(x, (1, 2, 2))
    return F.interpolate(y, size=(D, H, W), mode="trilinear", align_corners=False)


def _off_centre(x, px):
    return torch.roll(x, shifts=(px, px), dims=(3, 4))


def _missing_phase(x):
    y = x.clone()
    y[:, 2] = x[:, 1]
    return y


def _scanner_shift(x, g):
    return _blur(_bias(_noise((x * 1.2).clamp(0, 1), g, 0.05), g, 0.2), 1.0)


# name -> (family, function(x, generator) -> x'). All strengths are stated in the report.
PERTURBATIONS = {
    "noise sd 0.02": ("noise", lambda x, g: _noise(x, g, 0.02)),
    "noise sd 0.05": ("noise", lambda x, g: _noise(x, g, 0.05)),
    "noise sd 0.10": ("noise", lambda x, g: _noise(x, g, 0.10)),
    "gain x0.8": ("intensity gain", lambda x, g: (x * 0.8).clamp(0, 1)),
    "gain x1.2": ("intensity gain", lambda x, g: (x * 1.2).clamp(0, 1)),
    "gamma 0.8": ("gamma", lambda x, g: x.clamp(0, 1) ** 0.8),
    "gamma 1.25": ("gamma", lambda x, g: x.clamp(0, 1) ** 1.25),
    "blur sigma 1px": ("blur", lambda x, g: _blur(x, 1.0)),
    "blur sigma 2px": ("blur", lambda x, g: _blur(x, 2.0)),
    "bias field 20%": ("bias field (coil)", lambda x, g: _bias(x, g, 0.2)),
    "bias field 40%": ("bias field (coil)", lambda x, g: _bias(x, g, 0.4)),
    "phase misregistration 1px": ("misregistration", lambda x, g: _shift_phases(x, 1)),
    "phase misregistration 3px": ("misregistration", lambda x, g: _shift_phases(x, 3)),
    "25% slices missing": ("missing slices", lambda x, g: _drop_slices(x, g, 0.25)),
    "half resolution": ("resolution", lambda x, g: _low_res(x)),
    "tumour off-centre 8px": ("crop", lambda x, g: _off_centre(x, 8)),
    "late phase missing (= early)": ("missing phase", lambda x, g: _missing_phase(x)),
    "scanner shift (gain+bias+noise+blur)": ("combined scanner shift", lambda x, g: _scanner_shift(x, g)),
}


def perturb(x_uint8, name, seed=0):
    """uint8 (B, 3, D, H, W) -> the perturbed float tensor in [0, 1] (deterministic given `seed`)."""
    g = torch.Generator().manual_seed(seed)
    x = x_uint8.float() / 255.0
    return PERTURBATIONS[name][1](x, g)


# ------------------------------------------------------------------------------------------------------ occlusion
GRID = (4, 4, 2)           # in-plane cells (rows, cols) x depth blocks


def occlusion_cells():
    """[(name, (z0, z1), (y0, y1), (x0, x1))] for a 4 x 4 x 2 grid over the 16 x 96 x 96 patch (cells of 8 x 24 x 24)."""
    D, S = ssl3d.DEPTH, ssl3d.SIDE
    cells = []
    for zi in range(GRID[2]):
        for yi in range(GRID[0]):
            for xi in range(GRID[1]):
                z, y, x = D // GRID[2], S // GRID[0], S // GRID[1]
                cells.append(((zi, yi, xi), (zi * z, (zi + 1) * z), (yi * y, (yi + 1) * y), (xi * x, (xi + 1) * x)))
    return cells


def is_central(cell):
    (_, yi, xi) = cell[0]
    return yi in (1, 2) and xi in (1, 2)
