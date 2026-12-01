"""Step 13a: self-supervised (SimCLR) pretraining of a small 3D CNN on every cached BreastDCEDL patient, then a
linear probe for pCR.

    python -m src.vitonly.ssl3d --out runs/ssl --epochs 100

Why: every image model so far started from ImageNet / natural-image weights (MAE, DINOv2) and looked at 2D
slices. A 3D tumour volume has structure those weights never saw, and there are too few pCR labels (~1,100) to
learn 3D filters from scratch with supervision. Self-supervised learning uses the IMAGES without labels:
SimCLR (Chen et al. 2020) trains the encoder to give two random augmentations of the same tumour similar
embeddings and different tumours different ones. The pool is every cached train + val patient, including the
Duke patients that have no pCR label (they exist in BreastDCEDL; the test split is never used). More Duke images
matter because every model so far is at chance on Duke. The MAMA-MIA challenge winner (pimed-lab) used 3D SimCLR
pretraining on the lesion-centred volume.

Input: a tumour-centred 3D patch, 16 slices evenly spanning the tumour (+1 slice margin each side) x 96 x 96
pixels (crop = 1.6 x the tumour box, as steps 10-12), channels = the `sub` normalisation (log pre, wash-in,
wash-out). Encoder: a 4-stage 3D ResNet (32-64-128-256 channels, ~5M parameters), global average pool -> 256-d.
Augmentations: random in-plane crop (64-96 px) resized back, flips on all three axes, 90-degree rotations,
per-channel contrast / brightness, gamma, Gaussian noise, dropped slices.
Evaluation (linear probe, the standard SSL protocol): the frozen encoder embeds every labelled patient, and
rcv.py scores the embedding (PCA 32 inside each fold) by repeated nested CV. Control: the SAME architecture with
random weights, so any gain is from the self-supervised pretraining, not from the architecture or the input.
Outputs: results.csv, comparisons.csv, oof_preds.csv, val_preds.csv, stack_inputs.csv, ssl_loss.csv,
encoder_ssl.pt, embeddings.npz, RESULTS.md.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import src

src.hide_broken_torchaudio()
from . import rcv  # noqa: E402
from .norms import make_views  # noqa: E402
from .radiomics2 import load_table  # noqa: E402
from .slabs import cache_label, load_slab  # noqa: E402

T0 = time.time()
DEPTH, SIDE = 16, 96


def log(msg):
    print(f"[ssl3d {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- volumes
def volume_slices(slab, depth=DEPTH, margin=1):
    t0, t1 = slab["t0"], max(slab["t1"], slab["t0"] + 1)
    lo, hi = max(t0 - margin, 0), min(t1 - 1 + margin, slab["x"].shape[0] - 1)
    return np.linspace(lo, hi, depth).round().astype(int)


class Volumes(Dataset):
    def __init__(self, table, caches, norm="sub"):
        self.t = table.reset_index(drop=True)
        self.paths = [Path(caches[c]) / f"{p}.npz" for p, c in zip(self.t.pid, self.t.cohort)]
        self.spacing = self.t.xy_spacing.to_numpy(float)
        self.norm = norm

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        try:
            slab = load_slab(self.paths[i])
            v = make_views(slab, volume_slices(slab), self.norm, "tumor", self.spacing[i], out=SIDE)  # (D, 3, S, S)
            return {"x": v.permute(1, 0, 2, 3).contiguous(), "ok": True, "index": i}
        except Exception as e:                                   # one bad slab must not stop the run
            print(f"  volume ERROR {self.t.pid[i]}: {type(e).__name__}: {e}", flush=True)
            return {"x": torch.zeros(3, DEPTH, SIDE, SIDE, dtype=torch.uint8), "ok": False, "index": i}


def build_volumes(table, caches, workers=4):
    ds = Volumes(table, caches)
    X = torch.zeros(len(ds), 3, DEPTH, SIDE, SIDE, dtype=torch.uint8)
    ok = np.zeros(len(ds), bool)
    loader = DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None)
    for k, item in enumerate(loader):
        X[item["index"]], ok[item["index"]] = item["x"], item["ok"]
        if (k + 1) % 200 == 0 or k + 1 == len(ds):
            log(f"  volumes: {k + 1}/{len(ds)}")
    return X, ok


# --------------------------------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm3d(cout)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm3d(cout)
        self.skip = None if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv3d(cin, cout, 1, stride, bias=False), nn.BatchNorm3d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + (x if self.skip is None else self.skip(x)))


class Encoder3D(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv3d(3, w, (3, 5, 5), (1, 2, 2), (1, 2, 2), bias=False), nn.BatchNorm3d(w), nn.ReLU())
        self.layers = nn.Sequential(Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 4 * w, 2), Block(4 * w, 8 * w, 2))
        self.dim = 8 * w

    def forward(self, x):
        return self.layers(self.stem(x)).mean((2, 3, 4))


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """x (B, 3, D, H, W) float in [0, 1] -> an independent random view per sample."""
    B, _, D, H, W = x.shape
    dev = x.device

    def u(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=gen, device="cpu").to(dev)
    out = torch.empty_like(x)
    for b in range(B):
        c = int(u(0.67, 1.0, 1).item() * H)
        y0 = int(u(0, 1, 1).item() * (H - c + 1))
        x0 = int(u(0, 1, 1).item() * (W - c + 1))
        v = x[b:b + 1, :, :, y0:y0 + c, x0:x0 + c]
        if c != H:
            v = F.interpolate(v, size=(D, H, W), mode="trilinear", align_corners=False)
        for ax in (2, 3, 4):
            if u(0, 1, 1).item() < 0.5:
                v = v.flip(ax)
        v = torch.rot90(v, int(u(0, 4, 1).item()) % 4, dims=(3, 4))
        out[b] = v[0]
    a = u(0.85, 1.15, B, 3, 1, 1, 1)
    s = u(-0.08, 0.08, B, 3, 1, 1, 1)
    out = (out * a + s).clamp(0, 1)
    out = out ** u(0.8, 1.25, B, 1, 1, 1, 1)
    noisy = (u(0, 1, B, 1, 1, 1, 1) < 0.5).float()
    out = out + noisy * 0.03 * torch.randn(out.shape, generator=gen, device="cpu").to(dev)
    drop = (u(0, 1, B, 1, D, 1, 1) < 0.1).float()
    return out * (1 - drop)


def nt_xent(z1, z2, tau=0.1):
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.t() / tau
    n = len(z1)
    sim.fill_diagonal_(-1e4)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def pretrain(X, dev, epochs=100, batch=64, lr=1e-3, max_minutes=120.0, seed=0, width=32):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    enc = Encoder3D(width).to(dev)
    proj = nn.Sequential(nn.Linear(enc.dim, 256), nn.ReLU(), nn.Linear(256, 128)).to(dev)
    params = list(enc.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    batch = min(batch, len(X))
    steps = max(1, len(X) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.05)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    hist, t = [], time.time()
    for ep in range(epochs):
        enc.train(), proj.train()
        perm = torch.randperm(len(X), generator=gen)
        losses = []
        for s in range(steps):
            xb = X[perm[s * batch:(s + 1) * batch]].to(dev, non_blocking=True).float() / 255.0
            v1, v2 = augment(xb, gen), augment(xb, gen)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                loss = nt_xent(proj(enc(v1)), proj(enc(v2)))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss))
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "minutes": (time.time() - t) / 60})
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"  SimCLR epoch {ep + 1}/{epochs}: loss {hist[-1]['loss']:.4f} ({hist[-1]['minutes']:.1f} min)")
        if (time.time() - t) / 60 > max_minutes:
            log(f"  time budget of {max_minutes:.0f} min reached after {ep + 1} epochs: stopping here")
            break
    return enc, pd.DataFrame(hist)


def embed(enc, X, dev, batch=64):
    enc.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), batch):
            out.append(enc(X[s:s + batch].to(dev).float() / 255.0).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, enc.dim), np.float32)


def write_report(res, cmp, d, out, hist, n_pool, a):
    show = ["set", "mode", "combat"] + rcv.key_cols(d) + ["oof_vs_lookup", "oof_vs_lookup_p"]
    lines = [f"# Step 13a results: self-supervised 3D encoder ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"SimCLR on {n_pool} unlabelled tumour volumes (train + val, incl. Duke patients without a pCR label), "
             f"{len(hist)} epochs, final loss {hist.loss.iloc[-1]:.4f} (first epoch {hist.loss.iloc[0]:.4f}). "
             f"Linear probe on {int(d.is_train.sum())} train / {int((~d.is_train).sum())} val patients, {a.repeats} x "
             f"{a.folds}-fold CV.", "", "## Linear probe", "", rcv.md_table(res[[c for c in show if c in res]]), ""]
    if len(cmp):
        lines += ["## Paired comparisons (b - a)", "", rcv.md_table(cmp.drop(columns=["question", "a", "b"])), ""]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/ssl3d")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--max-minutes", type=float, default=120.0)
    ap.add_argument("--no-unlabeled", action="store_true", help="pretrain on labelled patients only")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cohorts", nargs="*", default=["ispy1", "ispy2", "duke"])
    ap.add_argument("--cache-root", nargs="*", default=None)
    ap.add_argument("--prefer", default="v2", choices=["v1", "v2", "raw", "uint8"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() and not a.cpu else "cpu")
    if dev.type == "cpu" and not a.cpu:
        raise SystemExit("No GPU is available: 3D SimCLR pretraining would take days on the CPU.\n"
                         "Kaggle: Session options (right panel) -> Accelerator -> GPU T4 x2, then Run All again.")
    log(f"step 1/4: patients and volumes | device {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'} | args {vars(a)}")
    pool, caches, cohorts = load_table(a.cache_root, a.prefer, a.cohorts, a.limit)   # same labelled patients as steps 11-13b
    if not a.no_unlabeled:
        allt, _, _ = load_table(a.cache_root, a.prefer, a.cohorts, 0, labeled_only=False)
        unl = allt[~allt.labeled.astype(bool)]
        if a.limit:
            unl = unl.sample(min(a.limit, len(unl)), random_state=0)
        pool = pd.concat([pool, unl]).reset_index(drop=True)
    for c in cohorts:
        log(f"  cache {c}: {cache_label(caches[c])}")
    lab = pool.labeled.to_numpy(bool)
    log(f"  SimCLR pool: {len(pool)} patients ({int(lab.sum())} with a pCR label, {int((~lab).sum())} without; "
        "test split never used)")
    X, ok = build_volumes(pool, caches, a.workers)
    log(f"  {int(ok.sum())}/{len(ok)} volumes built ({X.shape[1:]} uint8, {X.numel() / 1e9:.2f} GB)")
    log("step 2/4: SimCLR pretraining")
    enc, hist = pretrain(X[torch.from_numpy(ok)], dev, a.epochs, a.batch, a.lr, a.max_minutes, width=a.width)
    torch.save(enc.state_dict(), out / "encoder_ssl.pt")
    hist.to_csv(out / "ssl_loss.csv", index=False)
    log("step 3/4: embed the labelled patients (SSL encoder and a random-weight control)")
    keep = lab & ok
    table = pool[keep].reset_index(drop=True)
    E_ssl = embed(enc, X[torch.from_numpy(keep)], dev)
    torch.manual_seed(12345)
    E_rand = embed(Encoder3D(a.width).to(dev), X[torch.from_numpy(keep)], dev)
    np.savez_compressed(out / "embeddings.npz", pid=table.pid.values, ssl=E_ssl.astype(np.float16), random=E_rand.astype(np.float16))
    d = rcv.Data(table, (table.split == "train").to_numpy(), "protocol")
    log("step 4/4: linear probe by repeated nested CV")
    sets = [("ssl3d", [E_ssl], [32]), ("random3d", [E_rand], [32])]
    res, preds = rcv.run_grid(sets, d, rcv.MODES, (False, True), a.repeats, a.folds, a.jobs, log)
    c = rcv.col_name
    pairs = [("pretraining", f"random weights -> SimCLR ({m})", c("random3d", m, False), c("ssl3d", m, False))
             for m in ("image", "+subtype")]
    pairs += [("adds to subtype", f"subtype lookup -> SimCLR ({m})", "subtype_lookup", c("ssl3d", m, False))
              for m in ("+subtype", "per_subtype")]
    cmp = rcv.compare(pairs, d, preds)
    res.to_csv(out / "results.csv", index=False)
    cmp.to_csv(out / "comparisons.csv", index=False)
    o_df, v_df = rcv.preds_frames(d, preds)
    o_df.to_csv(out / "oof_preds.csv", index=False)
    v_df.to_csv(out / "val_preds.csv", index=False)
    best = rcv.best_of(res, ["ssl3d"], "image")
    rcv.stack_frame(d, {"s13_ssl3d": preds[best["ssl3d"]]}).to_csv(out / "stack_inputs.csv", index=False)
    write_report(res, cmp, d, out, hist, int(ok.sum()), a)
    log(f"done -> {out}")
    return res


if __name__ == "__main__":
    main()
